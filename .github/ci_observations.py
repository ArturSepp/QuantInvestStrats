"""Review QIS PR routing from GitHub metadata and gate logs on trusted main only."""

import json
import os
import re
import subprocess
from collections import Counter
from enum import Enum
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import ci_platform as ci

REPO = 'ArturSepp/QuantInvestStrats'
URL = f'https://github.com/{REPO}'
TARGET = 10
REPORT = 'observations.json'
FLOOR = 84.37


class Locals(Enum):
    REVIEW = 1


def initial():
    """Two manually verified PRs from before the observer was deployed."""
    return {
        '314': dict(head='21df219', tested='29610a6', run=52894071956, scope=['infrastructure'],
                    proposal='full', passed=49, skipped=0, coverage=84.37,
                    notes=['Earlier macOS cancellation blocked both gates. Retry passed.']),
        '316': dict(head='65c796d', tested='480600e', run=52921717974, scope=['rendering', 'tests'],
                    proposal='full', passed=36, skipped=3, coverage=84.37, notes=[]),
    }


def fetch(path):
    """Capture binary and formatted responses without writing them to a terminal."""
    cmd = ['gh', 'api', '--method', 'GET', f'repos/{REPO}/{path}']
    try:
        return subprocess.check_output(cmd, stderr=subprocess.PIPE, timeout=60)
    except subprocess.CalledProcessError as error:
        # Newer gh versions also filter escape sequences in captured output.
        if (not path.endswith(('/logs', '/zip'))
                or b'--allow-escape-sequences' not in (error.stderr or b'')):
            raise
        return subprocess.check_output(
            cmd + ['--allow-escape-sequences'], stderr=subprocess.PIPE, timeout=60,
        )


def api(path):
    return json.loads(fetch(path))


def pages(endpoint, key=None):
    """Page through the rollout window. Never silently accept a truncated list."""
    separator = '&' if '?' in endpoint else '?'
    for page in range(1, 11):
        data = api(f'{endpoint}{separator}per_page=100&page={page}')
        items = data[key] if key else data
        yield from items
        if len(items) < 100:
            return
    raise ValueError('Excessive history, narrow the review window')


def previous():
    """Read only a prior successful run of this workflow on this repository's main."""
    runs = api('actions/workflows/ci-observations.yml/runs?branch=main&status=success&per_page=10')
    for run in runs['workflow_runs']:
        if (run['event'] not in {'schedule', 'workflow_dispatch'}
                or run['head_repository']['full_name'] != REPO or run['head_branch'] != 'main'):
            continue
        artifacts = api(f"actions/runs/{run['id']}/artifacts")['artifacts']
        for artifact in artifacts:
            if artifact['name'] != 'ci-observations' or artifact['expired']:
                continue
            with ZipFile(BytesIO(fetch(f"actions/artifacts/{artifact['id']}/zip"))) as archive:
                if archive.namelist() != [REPORT] or archive.getinfo(REPORT).file_size > 500_000:
                    raise ValueError('Unexpected observation artifact')
                return json.loads(archive.read(REPORT))
    return initial()


def plan_for(files, total):
    if not files or len(files) != total:
        raise ValueError('Incomplete PR diff')
    paths = {f[key] for f in files for key in ('filename', 'previous_filename') if f.get(key)}
    return ci.impact(sorted(paths), ci.configuration()['impact'])


def related(pr, runs):
    """Fork PRs can have an empty pull_requests array. Never match by branch alone."""
    head = pr['head']
    repo = (head.get('repo') or {}).get('full_name')
    matches = []
    for run in runs:
        numbers = {p['number'] for p in run['pull_requests']}
        if numbers:
            if pr['number'] in numbers:
                matches.append(run)
        elif (repo and run['head_branch'] == head['ref']
              and (run.get('head_repository') or {}).get('full_name') == repo):
            matches.append(run)
    return matches


def evidence(log, name):
    """Read one JSON environment block from the final job, never shell-evaluate it."""
    starts = list(re.finditer(rf'(?m)^\S+Z +{name}: +', log))
    if len(starts) != 1:
        raise ValueError('Missing or ambiguous gate data')
    value, _ = json.JSONDecoder().raw_decode(log, starts[0].end())
    return value


def validate_matrix(jobs, sha, floors):
    outputs = jobs['plan']['outputs']
    ci.verify(jobs, sha, outputs['sha'], floors)
    cells = ci.matrix('full')
    if json.loads(outputs['cells']) != cells or outputs['floors'] != str(floors).lower():
        raise ValueError('Observation matrix changed')
    for group, selected in ci.inventory(cells, floors).items():
        ci.check_receipts(jobs[group]['outputs'], selected, sha)


def log_of(jobs, name):
    job, = [j for j in jobs if j['name'] == name and j['conclusion'] == 'success']
    return fetch(f"actions/jobs/{job['id']}/logs").decode('utf-8', errors='replace')


def job_list(run_id, attempt):
    return list(pages(f'actions/runs/{run_id}/attempts/{attempt}/jobs', 'jobs'))


def expected_jobs(plan, config):
    """Require the full observation matrix even when the proposal is routine."""
    passed = {
        'Staged-source contracts', 'Introduced documentation references', 'docs / docs',
        'static / ruff (changed files)', 'Required checks', 'ci / Select platforms',
        'ci / Verify selected CI jobs', 'ci / stack import boundaries',
        'ci / combined numerical and rendering coverage', 'ci / build wheel from sdist',
    }
    skipped = set()
    cells = ci.inventory(ci.matrix('full'), plan['floors'])
    for c in cells['test']:
        passed.add(f"ci / pytest (core, {c['os']}, py{c['python-version']}, shard {c['shard']})")
    for c in cells['test-extras']:
        passed.add(f"ci / pytest (data + io extras, shard {c['shard']})")
    for group, title in (
        ('rendering', 'pytest ('),
        ('wheel-tests', 'installed wheel ('),
        ('lowest-dependencies', 'lowest direct dependencies (Python 3.11, '),
    ):
        for c in cells.get(group, ()):
            passed.add(f"ci / {title}{c['suite']}, shard {c['shard']})")
    if not plan['floors']:
        skipped.add('ci / lowest direct dependencies (Python 3.11, '
                    '${{ matrix.suite }}, shard ${{ matrix.shard }})')
    if plan['dependencies']:
        passed.update({'audit / audit (3.12)', 'audit / audit (3.13)'})
    else:
        skipped.add('audit')
    if plan['api']:
        passed.add('downstream / plan')
        passed.update('downstream / smoke (' + c['repository'] for c in config['consumers'])
    else:
        skipped.add('downstream')
    return Counter([(name, 'success') for name in passed]
                   + [(name, 'skipped') for name in skipped])


def check_jobs(jobs, plan, flags):
    """Check job names, multiplicity, conclusions and final shard steps."""
    selection = dict(plan, dependencies=flags['dependencies'] == 'true', api=flags['api'] == 'true')
    expected = expected_jobs(selection, ci.configuration())
    actual = Counter()
    for job in jobs:
        name = job['name']
        if name.startswith('downstream / smoke ('):
            name = name.split(',', 1)[0]
        actual[name, job['conclusion']] += 1
        if (name.startswith(('ci / pytest (', 'ci / installed wheel (',
                             'ci / lowest direct dependencies ('))
                and job['conclusion'] == 'success'):
            receipts = [s['conclusion'] for s in job['steps']
                        if 'ci_platform.receipt()' in s['name']]
            if receipts != ['success']:
                raise ValueError('Missing shard receipt')
    if expected != actual:
        raise ValueError('Unexpected hosted job inventory')
    passed = sum(n for (_, result), n in actual.items() if result == 'success')
    return passed, len(jobs) - passed


def history(runs, current, proposal='routine'):
    """Retain superseded failures. Identify risks a reduced core matrix could hide."""
    notes = []
    routine = ci.matrix('routine')
    excluded = {f"ci / pytest (core, {c['os']}, py{c['python-version']}, shard {c['shard']})"
                for c in ci.matrix('full') if c not in routine}
    for run in runs:
        for number in range(1, run['run_attempt'] + 1):
            if run['id'] == current['id'] and number == current['run_attempt']:
                continue
            if number == run['run_attempt'] and run['conclusion'] == 'success':
                continue
            prior = job_list(run['id'], number)
            failed = [j for j in prior if j['conclusion'] not in ('success', 'skipped')]
            omitted = any(j['name'] in excluded and j['conclusion'] != 'cancelled'
                          for j in failed)
            if proposal == 'full' and run['head_sha'] == current['head_sha']:
                omitted = False
            label = 'Possible omitted platform failure' if omitted else 'Prior incomplete run'
            notes.append(f"{label} [attempt {number}]({URL}/actions/runs/{run['id']}"
                         f"/attempts/{number}) with {len(failed)} unsuccessful jobs.")
    return notes


def inspect_run(pr, current, runs):
    """Compare the actual tested merge and full job results with the independent plan."""
    number = pr['number']
    head = pr['head']['sha']
    run_id, attempt = current['id'], current['run_attempt']
    files = list(pages(f'pulls/{number}/files'))
    detail = api(f'pulls/{number}')
    if detail['head']['sha'] != head or current['head_sha'] != head:
        raise ValueError('PR changed')
    plan = plan_for(files, detail['changed_files'])
    # Partial reruns keep successes from earlier attempts.
    jobs = list(pages(f'actions/runs/{run_id}/jobs?filter=latest', 'jobs'))
    gate = log_of(jobs, 'Required checks')
    needs = evidence(gate, 'OSS_NEEDS')
    sha = needs['ci']['outputs']['verified_sha']
    if not re.fullmatch('[0-9a-f]{40}', sha) or f'pull/{number}/merge' not in gate:
        raise ValueError('Unknown tested revision')
    parents = api(f'git/commits/{sha}')['parents']
    if [p['sha'] for p in parents] != [detail['base']['sha'], head]:
        raise ValueError('Different PR base or head')
    ci.validate_required(needs, ci.configuration(), plan, sha)
    matrix_log = log_of(jobs, 'ci / Verify selected CI jobs')
    validate_matrix(evidence(matrix_log, 'CI_NEEDS'), sha, plan['floors'])
    passed, skipped = check_jobs(jobs, plan, needs['preflight']['outputs'])
    coverage_log = log_of(jobs, 'ci / combined numerical and rendering coverage')
    total, = re.findall(r'(?m)^\S+Z +TOTAL +\d+ +\d+ +([\d.]+)%\s*$', coverage_log)
    coverage = float(total)
    if not 0 <= coverage <= 100:
        raise ValueError('Invalid coverage')
    notes = history(runs, current, plan['proposal'])
    if any(note.startswith('Possible omitted') for note in notes):
        return dict(pending='Check possible missed failure', run=run_id, notes=notes)
    if coverage < FLOOR:
        notes.append('Coverage below the 84.37% observation baseline.')
    return dict(head=head, tested=sha, run=run_id, attempt=attempt, scope=plan['scope'],
                proposal=plan['proposal'], passed=passed, skipped=skipped,
                coverage=coverage, notes=notes)


def update(rows, pr, runs):
    key = str(pr['number'])
    head = pr['head']['sha']
    matches = related(pr, runs)
    same_head = [r for r in matches if r['head_sha'] == head]
    old = rows.get(key, {})
    if not same_head:
        rows[key] = {'pending': 'No matching PR run'}
        return
    run = max(same_head, key=lambda r: r['id'])
    if run['status'] != 'completed' or run['conclusion'] != 'success':
        rows[key] = {'pending': 'Waiting for successful checks', 'run': run['id']}
        return
    if (old.get('head'), old.get('run'), old.get('attempt')) == (
            head, run['id'], run['run_attempt']):
        return
    try:
        rows[key] = inspect_run(pr, run, matches)
    except (ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as error:
        frame = error.__traceback__
        while frame.tb_next and frame.tb_next.tb_frame.f_code.co_filename == __file__:
            frame = frame.tb_next
        print(f"PR #{pr['number']}: {type(error).__name__} at observer line {frame.tb_lineno}")
        # Avoid printing PR-controlled log content into workflow commands or summaries.
        rows[key] = {'pending': 'Check revision, coverage or job evidence', 'run': run['id']}


def count(rows):
    return sum('pending' not in row for row in rows.values())


def summary(rows):
    lines = [f'## QIS observation review — {count(rows)}/{TARGET}', '',
             'Full validation remains enabled. A separate rollout decision is required.', '',
             '| PR | Head / tested | Scope | Proposal | Passed / skipped | Coverage | Run |',
             '|---|---|---|---|---|---|---|']
    notes = []
    scopes = set()
    for key in sorted(rows, key=int):
        row = rows[key]
        link = f'[#{key}]({URL}/pull/{key})'
        if 'pending' in row:
            run = f" [checks]({URL}/actions/runs/{row['run']})" if 'run' in row else ''
            notes.append(f"- {link} — {row['pending']}.{run}")
            notes.extend(f'- {link} — {note}' for note in row.get('notes', []))
            continue
        scopes.update(row['scope'])
        lines.append(f"| {link} | {row['head'][:7]} / {row['tested'][:7]} | "
                     f"{', '.join(row['scope'])} | {row['proposal']} | "
                     f"{row['passed']} / {row['skipped']} | {row['coverage']:.2f}% | "
                     f"[checks]({URL}/actions/runs/{row['run']}) |")
        notes.extend(f'- {link} — {note}' for note in row['notes'])
    missing = {'docs', 'utility', 'numerical'} - scopes
    if not any(len(r.get('scope', [])) > 1 for r in rows.values()):
        missing.add('mixed changes')
    if not any(r.get('proposal') == 'routine' for r in rows.values()):
        missing.add('routine proposal')
    if missing:
        notes.append('- Missing evidence for ' + ', '.join(sorted(missing)) + '.')
    lines += ['', '### Review notes', '', *notes]
    if count(rows) >= TARGET:
        lines += ['', 'Collection complete. Review exceptions and scope diversity before rollout.']
    return '\n'.join(lines) + '\n'


def run_local(local: Locals):
    """Refresh the snapshot without checking out or executing any PR content."""
    if local != Locals.REVIEW:
        raise ValueError(local)
    hosted = os.environ.get('GITHUB_ACTIONS') == 'true'
    rows = previous() if hosted else initial()
    runs = list(pages('actions/workflows/required.yml/runs?event=pull_request'
                      '&created=%3E%3D2026-12-31T07:45:08Z', 'workflow_runs'))
    candidates = []
    for pr in pages('pulls?state=all&base=main&sort=created&direction=desc'):
        if pr['number'] <= 316:
            break
        candidates.append(pr)
    # A new PR must not fill the last slot before a changed head is rechecked.
    for pr in candidates:
        if str(pr['number']) in rows:
            update(rows, pr, runs)
    for pr in reversed(candidates):
        if count(rows) >= TARGET:
            break
        if str(pr['number']) not in rows:
            update(rows, pr, runs)
    report = summary(rows)
    if not hosted:
        print(report)
        return
    path = Path(os.environ['RUNNER_TEMP']) / REPORT
    path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding='utf-8')
    with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
        stream.write(report)
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as stream:
        print('complete=' + str(count(rows) >= TARGET).lower(), file=stream)
    if any('pending' in r or r.get('notes') for k, r in rows.items() if int(k) > 316):
        print('::warning::Review exceptions in the CI observation summary.')


if __name__ == '__main__':
    run_local(local=Locals.REVIEW)
