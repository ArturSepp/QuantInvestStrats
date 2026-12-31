"""Offline checks for the read-only CI observation collector."""

import importlib
import json
from pathlib import Path
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.github'))
try:
    monitor = importlib.import_module('ci_observations')
finally:
    sys.path.pop(0)


@pytest.mark.parametrize('path', ['actions/jobs/12/logs', 'actions/artifacts/34/zip'])
def test_capture_formatted_responses(monkeypatch, capsys, path):
    calls = []
    raw = b'\x1b[31m::warning::untrusted\x1b[0m'

    def download(cmd, **options):
        calls.append(cmd.copy())
        if '--allow-escape-sequences' not in cmd:
            raise monitor.subprocess.CalledProcessError(
                1, cmd, stderr=b'pass --allow-escape-sequences to output it anyway')
        return raw

    monkeypatch.setattr(monitor.subprocess, 'check_output', download)
    assert monitor.fetch(path) == raw
    assert len(calls) == 2 and calls[1] == calls[0] + ['--allow-escape-sequences']
    assert capsys.readouterr() == ('', '')


def test_unrelated_api_failure_is_not_retried(monkeypatch):
    def reject(cmd, **options):
        assert '--allow-escape-sequences' not in cmd
        raise monitor.subprocess.CalledProcessError(1, cmd, stderr=b'HTTP 403')

    monkeypatch.setattr(monitor.subprocess, 'check_output', reject)
    with pytest.raises(monitor.subprocess.CalledProcessError):
        monitor.fetch('actions/jobs/12/logs')


def test_monitor_is_separate_from_pr_workflows():
    workflow = yaml.safe_load((ROOT / '.github/workflows/ci-observations.yml').read_text())
    assert set(workflow.get('on', workflow.get(True))) == {'schedule', 'workflow_dispatch'}
    assert workflow['permissions'] == {}
    review = workflow['jobs']['review']
    assert 'refs/heads/main' in review['if']
    assert set(review['permissions'].values()) == {'read'}
    pause = workflow['jobs']['pause']
    assert pause['if'] == "needs.review.outputs.complete == 'true'"
    assert pause['permissions'] == {'actions': 'write'}
    step, = pause['steps']
    assert step['run'].endswith('/ci-observations.yml/disable')


def test_diff_union_and_evidence_integrity():
    files = [{'filename': 'docs/new.md', 'previous_filename': 'src/qis/api.py'},
             {'filename': 'uv.lock', 'status': 'removed'}]
    plan = monitor.plan_for(files, 2)
    assert plan['proposal'] == 'full' and plan['api'] and plan['floors']
    with pytest.raises(ValueError):
        monitor.plan_for(files, 3)
    with pytest.raises(ValueError):
        monitor.plan_for([], 0)


def test_fork_and_duplicate_match():
    head = {'sha': 'a' * 40, 'repo': {'full_name': 'user/repo'}, 'ref': 'patch'}
    pr = {'number': 401, 'head': head}
    run = {'id': 201, 'head_repository': head['repo'], 'head_branch': 'patch',
           'head_sha': head['sha'], 'pull_requests': []}
    other = dict(run, head_repository={'full_name': 'another/repo'})
    assert monitor.related(pr, [other, run]) == [run]
    assert not monitor.related(pr, [dict(run, pull_requests=[{'number': 403}])])


def test_revision_and_receipt_validation():
    sha = 'a' * 40
    cells = monitor.ci.matrix('full')
    jobs = {j: {'result': 'success'} for j in (
        'plan', 'coverage', 'stack-policy', 'wheel')}
    jobs['plan']['outputs'] = {'sha': sha, 'cells': json.dumps(cells), 'floors': 'false'}
    jobs['lowest-dependencies'] = {'result': 'skipped'}
    for name, selected in monitor.ci.inventory(cells, False).items():
        outputs = {monitor.ci.cell_key(cell): sha for cell in selected}
        jobs[name] = {'result': 'success', 'outputs': outputs}
    monitor.validate_matrix(jobs, sha, False)
    with pytest.raises(ValueError):
        monitor.validate_matrix(jobs, 'b' * 40, False)
    jobs['test']['outputs'].popitem()
    with pytest.raises(ValueError):
        monitor.validate_matrix(jobs, sha, False)


def test_missing_and_ambiguous_evidence():
    line = '2026-12-31T07:42:25.3478035Z   CI_NEEDS: {"test": 1}\n'
    assert monitor.evidence(line, 'CI_NEEDS') == {'test': 1}
    for log in ('', line * 2, line[:-3]):
        with pytest.raises(ValueError):
            monitor.evidence(log, 'CI_NEEDS')


def test_only_distinct_reviewed_prs_count():
    report = monitor.initial()
    assert set(report) == {'314', '316'}
    assert monitor.count(report) == 2
    for number in range(400, 408):
        report[str(number)] = dict(report['316'], run=number)
    assert monitor.count(report) == 10
    report['401'] = {'pending': 'head changed'}
    assert monitor.count(report) == 9
    report['401'] = {'pending': 'missing evidence'}
    assert monitor.count(report) == 9


def test_prior_failures_distinguish_omitted_cells(monkeypatch):
    run = {'id': 10, 'run_attempt': 2, 'conclusion': 'success'}
    job = {'name': 'ci / pytest (core, windows-latest, py3.12, shard 0)',
           'conclusion': 'failure'}
    monkeypatch.setattr(monitor, 'job_list', lambda *_: [job])
    assert 'omitted' not in monitor.history([run], run)[0]
    job['name'] = 'ci / pytest (core, macos-latest, py3.12, shard 0)'
    assert 'omitted' in monitor.history([run], run)[0]
    job['conclusion'] = 'cancelled'
    assert 'omitted' not in monitor.history([run], run)[0]


def test_saved_state_and_changed_heads(monkeypatch):
    rows = monitor.initial()
    archive = monitor.BytesIO()
    with monitor.ZipFile(archive, 'w') as output:
        output.writestr(monitor.REPORT, json.dumps(rows))
    responses = iter([
        {'workflow_runs': [dict(event='workflow_dispatch', head_branch='main',
                                head_repository={'full_name': monitor.REPO}, id=5)]},
        {'artifacts': [dict(name='ci-observations', expired=False, id=6)]},
    ])
    monkeypatch.setattr(monitor, 'api', lambda _: next(responses))
    monkeypatch.setattr(monitor, 'fetch', lambda _: archive.getvalue())
    saved = monitor.previous()
    assert saved == rows
    pr = {'number': 317, 'head': {'sha': 'a' * 40}}
    run = dict(id=20, pull_requests=[pr], head_sha=pr['head']['sha'],
               run_attempt=1, status='completed', conclusion='success')
    calls = []

    def inspect(pr, run, matches):
        calls.append(run['id'])
        return dict(rows['316'], head=pr['head']['sha'], run=run['id'], attempt=run['run_attempt'])

    monkeypatch.setattr(monitor, 'inspect_run', inspect)
    for _ in range(2):
        monitor.update(saved, pr, [run])
    assert monitor.count(saved) == 3 and calls == [20]
    run.update(run_attempt=2, conclusion='failure')
    monitor.update(saved, pr, [run])
    assert monitor.count(saved) == 2
    pr['head']['sha'] = 'b' * 40
    monitor.update(saved, pr, [run])
    assert monitor.count(saved) == 2
    run.update(id=21, head_sha=pr['head']['sha'], conclusion='success')
    monitor.update(saved, pr, [run])
    assert monitor.count(saved) == 3 and calls == [20, 21]


@pytest.mark.parametrize('changed,complete', [(False, 'true'), (True, 'false')])
def test_refresh_before_stopping(monkeypatch, tmp_path, changed, complete):
    rows = monitor.initial()
    for n in range(318, 325):
        rows[str(n)] = dict(rows['316'], run=n)
    prs = [{'number': n} for n in range(324, 316, -1)]
    monkeypatch.setattr(monitor, 'previous', lambda: rows)
    monkeypatch.setattr(monitor, 'pages', lambda *args: [] if len(args) > 1 else prs)

    def refresh(rows, pr, runs):
        number = pr['number']
        rows[str(number)] = dict(rows['316'], run=number)
        if changed and number == 324:
            rows['324'] = {'pending': 'New head'}

    monkeypatch.setattr(monitor, 'update', refresh)
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    monkeypatch.setenv('RUNNER_TEMP', str(tmp_path))
    for name in ('GITHUB_OUTPUT', 'GITHUB_STEP_SUMMARY'):
        monkeypatch.setenv(name, str(tmp_path / name))
    monitor.run_local(monitor.Locals.REVIEW)
    assert (tmp_path / 'GITHUB_OUTPUT').read_text().strip() == f'complete={complete}'
    assert json.loads((tmp_path / monitor.REPORT).read_text()) == rows
    assert f'{monitor.count(rows)}/10' in (tmp_path / 'GITHUB_STEP_SUMMARY').read_text('utf-8')


def test_exact_job_inventory():
    plan = dict(floors=True, dependencies=True, api=True)
    flags = dict(dependencies='true', api='true')
    inventory = monitor.expected_jobs(plan, monitor.ci.configuration())
    receipt = {'name': 'ci_platform.receipt()', 'conclusion': 'success'}
    jobs = [dict(name=name, conclusion=result, steps=[receipt]) for name, result in inventory]
    assert monitor.check_jobs(jobs, plan, flags) == (len(jobs), 0)
    with pytest.raises(ValueError):
        monitor.check_jobs(jobs[:-1] + jobs[:1], plan, flags)
    receipt['conclusion'] = 'cancelled'
    with pytest.raises(ValueError):
        monitor.check_jobs(jobs, plan, flags)
