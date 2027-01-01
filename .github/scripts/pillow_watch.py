"""Temporary read-only release and audit deadline monitor for QIS."""

from datetime import datetime, timedelta, timezone
from enum import Enum
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.request import urlopen

REPO = 'ArturSepp/QuantInvestStrats'
ADVISORY = 'GHSA-rr9w-vmjp-9cg9'
CVE = 'CVE-2026-137940'
DEADLINE = datetime(2027, 1, 5, tzinfo=timezone.utc)
BASELINE = '13.0.0'


class Locals(Enum):
    MONITOR = 1


def github(path):
    """Use only fixed public endpoints and this workflow's run history."""
    return json.loads(subprocess.check_output(['gh', 'api', path], timeout=30))


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{1,6}(\.[0-9]{1,6}){2}', value):
        raise ValueError('Expected a stable Pillow release number')
    return tuple(map(int, value.split('.')))


def evaluate(now, release, pypi, advisory, lock):
    """Distinguish release availability, a listed patch and the version in QIS."""
    if release['draft'] or release['prerelease']:
        raise ValueError('Expected the latest stable GitHub release')
    if not any(file['yanked'] is False for file in pypi['urls']):
        raise ValueError('No usable files for the reported PyPI release')
    if advisory['cve_id'] != CVE:
        raise ValueError('Wrong advisory')
    tag = release['tag_name'].removeprefix('v')
    published = pypi['info']['version']
    for value in (tag, published, lock):
        version(value)
    report = [
        '## Pillow release watch',
        f'Checked {now:%Y-%m-%d %H:%M UTC}. Audit exception ends by {DEADLINE:%Y-%m-%d %H:%M UTC}.',
        f'[GitHub](https://github.com/python-pillow/Pillow/releases/latest) {tag} · '
        f'[PyPI](https://pypi.org/project/pillow/) {published} · QIS lock {lock}',
        f'[{CVE}](https://github.com/advisories/{ADVISORY})',
    ]
    if advisory['withdrawn_at']:
        return 'withdrawn', '\n\n'.join(report + ['Advisory withdrawn. Review the exception.'])
    entry, = [v for v in advisory['vulnerabilities']
              if v['package']['name'].lower() == 'pillow' and v['package']['ecosystem'] == 'pip']
    patch = entry['first_patched_version']
    signals = []
    if patch:
        version(patch)
        signals.append(f'fix-{patch}')
        report.append(f'GitHub lists {patch} as the first patched version.')
        if version(published) < version(patch):
            report.append('The listed fix is not yet available on PyPI. Review the audit now.')
        elif version(lock) < version(patch):
            report.append('Update the QIS lock, run both audits and retire the exception.')
        else:
            report.append('Lock meets the listed patch level. Verify both audits.')
            return '', '\n\n'.join(report)
    else:
        report.append('Fix unconfirmed. Keep the current audit policy and review before expiry.')
        if entry['vulnerable_version_range'].strip() != '<= 13.0.0':
            signals.append('range-changed')
    if version(tag) > version(BASELINE):
        signals.append(f'github-{tag}')
    if version(published) > version(BASELINE):
        signals.append(f'pypi-{published}')
    for hours, stage in ((0, 'expired'), (24, '24h'), (48, '48h')):
        if DEADLINE - now <= timedelta(hours=hours):
            signals.append(stage)
            report.append('Deadline reached.' if not hours else f'At most {hours} hours remain.')
            break
    return '-'.join(signals), '\n\n'.join(report)


def already_sent(key):
    """Only a failed alert job with this exact status counts as a prior notification."""
    base = f'repos/{REPO}/actions'
    runs = github(f'{base}/workflows/pillow-watch.yml/runs?branch=main&status=failure&per_page=25')
    for run in runs['workflow_runs']:
        if run['event'] not in ('schedule', 'workflow_dispatch'):
            continue
        jobs = github(f"{base}/runs/{int(run['id'])}/jobs")['jobs']
        if any(job['name'] == f'Pillow alert {key}' and job['conclusion'] == 'failure'
               for job in jobs):
            return True
    return False


def run_local(local: Locals):
    if local != Locals.MONITOR:
        raise ValueError(local)
    lockfile = Path(__file__).resolve().parents[2] / 'uv.lock'
    with lockfile.open('rb') as stream:
        packages = tomllib.load(stream)['package']
    lock, = {p['version'] for p in packages if p['name'] == 'pillow'}
    release = github('repos/python-pillow/Pillow/releases/latest')
    advisory = github(f'advisories/{ADVISORY}')
    with urlopen('https://pypi.org/pypi/pillow/json', timeout=30) as response:
        pypi = json.load(response)
    now = datetime.now(timezone.utc)
    key, report = evaluate(now, release, pypi, advisory, lock)
    print(report)
    if os.environ.get('GITHUB_ACTIONS') == 'true':
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
            print(report, file=stream)
        alert = key if key and not already_sent(key) else ''
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as stream:
            print(f'alert={alert}', file=stream)
            print('expired=' + str(now >= DEADLINE).lower(), file=stream)


if __name__ == '__main__':
    run_local(local=Locals.MONITOR)
