"""Branch-only platform benchmark. Never used by QIS required checks."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import ci_platform as ci

CONTROL = 'ARTURDESKTOP/qis-platform-control-20270101'
REDUCED = 'ARTURDESKTOP/qis-platform-reduced-20270101'
WINDOWS = {'os': 'windows-latest', 'python-version': '3.12', 'shard': 0, 'shards': 1}
GROUPS = {
    'test_quickstart': 'src/qis/tests/test_quickstart.py',
    'local_path_test': 'src/qis/tests/local_path_test.py',
    'file_utils_test': 'src/qis/tests/file_utils_test.py::TestCsv',
    'bars_series_colors_test': 'src/qis/plots/tests/bars_series_colors_test.py',
}


def select(event, branch):
    if event != 'push' or branch not in (CONTROL, REDUCED):
        raise ValueError('Not an isolated platform trial')
    full = ci.matrix('full')
    if branch == CONTROL:
        return full
    linux = [c for c in full if c['os'] == 'ubuntu-latest' and c['python-version'] == '3.12']
    if list(map(ci.cell_key, linux)) != ['ubuntu_312_0_2', 'ubuntu_312_1_2']:
        raise ValueError('Both Linux numerical shards required')
    return linux + [WINDOWS]


def inputs():
    env = os.environ
    sha = ci.checkout(env['GITHUB_SHA'])
    if env['TARGET_SHA'] != sha or env['GITHUB_REPOSITORY'] != 'ArturSepp/QuantInvestStrats':
        raise ValueError('Unexpected trial source')
    return select(env['GITHUB_EVENT_NAME'], env['GITHUB_REF_NAME']), sha


def output(**values):
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as stream:
        for name, value in values.items():
            print(f'{name}={value}', file=stream)


def plan():
    cells, sha = inputs()
    print(f'Trial of {sha} with {len(cells)} platform jobs and all dependency floors')
    output(cells=json.dumps(cells), sha=sha, floors='true')


def check_smoke(path):
    cases = ET.parse(path).findall('.//testcase')
    modules = {part for case in cases for part in case.attrib['classname'].split('.')}
    if not GROUPS.keys() <= modules or any(
            case.find(tag) is not None
            for case in cases for tag in ('error', 'failure', 'skipped')):
        raise ValueError('Incomplete Windows smoke suite')
    print(f'Verified {len(cases)} tests across {len(GROUPS)} Windows smoke groups')


def smoke():
    if sys.platform != 'win32' or sys.version_info[:2] != (3, 12):
        raise ValueError('Windows Python 3.12 required')
    if os.environ['MPLBACKEND'].lower() != 'agg':
        raise ValueError('Headless Agg backend required')
    subprocess.run([sys.executable, '.github/scripts/check_stack_imports.py', '--check-root'],
                   check=True)
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'smoke.xml'
        subprocess.run([sys.executable, '-m', 'pytest', *GROUPS.values(), '--durations=10',
                        f'--junitxml={path}'], check=True)
        check_smoke(path)


def receipt():
    cells, sha = inputs()
    cell = json.loads(os.environ['CELL'])
    if cell not in cells:
        raise ValueError('Unexpected trial cell')
    if cell == WINDOWS:
        if os.environ['RUNNER_OS'] != 'Windows' or os.environ['SMOKE_RESULT'] != 'success':
            raise ValueError('Missing Windows evidence')
        output(**{ci.cell_key(cell): sha})
    else:
        if os.environ['NUMERICAL_RESULT'] != 'success':
            raise ValueError('Missing numerical evidence')
        ci.receipt()


def verify(results, cells, sha):
    proposed = results['plan']['outputs']
    ci.verify(results, sha, proposed['sha'], True)
    if json.loads(proposed['cells']) != cells or proposed['floors'] != 'true':
        raise ValueError('Trial plan changed')
    for name, expected in ci.inventory(cells, True).items():
        ci.check_receipts(results[name].get('outputs', {}), expected, sha)


def record_result():
    cells, sha = inputs()
    verify(json.loads(os.environ['CI_NEEDS']), cells, sha)
    output(sha=sha)
