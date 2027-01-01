"""Contract checks for the isolated platform experiment."""

import importlib
import json
from pathlib import Path
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.github'))
try:
    trial = importlib.import_module('platform_trial')
finally:
    sys.path.pop(0)


def workflow(name):
    file = ROOT / '.github' / 'workflows' / (name + '.yml')
    return yaml.safe_load(file.read_text(encoding='utf-8'))


def test_push_isolation_and_unchanged_shared_checks():
    parent = workflow('platform-trial')
    triggers = parent.get('on', parent.get(True))
    assert triggers == {'push': {'branches': [trial.CONTROL, trial.REDUCED]}}
    assert parent['permissions'] == {'contents': 'read'}
    assert parent['jobs']['required']['name'] != 'Required checks'
    for job, spec in workflow('required')['jobs'].items():
        if job not in {'ci', 'required'}:
            assert parent['jobs'][job] == spec
    core = workflow('platform-trial-core')
    assert set(core.get('on', core.get(True))) == {'workflow_call'}
    original = workflow('ci')['jobs']
    assert original.keys() == core['jobs'].keys()
    for job in original.keys() - {'plan', 'test', 'verified'}:
        assert core['jobs'][job] == original[job]


@pytest.mark.parametrize('branch', [trial.CONTROL, trial.REDUCED])
def test_core_receipt_wiring(branch, tmp_path, monkeypatch):
    job = workflow('platform-trial-core')['jobs']['test']
    steps = {step['id']: step for step in job['steps'] if 'id' in step}
    env = steps['receipt']['env']
    assert env['NUMERICAL_RESULT'] == '${{ steps.numerical.outcome }}'
    assert env['SMOKE_RESULT'] == '${{ steps.smoke.outcome }}'
    assert steps['smoke']['if'] == 'matrix.shards == 1'
    assert steps['numerical']['if'] == 'matrix.shards != 1'
    sha = '7' * 40
    path = tmp_path / 'evidence'
    monkeypatch.setattr(trial.ci, 'checkout', lambda expected: sha)
    for key, value in {
        'GITHUB_SHA': sha, 'TARGET_SHA': sha, 'GITHUB_JOB': 'test', 'GITHUB_REF_NAME': branch,
        'GITHUB_REPOSITORY': 'ArturSepp/QuantInvestStrats', 'GITHUB_EVENT_NAME': 'push',
        'GITHUB_OUTPUT': str(path),
    }.items():
        monkeypatch.setenv(key, value)
    cells = trial.select('push', branch)
    for cell in cells:
        monkeypatch.setenv('CELL', json.dumps(cell))
        monkeypatch.setenv('RUNNER_OS', 'Windows' if cell['os'] == 'windows-latest' else 'Linux')
        monkeypatch.setenv('SMOKE_RESULT', 'skipped')
        monkeypatch.setenv('NUMERICAL_RESULT', 'skipped')
        with pytest.raises(ValueError):
            trial.receipt()
        monkeypatch.setenv('SMOKE_RESULT' if cell['shards'] == 1 else 'NUMERICAL_RESULT', 'success')
        trial.receipt()
        assert trial.ci.cell_key(cell) in job['outputs']
    trial.ci.check_receipts(dict(line.split('=') for line in path.read_text().splitlines()),
                            cells, sha)


def test_selection_is_restricted_to_benchmark_pushes():
    assert trial.select('push', trial.CONTROL) == trial.ci.matrix('full')
    subset = trial.select('push', trial.REDUCED)
    assert list(map(trial.ci.cell_key, subset)) == [
        'ubuntu_312_0_2', 'ubuntu_312_1_2', 'windows_312_0_1']
    for event, ref in [('push', 'main'), ('pull_request', trial.REDUCED),
                       ('workflow_dispatch', trial.REDUCED), ('schedule', trial.CONTROL)]:
        with pytest.raises(ValueError):
            trial.select(event, ref)


@pytest.mark.parametrize('ref', ['control', 'reduced'])
def test_gate_rejects_missing_wrong_or_skipped_evidence(ref):
    sha = 'a' * 40
    cells = trial.select('push', trial.CONTROL if ref == 'control' else trial.REDUCED)
    jobs = {name: {'result': 'success'} for name in ('plan', 'coverage', 'stack-policy', 'wheel')}
    jobs['plan']['outputs'] = {'sha': sha, 'cells': json.dumps(cells), 'floors': 'true'}
    for name, selected in trial.ci.inventory(cells, True).items():
        outputs = {trial.ci.cell_key(c): sha for c in selected}
        jobs[name] = {'result': 'success', 'outputs': outputs}
    trial.verify(jobs, cells, sha)
    with pytest.raises(ValueError):
        trial.verify(jobs, cells, 'c' * 40)
    for name, job in jobs.items():
        job['result'] = 'skipped'
        with pytest.raises(ValueError):
            trial.verify(jobs, cells, sha)
        job['result'] = 'success'
        if name == 'plan':
            continue
        evidence = job.get('outputs', {})
        for key in list(evidence):
            del evidence[key]
            with pytest.raises(ValueError):
                trial.verify(jobs, cells, sha)
            evidence[key] = 'b' * 40
            with pytest.raises(ValueError):
                trial.verify(jobs, cells, sha)
            evidence[key] = sha
    jobs['plan']['outputs']['cells'] = '[]'
    with pytest.raises(ValueError):
        trial.verify(jobs, cells, sha)


def test_smoke_cannot_pass_with_missing_or_skipped_groups(tmp_path):
    path = tmp_path / 'tests.xml'
    cases = [f'<testcase classname="qis.tests.{name}" name="test_case"/>'
             for name in trial.GROUPS]
    path.write_text('<testsuite>' + ''.join(cases) + '</testsuite>')
    trial.check_smoke(path)
    for bad in [cases[:-1], [c.replace('/>', '><skipped/></testcase>') for c in cases]]:
        path.write_text('<testsuite>' + ''.join(bad) + '</testsuite>')
        with pytest.raises(ValueError):
            trial.check_smoke(path)
