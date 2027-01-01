"""Offline contracts for the temporary GitHub Pillow release watch."""

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.github/scripts'))
try:
    import pillow_watch as watch
finally:
    sys.path.pop(0)


def moment(day, hour=0):
    return datetime(2027, 1, day, hour, tzinfo=timezone.utc)


@pytest.fixture
def sources():
    return {
        'release': {'tag_name': '13.0.0', 'draft': False, 'prerelease': False},
        'pypi': {'info': {'version': '13.0.0'}, 'urls': [{'yanked': False}]},
        'advisory': {
            'cve_id': 'CVE-2026-137940', 'withdrawn_at': None,
            'vulnerabilities': [{
                'package': {'name': 'pillow', 'ecosystem': 'pip'},
                'first_patched_version': None, 'vulnerable_version_range': '<= 13.0.0',
            }],
        },
        'lock': '13.0.0',
    }


@pytest.mark.parametrize('day,hour,stage', [
    (2, 23, ''), (3, 0, '48h'), (3, 23, '48h'), (4, 0, '24h'), (5, 0, 'expired'),
])
def test_deadline(sources, day, hour, stage):
    key, report = watch.evaluate(moment(day, hour), **sources)
    assert key == stage
    assert '2027-01-05 00:00 UTC' in report


def test_release_is_not_proof_of_a_fix(sources):
    sources['release']['tag_name'] = 'v13.0.1'
    key, report = watch.evaluate(moment(1), **sources)
    assert key and '13.0.1' in key and 'unconfirmed' in report
    sources['pypi']['info']['version'] = '13.0.1'
    published, report = watch.evaluate(moment(1), **sources)
    assert published and key != published and 'unconfirmed' in report
    sources['advisory']['vulnerabilities'][0]['first_patched_version'] = '13.0.1'
    patched, report = watch.evaluate(moment(1), **sources)
    assert patched and patched != published and 'Update' in report
    sources['lock'] = '13.0.1'
    assert watch.evaluate(moment(4), **sources)[0] == ''


def test_advisory_before_publication_or_withdrawn(sources):
    sources['advisory']['vulnerabilities'][0]['first_patched_version'] = '13.0.1'
    key, report = watch.evaluate(moment(1), **sources)
    assert key and 'not yet' in report
    sources['advisory']['withdrawn_at'] = '2027-01-01'
    assert watch.evaluate(moment(1), **sources)[0] == 'withdrawn'


def test_untrusted_or_incomplete_data_fails_closed(sources):
    for field, value in [('draft', True), ('prerelease', True), ('tag_name', '13.0.1\nfoo=1')]:
        changed = deepcopy(sources)
        changed['release'][field] = value
        with pytest.raises(ValueError):
            watch.evaluate(moment(1), **changed)
    sources['pypi']['urls'][0]['yanked'] = True
    with pytest.raises(ValueError):
        watch.evaluate(moment(1), **sources)
    sources['pypi']['urls'][0]['yanked'] = False
    sources['advisory']['vulnerabilities'] = []
    with pytest.raises(ValueError):
        watch.evaluate(moment(1), **sources)


def test_only_a_previous_alert_suppresses_a_repeat(monkeypatch):
    runs = {'workflow_runs': [{'id': 101, 'event': 'schedule'}]}
    job = {'name': 'Pillow alert 48h', 'conclusion': 'failure'}
    monkeypatch.setattr(watch, 'github', lambda url: {'jobs': [job]} if url.endswith('/jobs')
                        else runs)
    assert watch.already_sent('48h')
    assert not watch.already_sent('24h')
    job['conclusion'] = 'skipped'
    assert not watch.already_sent('48h')


@pytest.mark.parametrize('day,seen,alert,expired', [
    (1, False, '', 'false'), (3, False, '48h', 'false'), (3, True, '', 'false'),
    (4, False, '24h', 'false'), (5, False, 'expired', 'true'),
])
def test_hosted_outputs(monkeypatch, tmp_path, sources, day, seen, alert, expired):
    from io import BytesIO
    import json
    from types import SimpleNamespace

    monkeypatch.setattr(watch, 'datetime', SimpleNamespace(now=lambda tz: moment(day)))
    monkeypatch.setattr(watch, 'github', lambda path: sources['release']
                        if path.endswith('/latest') else sources['advisory'])
    monkeypatch.setattr(watch, 'urlopen', lambda *a, **kw:
                        BytesIO(json.dumps(sources['pypi']).encode()))
    monkeypatch.setattr(watch, 'already_sent', lambda key: seen)
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    monkeypatch.setenv('GITHUB_OUTPUT', str(tmp_path / 'outputs'))
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', str(tmp_path / 'summary'))
    watch.run_local(watch.Locals.MONITOR)
    assert (tmp_path / 'outputs').read_text().splitlines() == [
        f'alert={alert}', f'expired={expired}']
    assert watch.CVE in (tmp_path / 'summary').read_text(encoding='utf-8')


def test_workflow_isolated_from_pr_checks():
    path = ROOT / '.github/workflows/pillow-watch.yml'
    workflow = yaml.safe_load(path.read_text(encoding='utf-8'))
    events = workflow.get('on', workflow.get(True))
    assert set(events) == {'schedule', 'workflow_dispatch'}
    assert events['schedule'] == [{'cron': '43 * 1-5 1 *'}]
    assert workflow['permissions'] == {}
    jobs = workflow['jobs']
    assert set(jobs['monitor']['permissions'].values()) == {'read'}
    assert 'refs/heads/main' in jobs['monitor']['if']
    assert 'permissions' not in jobs['alert']
    assert 'expired' in jobs['pause']['if']
    assert jobs['pause']['permissions'] == {'actions': 'write'}
    step, = jobs['pause']['steps']
    assert step['run'].endswith('/pillow-watch.yml/disable')
