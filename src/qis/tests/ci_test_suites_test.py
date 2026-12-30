"""CI partition contracts keep numerical tests in mixed reporting modules on every platform."""

import ast
import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


PLUGIN = Path(__file__).resolve().parents[3] / '.github' / 'ci_test_suites.py'
if not PLUGIN.exists():
    pytest.skip('CI routing is repository tooling, not part of the wheel', allow_module_level=True)
spec = importlib.util.spec_from_file_location('ci_test_suites_contract', PLUGIN)
routing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(routing)


@pytest.mark.parametrize('nodeid', [
    'portfolio/reports/tests/factsheet_facade_returns_test.py::'
    'test_daily_returns_compound_from_a_base_observation',
    'portfolio/reports/tests/asset_display_test.py::'
    'test_additive_series_conserve_each_date_and_keep_true_total',
    'portfolio/reports/tests/strategy_factsheet_test.py::'
    'test_brinson_assigns_interaction_to_selection_and_preserves_active_return',
    'portfolio/reports/tests/strategy_factsheet_test.py::'
    'test_rolling_benchmark_alpha_uses_lagged_displayed_betas_and_matching_span',
    'portfolio/reports/tests/strategy_factsheet_test.py::'
    'test_portfolio_betas_use_point_in_time_ewma_mean_adjustment',
    'portfolio/reports/tests/large_universe_factsheet_test.py::'
    'test_large_universe_top_bottom_contributors',
    'tests/test_reporting_conventions.py::test_total_return_is_frequency_invariant',
    'plots/tests/utils_test.py::test_group_colors_include_unobserved_categories_without_future_warning',
    'plots/tests/legend_missing_ratios_test.py::'
    'test_ratio_helper_uses_post_inception_windows_and_defines_all_missing',
    'portfolio/reports/tests/strategy_factsheet_test.py::test_future_numerical_regression',
])
def test_mixed_module_numerical_contracts_keep_full_matrix(nodeid):
    assert routing.suite_for('src/qis/' + nodeid) == 'numerical'


def test_only_known_export_and_pdf_examples_leave_the_core_matrix():
    prefix = 'tests/test_examples.py::test_offline_example_runs'
    export = 'tests/significance_example_test.py::test_export_uses_yaml_or_explicit_override'
    assert len(routing.EXAMPLE_IDS) == 14
    for nodeid in routing.EXAMPLE_IDS:
        assert routing.suite_for('src/qis/' + nodeid) == 'plots'
        assert _select([nodeid], 'numerical') == []
        assert _select([nodeid], 'plots') == [nodeid]
    pdf = f'{prefix}[factsheets/multi_assets_reporting_frequencies.py-daily]'
    assert pdf in routing.EXAMPLE_IDS
    assert {f'{export}[False]', f'{export}[True]'} <= routing.EXAMPLE_IDS
    for slash in ('\\', '\\\\'):
        windows = 'C:\\site-packages\\qis\\' + pdf.replace('factsheets/', 'factsheets' + slash)
        assert routing.canonical_nodeid(windows) == pdf
        assert routing.suite_for(windows) == 'plots'
    for item in (
        pdf.replace('daily', 'new'), pdf.replace('multi_assets', 'future'),
        pdf.replace('offline_example_runs', 'example_parses'), f'{export}[new]',
        'tests/significance_example_test.py::test_bootstrap_families_share_one_generated_index_matrix',
        'tests/significance_example_test.py::test_analytic_example_matches_independent_references',
        'tests/documentation_examples_test.py::test_documentation_examples_execute[docs/gallery.md]',
    ):
        assert routing.suite_for(item) == 'numerical'


def test_coverage_inventory_matches_actual_source_and_artifact_matrices(policy):
    jobs = _ci_jobs()
    extras = jobs['test-extras']['strategy']['matrix']['shard']
    rendering = jobs['rendering']['strategy']['matrix']['include']
    names = [f'numerical-{i}' for i in extras]
    names += [f"{cell['suite']}-{cell['shard']}" for cell in rendering]
    assert Counter(names) == Counter(policy.COVERAGE_SHARDS)
    for job in ('wheel-tests', 'lowest-dependencies'):
        cells = jobs[job]['strategy']['matrix']['include']
        assert Counter((c['suite'], c['shard'], c['shards']) for c in cells) == Counter(
            [('numerical', 0, 2), ('numerical', 1, 2)]
            + [(c['suite'], c['shard'], c['shards']) for c in rendering])
    steps = jobs['coverage']['steps']
    downloads = [s['with'] for s in steps if 'download-artifact' in s.get('uses', '')]
    assert downloads and all(s['pattern'] == 'ci-coverage-*' and not s.get('merge-multiple')
                             for s in downloads)
    command = next(s['run'] for s in steps if 'coverage combine' in s.get('run', ''))
    assert command.index('check_coverage') < command.index('coverage combine')
    assert 'coverage report --skip-covered' in command


@pytest.mark.parametrize('missing', ['artifact', 'file', 'empty', 'extra'])
def test_coverage_gate_requires_each_selected_shard(policy, tmp_path, missing):
    for name in policy.COVERAGE_SHARDS:
        folder = tmp_path / f'ci-coverage-{name}'
        folder.mkdir()
        data = folder / f'.coverage.{name}'
        data.write_bytes(b'coverage')
    policy.check_coverage(tmp_path)
    if missing == 'artifact':
        folder.rename(tmp_path / 'unrelated')
    elif missing == 'file':
        data.unlink()
    elif missing == 'empty':
        data.write_bytes(b'')
    else:
        (folder / '.coverage.unexpected').write_bytes(b'extra')
    with pytest.raises(ValueError, match='coverage'):
        policy.check_coverage(tmp_path)



def test_explicit_rendering_selectors_name_existing_tests():
    source = PLUGIN.parents[1] / 'src' / 'qis'
    for filename in routing.PLOT_FILES:
        assert (source / 'plots' / 'tests' / filename).is_file()
    for filename, selected in routing.FACTSHEET_TESTS.items():
        tree = ast.parse((source / filename).read_text(encoding='utf-8'))
        functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        assert selected <= functions, (
            f'{filename}: stale rendering selectors {selected - functions}')


@pytest.mark.parametrize(('nodeid', 'suite'), [
    ('perfstats/tests/returns_numpy_test.py::test_returns[float64]', 'numerical'),
    ('plots/tests/plot_smoke_test.py::test_exported_plot_function_draws[plot_df_table]', 'plots'),
    ('plots/tests/plot_smoke_test.py::'
     'test_exported_plot_function_draws[qis/docs/table.md]', 'plots'),
    ('portfolio/reports/tests/large_universe_factsheet_test.py::'
     'test_large_universe_appendices[no-groups-risk]', 'factsheets'),
    ('tests/test_reporting_conventions.py::test_panel_frequency_labels[DAILY]', 'factsheets'),
    ('tests/test_reporting_goldens.py::test_multi_asset_report_layout[MONTHLY]', 'factsheets'),
])
def test_partition_is_stable_across_checkout_and_wheel_paths(nodeid, suite):
    for prefix in ('src/qis/', 'C:\\site-packages\\qis\\', '/tmp/checkout/src/qis/'):
        assert routing.suite_for(prefix + nodeid) == suite
        for count in (2, 3, 4, 5):
            assert routing.shard_for(prefix + nodeid, count) == routing.shard_for(nodeid, count)


def _select(nodeids, suite='all', shard=0, count=1):
    options = {'--ci-suite': suite, '--ci-shard': shard, '--ci-shards': count}
    config = SimpleNamespace(
        getoption=options.__getitem__,
        hook=SimpleNamespace(pytest_deselected=lambda **kwargs: None),
    )
    items = [SimpleNamespace(nodeid=nodeid) for nodeid in nodeids]
    routing.pytest_collection_modifyitems(config, items)
    return [item.nodeid for item in items]


def test_partitions_cover_every_item_once_and_default_pytest_stays_whole():
    nodeids = [
        'src/qis/perfstats/tests/perf_stats_test.py::test_total_return',
        'src/qis/plots/tests/plot_smoke_test.py::test_exported_plot_function_draws[plot_df_table]',
    ] + [
        f'src/qis/tests/test_reporting_goldens.py::test_multi_asset_report_layout[{freq}]'
        for freq in ('DAILY', 'WEEKLY', 'MONTHLY', 'QUARTERLY')
    ]
    parts = [_select(nodeids, 'numerical'), _select(nodeids, 'plots')]
    parts += [_select(nodeids, 'factsheets', shard, 2) for shard in range(2)]
    flattened = [nodeid for part in parts for nodeid in part]
    assert sorted(flattened) == sorted(nodeids)
    assert len(flattened) == len(set(flattened))
    assert _select(nodeids) == nodeids


@pytest.mark.parametrize('count', [2, 3, 4, 5])
def test_numerical_shards_cover_the_unsplit_suite_once(count):
    nodeids = [f'src/qis/perfstats/tests/returns_numpy_test.py::test_return[{n}]'
               for n in range(200)]
    nodeids.append('src/qis/plots/tests/plot_smoke_test.py::test_exported_plot_function_draws')
    whole = _select(nodeids, 'numerical')
    parts = [_select(nodeids, 'numerical', shard, count) for shard in range(count)]
    assert all(parts)
    assert Counter(nodeid for part in parts for nodeid in part) == Counter(whole)
    assert _select(nodeids) == nodeids


def _ci_jobs():
    path = PLUGIN.with_name('workflows').joinpath('ci.yml')
    return yaml.safe_load(path.read_text(encoding='utf-8'))['jobs']


def test_every_supported_matrix_cell_runs_all_numerical_shards(policy):
    job = _ci_jobs()['test']
    assert job['strategy']['matrix']['include'] == '${{ fromJSON(needs.plan.outputs.cells) }}'
    cells = policy.matrix('full')
    expected = {('ubuntu-latest', version): 2 for version in ('3.11', '3.12', '3.13', '3.14')}
    expected.update({('windows-latest', '3.12'): 5, ('macos-latest', '3.12'): 2})
    assert Counter((cell['os'], cell['python-version'], cell['shard'], cell['shards'])
                   for cell in cells) == {
        (os, version, shard, count): 1
        for (os, version), count in expected.items() for shard in range(count)
    }
    command = next(step['run'] for step in job['steps'] if step.get('name') ==
                   'Run numerical and mixed-contract tests')
    assert '--ci-shard ${{ matrix.shard }} --ci-shards ${{ matrix.shards }}' in command


def test_extras_and_installed_wheel_keep_complete_numerical_coverage():
    jobs = _ci_jobs()
    extras = jobs['test-extras']
    assert extras['strategy']['matrix']['shard'] == [0, 1, 2]
    execute = next(step for step in extras['steps'] if step.get('name') ==
                   'Run numerical tests with coverage')
    assert '--ci-shard ${{ matrix.shard }} --ci-shards 3' in execute['run']
    assert execute['env']['COVERAGE_FILE'].endswith('.coverage.numerical-${{ matrix.shard }}')
    upload = next(step['with'] for step in extras['steps'] if step.get('name') ==
                  'Retain numerical coverage')
    assert upload['name'] == 'ci-coverage-numerical-${{ matrix.shard }}'
    cells = jobs['wheel-tests']['strategy']['matrix']['include']
    assert Counter((cell['shard'], cell['shards']) for cell in cells
                   if cell['suite'] == 'numerical') == {
        (0, 2): 1, (1, 2): 1,
    }
    assert set(jobs['coverage']['needs']) == {'test-extras', 'rendering'}


def test_dependency_floor_shards_cover_every_test_once():
    job = _ci_jobs()['lowest-dependencies']
    assert job['strategy']['fail-fast'] is False
    cells = job['strategy']['matrix']['include']
    assert Counter((cell['suite'], cell['shard'], cell['shards']) for cell in cells) == {
        ('numerical', 0, 2): 1, ('numerical', 1, 2): 1,
        ('plots', 0, 1): 1,
        ('factsheets', 0, 2): 1, ('factsheets', 1, 2): 1,
    }
    nodeids = [f'src/qis/perfstats/tests/returns_numpy_test.py::test_return[{n}]'
               for n in range(200)]
    nodeids += ['src/qis/plots/tests/plot_smoke_test.py::test_exported_plot_function_draws']
    nodeids += [f'src/qis/tests/test_reporting_goldens.py::test_multi_asset_report_layout[{n}]'
                for n in range(20)]
    parts = [_select(nodeids, cell['suite'], cell['shard'], cell['shards']) for cell in cells]
    assert all(parts)
    assert Counter(nodeid for part in parts for nodeid in part) == Counter(nodeids)

    command = next(step['run'] for step in job['steps'] if step.get('name') ==
                   'Test declared dependency floors without live provider credentials')
    assert '-p ci_test_suites --ci-suite ${{ matrix.suite }}' in command
    assert '--ci-shard ${{ matrix.shard }} --ci-shards ${{ matrix.shards }}' in command


@pytest.mark.parametrize(('suite', 'shard', 'count'), [
    ('plots', -1, 2), ('factsheets', 2, 2), ('plots', 0, 0),
    ('numerical', 2, 2), ('numerical', 5, 5), ('all', 1, 2),
])
def test_invalid_shards_fail_instead_of_silently_skipping_tests(suite, shard, count):
    with pytest.raises(pytest.UsageError):
        _select([], suite, shard, count)


def _workflow(name):
    return yaml.safe_load(PLUGIN.with_name('workflows').joinpath(name + '.yml').read_text(
        encoding='utf-8'))


@pytest.fixture
def policy():
    spec = importlib.util.spec_from_file_location('ci_platform', PLUGIN.with_name('ci_platform.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_trial_keeps_full_matrix_and_records_portable_changes(policy):
    portable = ['README.md', 'docs/returns.md', 'CHANGELOG.md']
    assert policy.profiles('pull_request', 'observe', portable) == ('routine', 'full')
    assert policy.profiles('pull_request', 'routine', portable) == ('routine', 'routine')
    assert policy.profiles('pull_request', 'full', portable) == ('routine', 'full')
    full = policy.matrix('full')
    assert policy.matrix('routine') == [c for c in full if c['os'] != 'macos-latest']
    assert len(policy.matrix('routine')) == 13


@pytest.mark.parametrize('path', [
    'src/qis/local_path.py', 'src/qis/file_utils.py', 'src/qis/utils/np_ops.py',
    'src/qis/plots/plot.py', 'src/qis/settings.yaml', 'pyproject.toml', 'uv.lock',
    '.github/workflows/ci.yml', 'docs/conf.py', 'new/path', 'docs/unsafe.md\nfile',
])
def test_mixed_or_uncertain_changes_require_macos(policy, path):
    assert policy.profiles('pull_request', 'routine', ['README.md', path]) == ('full', 'full')


def test_default_and_non_pr_events_keep_both_macos_shards(policy):
    for event in ('schedule', 'workflow_dispatch', 'push', 'unknown'):
        assert policy.profiles(event, 'routine', ['README.md']) == ('full', 'full')
    assert policy.profiles('pull_request', 'routine', []) == ('full', 'full')
    required = _workflow('required')['jobs']
    assert required['ci']['with']['profile'] == 'routine'
    assert required['required']['if'] == 'always()'
    assert 'ci' in required['required']['needs']
    assert _workflow('ci')[True]['workflow_call']['inputs']['profile']['default'] == 'full'


def test_full_ci_evidence_is_bound_to_release_commit(policy):
    sha = 'a' * 40
    jobs = _workflow('ci')['jobs']
    receipt = jobs['verified']
    assert receipt['if'] == 'always()'
    assert set(receipt['needs']) == set(jobs) - {'verified'}
    results = {name: {'result': 'success'} for name in receipt['needs']}
    results['lowest-dependencies']['result'] = 'skipped'
    assert policy.verify(results, sha, sha, False) == sha
    for wrong in ('', 'b' * 40):
        with pytest.raises(ValueError):
            policy.verify(results, sha, wrong, False)
    for status in ('skipped', 'failure', 'cancelled', 'missing'):
        with pytest.raises(ValueError):
            policy.verify({**results, 'test': {'result': status}}, sha, sha, False)
    with pytest.raises(ValueError):
        policy.verify({}, sha, sha, False)
    with pytest.raises(ValueError):
        policy.verify(results, sha, sha, True)


def test_release_and_nightly_require_locked_full_ci():
    release = _workflow('release')['jobs']
    assert release['full-ci']['with'] == {
        'profile': 'full', 'revision': '${{ needs.validate.outputs.sha }}'}
    assert release['full-ci']['uses'] == './.github/workflows/ci.yml'
    for job in ('publish', 'release-page'):
        assert 'full-ci' in release[job]['needs']
        condition = release[job]['if']
        assert "needs.full-ci.result == 'success'" in condition
        assert "needs.validate.outputs.sha != ''" in condition
        assert 'needs.full-ci.outputs.verified_sha == needs.validate.outputs.sha' in condition

    ci = _workflow('ci')
    for job in ci['jobs'].values():
        for step in job.get('steps', []):
            if step.get('uses', '').startswith('actions/checkout@'):
                assert step['with']['ref'] == '${{ inputs.revision || github.sha }}'
    assert ci[True]['schedule'] == [{'cron': '37 3 * * *'}]
    nightly = _workflow('nightly')
    assert nightly[True]['schedule'] == [{'cron': '37 15 * * *'}]
    assert nightly['jobs']['locked']['uses'] == './.github/workflows/required.yml'
    assert "github.event.schedule == '37 3 * * *'" in ci['jobs']['lowest-dependencies']['if']


def test_planner_records_profile_and_requires_exact_checkout(policy, monkeypatch, tmp_path):
    sha = 'a' * 40
    output = tmp_path / 'output'
    summary = tmp_path / 'summary'
    for key, value in {
        'TARGET_SHA': sha, 'GITHUB_EVENT_NAME': 'pull_request',
        'PROFILE': _workflow('required')['jobs']['ci']['with']['profile'],
        'BASE_SHA': 'b' * 40, 'GITHUB_OUTPUT': str(output), 'GITHUB_STEP_SUMMARY': str(summary),
        'LIVE': 'false',
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(policy.subprocess, 'check_output', lambda *a, **kw: sha + '\n')
    monkeypatch.setattr(policy, 'changed_paths', lambda base: ['CHANGELOG.md'])
    policy.plan()
    assert 'Proposed **routine**, running **routine**' in summary.read_text(encoding='utf-8')
    cells = output.read_text(encoding='utf-8')
    assert cells.count('ubuntu-latest') == 8
    assert cells.count('windows-latest') == 5
    assert 'macos-latest' not in cells
    monkeypatch.setenv('TARGET_SHA', 'c' * 40)
    with pytest.raises(ValueError, match='Checkout'):
        policy.plan()


def test_diff_preserves_both_rename_paths_and_falls_back_on_errors(policy, monkeypatch):
    diff = SimpleNamespace(returncode=0, stdout=b'src/qis/io.py\0docs/name.md\0')

    def simulate(args, **kwargs):
        assert '--no-renames' in args and '-z' in args
        return diff

    monkeypatch.setattr(policy.subprocess, 'run', simulate)
    assert policy.changed_paths('b' * 40) == ['src/qis/io.py', 'docs/name.md']
    diff.returncode = 128
    assert policy.changed_paths('b' * 40) == []
    assert policy.changed_paths('') == []
