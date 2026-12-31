"""
The examples are documentation, so they are tested like documentation.

``examples/`` had three calls to symbols that were implemented, documented and not exported,
and every one of them raised ``AttributeError`` the moment anybody ran the file. Nothing caught
it, because nothing executes the examples: most of them pull prices from ``yfinance``, so they
cannot run on a core install or in CI.

This file closes that gap without needing the network. Four checks are static and run against
every example; the fifth executes the examples that need no data.

  1. the file parses,
  2. every ``qis.<name>`` reference resolves against the installed package,
  3. every ``from qis... import X`` names a module that exists on disk, and a symbol that
     exists in it when the module can be imported,
  4. every keyword argument passed to a ``qis`` callable exists in its signature,
  5. an example that needs no data actually runs, in a temporary directory.

Checks 2 and 4 are the two defect classes the plot smoke test found in exported API: a symbol
that is not there, and a keyword that is not there. Check 3 resolves module paths on the
filesystem rather than by importing, so an example whose module imports an optional extra is
still checked for existence.

An optional dependency is a skip, never a failure - the suite must pass on a core install.

What this does not cover, stated so the green tick is not read as more than it is:

  * vendor examples are statically checked here. ``example_regressions_test.py`` additionally
    runs selected public-data workflows against synthetic Yahoo-shaped downloads, including
    files with optional Bloomberg branches. Live vendor availability remains outside CI.
  * callables taking ``**kwargs`` accept any keyword, so check 4 skips
    them. ``plot_time_series_2ax`` is one of them, which is why the ``trend_line`` typo was
    silent; only the plot smoke test finds that class.
"""
# packages
import ast
import importlib
import inspect
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from unittest.mock import patch
import pytest
# qis / project
import qis

REPO_ROOT = Path(qis.__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT.joinpath('examples')
IS_REPOSITORY_CHECKOUT = REPO_ROOT.joinpath('pyproject.toml').is_file()

pytestmark = pytest.mark.skipif(
    not IS_REPOSITORY_CHECKOUT,
    reason='repository examples are absent from an installed wheel')

# Conservative filter: a mention may belong to a non-default branch. Targeted offline
# integration tests exercise those workflows separately with replaced download boundaries.
NETWORK_MARKERS = ('yfinance', 'yf.', 'bbg_fetch', 'pandas_datareader', 'blpapi')

# These reports import their Yahoo loader, so scanning their own source misses the download.
# Keep their full rendering coverage by explicitly selecting their existing synthetic modes.
SYNTHETIC_FACTSHEETS = {
    EXAMPLES_DIR / 'factsheets' / name for name in (
        'multi_assets_reporting_frequencies.py',
        'multi_strategy_reporting_frequencies.py',
        'strategy_benchmark_reporting_frequencies.py',
    )
}

# These runners use the configured output directory unless given an explicit path.
PLOT_OUTPUTS = {
    EXAMPLES_DIR / 'plots/dual_axis_figure.py': ('PLOT', 'test_price_report_*.pdf'),
    EXAMPLES_DIR / 'portfolios/optimal_leverage.py': ('ONE_FACTOR_PLOTS', 'beta_target_0.00.PNG'),
}

# aliases an example may bind the top-level package to; only the plain one is checked, since
# the others alias submodules whose contents are internal and free to change
QIS_ALIAS = 'qis'

RUN_TIMEOUT_SECONDS = 300


def _example_files() -> List[Path]:
    """every example module, sorted, excluding __init__ and the shared helpers package."""
    return sorted(path for path in EXAMPLES_DIR.rglob('*.py') if path.name != '__init__.py')


def _is_offline(path: Path) -> bool:
    """True when the example reaches no data vendor and can be executed here."""
    if path in SYNTHETIC_FACTSHEETS:
        return True
    source = path.read_text(encoding='utf-8', errors='ignore')
    return not any(marker in source for marker in NETWORK_MARKERS)


EXAMPLE_FILES = _example_files()
EXAMPLE_IDS = [str(path.relative_to(EXAMPLES_DIR)) for path in EXAMPLE_FILES]


def _offline_cases():
    """Give each factsheet reporting frequency its own subprocess and deadline."""
    for path in EXAMPLE_FILES:
        label = str(path.relative_to(EXAMPLES_DIR))
        if path in SYNTHETIC_FACTSHEETS:
            for frequency in qis.ReportingFrequency:
                yield pytest.param(path, frequency.name, id=f'{label}-{frequency.name.lower()}')
        elif _is_offline(path):
            yield pytest.param(path, None, id=label)


def test_examples_are_found() -> None:
    """the root examples directory is populated, so parametrized checks cannot pass empty."""
    assert EXAMPLE_FILES, f"no Python examples found below {EXAMPLES_DIR}"


def test_example_index_covers_modules() -> None:
    """The index names every example and helper, including offline entry points."""
    index = EXAMPLES_DIR.joinpath('README.md').read_text(encoding='utf-8')
    missing = [str(path.relative_to(EXAMPLES_DIR)) for path in EXAMPLE_FILES
               if path.name not in index]
    assert not missing, f'Examples missing from the index: {missing}'


def _parse(path: Path) -> ast.Module:
    """parse an example, reporting the file rather than a bare SyntaxError."""
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def _qis_attribute_references(tree: ast.Module) -> Set[str]:
    """collect the names in every ``qis.<name>`` expression."""
    names = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == QIS_ALIAS):
            names.add(node.attr)
    return names


def _qis_import_targets(tree: ast.Module) -> Set[Tuple[str, Optional[str]]]:
    """collect ``(module, symbol)`` for every import that reaches into qis."""
    targets = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module is not None and node.module.split('.')[0] == QIS_ALIAS:
                for alias in node.names:
                    targets.add((node.module, None if alias.name == '*' else alias.name))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] == QIS_ALIAS:
                    targets.add((alias.name, None))
    return targets


def _module_exists_on_disk(module: str) -> bool:
    """True when a dotted qis module path has a file or package directory behind it."""
    relative = Path(*module.split('.')[1:])  # drop the leading 'qis'
    package_root = Path(qis.__file__).parent
    return (package_root.joinpath(relative).with_suffix('.py').is_file()
            or package_root.joinpath(relative, '__init__.py').is_file())


def _import_or_none(module: str) -> Optional[object]:
    """import a module, returning None when an optional third-party dependency is missing."""
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


@pytest.mark.parametrize('path', EXAMPLE_FILES, ids=EXAMPLE_IDS)
def test_example_parses(path: Path) -> None:
    """an example that does not parse is not documentation."""
    _parse(path)


@pytest.mark.parametrize('path', EXAMPLE_FILES, ids=EXAMPLE_IDS)
def test_example_qis_attributes_resolve(path: Path) -> None:
    """
    every ``qis.<name>`` in an example is exported or is a submodule.

    This is the check that would have caught ``qis.unsmooth_returns_glm``,
    ``qis.unsmooth_returns_ar1_ewma`` and ``qis.compute_ar1_unsmoothed_prices`` - all three
    implemented and documented, none exported, all three an ``AttributeError`` on the first line
    of the example that used them.
    """
    unresolved = []
    for name in sorted(_qis_attribute_references(_parse(path))):
        if hasattr(qis, name):
            continue
        if _module_exists_on_disk(f'qis.{name}'):
            continue
        unresolved.append(name)
    assert not unresolved, (f"{path.name} references qis.<name> that does not exist: "
                            f"{unresolved}. export it, or fix the example")


@pytest.mark.parametrize('path', EXAMPLE_FILES, ids=EXAMPLE_IDS)
def test_example_qis_imports_resolve(path: Path) -> None:
    """
    every qis module an example imports from exists, and the symbol exists in it.

    Module paths are resolved on the filesystem, so an example importing a module that needs an
    optional extra is still checked. The symbol check is skipped for those, since the module
    cannot be imported to look inside it.
    """
    missing_modules, missing_symbols = [], []
    targets = sorted(_qis_import_targets(_parse(path)),
                     key=lambda target: (target[0], target[1] or ''))
    for module, symbol in targets:
        if not _module_exists_on_disk(module):
            missing_modules.append(module)
            continue
        if symbol is None:
            continue
        imported = _import_or_none(module)
        if imported is None:
            continue  # an optional dependency, not a defect
        if not hasattr(imported, symbol):
            missing_symbols.append(f"{module}.{symbol}")
    assert not missing_modules, (f"{path.name} imports qis modules that do not exist: "
                                 f"{missing_modules}")
    assert not missing_symbols, f"{path.name} imports symbols that do not exist: {missing_symbols}"


@pytest.mark.parametrize('path', EXAMPLE_FILES, ids=EXAMPLE_IDS)
def test_example_keyword_arguments_exist(path: Path) -> None:
    """
    every keyword an example passes to a qis callable is in that callable's signature.

    ``plot_prices_2ax`` passed ``trend_line`` to a function taking ``trend_line1`` /
    ``trend_line2``; the argument was silently swallowed. Callables taking ``**kwargs`` accept
    anything and are skipped, so this checks the signatures where it can be checked.
    """
    unknown: List[str] = []
    for node in ast.walk(_parse(path)):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if not (isinstance(function, ast.Attribute)
                and isinstance(function.value, ast.Name)
                and function.value.id == QIS_ALIAS):
            continue
        obj = getattr(qis, function.attr, None)
        if obj is None or not callable(obj):
            continue
        try:
            signature = inspect.signature(obj)
        except (ValueError, TypeError):
            continue  # a builtin or C-implemented callable with no introspectable signature
        if any(parameter.kind == parameter.VAR_KEYWORD
               for parameter in signature.parameters.values()):
            continue
        for keyword in node.keywords:
            if keyword.arg is not None and keyword.arg not in signature.parameters:
                unknown.append(f"line {node.lineno}: {function.attr}({keyword.arg}=...)")
    assert not unknown, f"{path.name} passes keywords that do not exist: {unknown}"


def _missing_optional_dependency(stderr: str) -> Optional[str]:
    """
    return the optional dependency an example could not import, or None.

    Two shapes appear: a bare ``ModuleNotFoundError`` from an ``import``, and the ``ImportError``
    a library raises when it needs an engine it cannot find - pandas says
    ``Unable to find a usable engine`` for parquet rather than naming a module. A missing qis
    module is a defect, not an extra, and is not matched here.
    """
    for name in re.findall(r"ModuleNotFoundError: No module named '([^']+)'", stderr):
        if name.split('.')[0] != QIS_ALIAS:
            return name
    import_errors = re.findall(r"^ImportError: (.+)$", stderr, flags=re.MULTILINE)
    if len(import_errors) > 0:
        return import_errors[-1]
    return None


def _run_synthetic_factsheet(module: str, output_path: str, frequency: str) -> None:
    """Render both report spans at one frequency without attempting a vendor download."""
    provider = importlib.import_module('examples.factsheets.strategy_reporting_frequencies')
    with patch.object(
            provider, 'fetch_universe_data',
            side_effect=AssertionError('factsheet tests must not download prices')) as fetch:
        example = importlib.import_module(module)
        with patch.object(example, 'REPORTING_FREQUENCIES', (qis.ReportingFrequency[frequency],)):
            example.run_local(local=example.Locals.SYNTHETIC, output_path=output_path)
    # The loader catches download errors and falls back to synthetic data. Raising alone
    # would therefore let an attempted download pass; check the recorded call afterwards.
    fetch.assert_not_called()


@pytest.mark.parametrize('attempt_download', [False, True])
def test_run_synthetic_factsheet_detects_caught_download(attempt_download, monkeypatch, tmp_path):
    """A caught download error must not make the offline guard silently succeed."""
    module = 'examples.factsheets.strategy_benchmark_reporting_frequencies'
    example = importlib.import_module(module)
    provider = importlib.import_module('examples.factsheets.strategy_reporting_frequencies')
    frequency = qis.ReportingFrequency.MONTHLY

    def run_local(local, output_path):
        assert local is example.Locals.SYNTHETIC
        assert output_path == str(tmp_path)
        assert example.REPORTING_FREQUENCIES == (frequency,)
        if attempt_download:
            try:
                provider.fetch_universe_data()
            except AssertionError:
                pass

    monkeypatch.setattr(example, 'run_local', run_local)
    if attempt_download:
        with pytest.raises(AssertionError, match='fetch_universe_data'):
            _run_synthetic_factsheet(module, str(tmp_path), frequency.name)
    else:
        _run_synthetic_factsheet(module, str(tmp_path), frequency.name)


@pytest.fixture(scope='module')
def offline_runs(request, tmp_path_factory):
    """Overlap independent interpreters, respecting pytest selection and CI sharding."""
    # Keep directory allocation and pytest reporting on the main thread. Each worker
    # waits for one real child process with its own deadline and output directory.
    environment: Dict[str, str] = dict(os.environ)
    environment['MPLBACKEND'] = 'Agg'
    python_path = environment.get('PYTHONPATH')
    environment['PYTHONPATH'] = (str(REPO_ROOT) if python_path is None
                                 else os.pathsep.join((str(REPO_ROOT), python_path)))
    cases = [item.callspec.params for item in request.session.items
             if item.parent is request.node and item.obj is test_offline_example_runs]
    workers = min(4, os.cpu_count() or 1, len(cases))
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        runs = {}
        for case in cases:
            key = case['path'], case['frequency']
            folder = tmp_path_factory.mktemp('offline')
            runs[key] = pool.submit(_run_offline_example, *key, folder, environment)
        yield runs
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


@pytest.mark.parametrize(('path', 'frequency'), tuple(_offline_cases()))
def test_offline_example_runs(path: Path, frequency: Optional[str], offline_runs) -> None:
    """Require each selected example and its outputs to succeed independently."""
    missing = offline_runs[path, frequency].result()
    if missing is not None:
        pytest.skip(f"{path.name} needs an optional dependency: {missing}")


def _run_offline_example(path: Path, frequency: Optional[str], tmp_path: Path,
                         environment: Dict[str, str]) -> Optional[str]:
    """Run one offline example in isolation and validate its files."""
    module = '.'.join(('examples', *path.relative_to(EXAMPLES_DIR).with_suffix('').parts))
    command = [sys.executable, '-m', module]
    plot_output = PLOT_OUTPUTS.get(path)
    if plot_output is not None:
        mode, output_pattern = plot_output
        command = [
            sys.executable, '-c',
            'import importlib, sys; example = importlib.import_module(sys.argv[1]); '
            'example.run_local(local=example.Locals[sys.argv[2]], output_path=sys.argv[3])',
            module, mode, str(tmp_path),
        ]
    elif frequency is not None:
        command = [
            sys.executable, '-c',
            'import sys; from qis.tests.test_examples import _run_synthetic_factsheet; '
            '_run_synthetic_factsheet(sys.argv[1], sys.argv[2], sys.argv[3])',
            module, str(tmp_path), frequency,
        ]
    # The all-weather article builder writes post.html beside its script, so changing cwd
    # does not redirect it. Consequently, its test can pass while modifying the tracked
    # article, and that unrelated change could accidentally enter a later commit.
    # Use the builder's existing --output option to keep the rebuild in tmp_path.
    is_article_builder = path == EXAMPLES_DIR / 'all_weather_portfolio' / 'build_post.py'
    if is_article_builder:
        article = path.with_name('post.html')
        article_before = article.read_bytes()
        output = tmp_path / 'post.html'
        command.extend(['--output', str(output)])
    completed = subprocess.run(command,
                               cwd=str(tmp_path),
                               env=environment,
                               capture_output=True,
                               text=True,
                               timeout=RUN_TIMEOUT_SECONDS)
    if completed.returncode != 0:
        missing = _missing_optional_dependency(completed.stderr)
        if missing is not None:
            return missing
        tail = '\n'.join(completed.stderr.strip().splitlines()[-15:])
        raise AssertionError(f"{path.name} failed with exit code {completed.returncode}:\n{tail}")
    if is_article_builder:
        assert output.read_bytes(), "Temporary article HTML is empty"
        assert article.read_bytes() == article_before, "Tracked article HTML was modified"
    if plot_output is not None:
        files = list(tmp_path.glob(output_pattern))
        assert len(files) == 1
        assert files[0].stat().st_size > 0
    if frequency is not None:
        pdfs = list(tmp_path.glob('*.pdf'))
        assert len(pdfs) == 3
        assert all(pdf.stat().st_size > 0 for pdf in pdfs)
        pages = 0
        for window in ('long', 'short'):
            report, = tmp_path.glob(f'*_{frequency.lower()}_{window}_*.pdf')
            count = len(re.findall(rb'/Type\s*/Page\b', report.read_bytes()))
            assert count > 0, report.name
            pages += count
        combined, = tmp_path.glob('*_all_reporting_frequencies_*.pdf')
        assert len(re.findall(rb'/Type\s*/Page\b', combined.read_bytes())) == pages
    return None
