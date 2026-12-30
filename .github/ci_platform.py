"""Choose the QIS core test matrix and verify its result using only the standard library."""

import html
import json
import os
import re
import subprocess
from pathlib import Path


# Both PR profiles and full validation collect the same Linux coverage evidence.
COVERAGE_SHARDS = (
    'numerical-0', 'numerical-1', 'numerical-2', 'plots-0', 'factsheets-0', 'factsheets-1',
)


def check_coverage(directory):
    """Require one non-empty data file from each expected artifact before combining."""
    root = Path(directory)
    expected = {f"ci-coverage-{name}" for name in COVERAGE_SHARDS}
    found = {path.name for path in root.glob("ci-coverage-*")}
    if found != expected:
        raise ValueError(f"Unexpected coverage inventory: {sorted(found ^ expected)}")
    for name in COVERAGE_SHARDS:
        folder = root / f"ci-coverage-{name}"
        data = folder / f".coverage.{name}"
        if (list(folder.glob(".coverage.*")) != [data] or not data.is_file()
                or not data.stat().st_size):
            raise ValueError(f"Missing, empty or unexpected coverage data in {folder.name}")


def configuration():
    return json.loads(Path(__file__).with_name("oss-checks.json").read_text(encoding="utf-8"))


def category(path, utilities):
    """Classify one repo-relative path. Only explicit exceptions can be portable."""
    if (not path.isprintable() or "\\" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))):
        return "unknown"
    if (path in {"AGENTS.md", "README.md", "CHANGELOG.md"}
            or re.fullmatch(r"(?:src/qis/)?docs/(?:[\w.-]+/)*[\w.-]+\.md", path)):
        return "docs"
    if (path.startswith((".github/", ".githooks/", "tools/"))
            or path in {"pyproject.toml", "uv.lock", "setup.py", "MANIFEST.in", "docs/conf.py"}
            or path.rsplit("/", 1)[-1] in {"conftest.py", "pytest.ini", "tox.ini"}
            or path.startswith(("src/qis/tests/ci_", "src/qis/tests/release_"))):
        return "infrastructure"
    if path in {"src/qis/__init__.py", "src/qis/api.py"}:
        return "public-api"
    if path in utilities:
        return "utility"
    if path.startswith(("examples/", "src/qis/examples/", "src/qis/plots/",
                        "src/qis/portfolio/reports/")):
        return "rendering"
    if path.startswith("src/qis/") and path.endswith(".py"):
        if "/tests/" in path:
            return "tests"
        if path.startswith(("src/qis/portfolio/", "src/qis/perfstats/", "src/qis/utils/",
                            "src/qis/models/", "src/qis/regimes/", "src/qis/fx/")):
            return "numerical"
    return "unknown"


def impact(paths, settings):
    """Union the complete diff, including deleted files and both ends of renames."""
    utilities = settings["portable_utilities"]
    if (type(settings["force_full"]) is not bool or not isinstance(utilities, list)
            or not all(re.fullmatch(r"src/qis/utils/\w+\.py", p) for p in utilities)):
        raise ValueError("Invalid impact configuration")
    scope = {category(path, utilities) for path in paths} or {"unknown"}
    broad = settings["force_full"] or bool(scope & {"unknown", "infrastructure"})
    api = any(path.startswith("src/") and path.endswith(".py") and "/tests/" not in path
              and "/run_local/" not in path for path in paths)
    routine = not broad and scope <= {"docs", "utility"}
    return {"scope": sorted(scope), "proposal": "routine" if routine else "full",
            "dependencies": broad, "api": broad or api, "floors": broad}


def checkout(expected):
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not re.fullmatch("[0-9a-f]{40}", expected) or actual != expected:
        raise ValueError("Checkout differs from the requested commit")
    return actual


def event_paths():
    if os.environ["GITHUB_EVENT_NAME"] != "pull_request":
        return []
    return changed_paths(os.environ.get("BASE_SHA", ""))


def preflight_outputs(decision, sha, dependencies, api):
    """Keep every shared checker requirement, even if QIS adds stricter ones."""
    flags = {"dependencies": dependencies, "api": api}
    if any(value not in ("true", "false") for value in flags.values()):
        raise ValueError("Invalid shared preflight outputs")
    outputs = {key: "true" if decision[key] else value for key, value in flags.items()}
    outputs["impact"] = json.dumps([sha, decision, flags], sort_keys=True, separators=(",", ":"))
    return outputs


def preflight():
    env = os.environ
    sha = checkout(env["GITHUB_SHA"])
    config = configuration()
    paths = event_paths()
    decision = impact(paths, config["impact"])
    outputs = preflight_outputs(decision, sha, env["DEPENDENCIES"], env["API"])
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        for key, value in outputs.items():
            print(f"{key}={value}", file=stream)
    selected = list(config["required_jobs"])
    if outputs["dependencies"] == "true":
        selected.append("audit")
    if outputs["api"] == "true":
        selected.append("downstream")
    with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
        print("### QIS change impact\n", file=stream)
        print("Required jobs: " + ", ".join(selected), file=stream)
        print("\nCI includes numerical, data and IO, plots and examples, factsheets, "
              "coverage, wheel build and tests, and stack policy.", file=stream)
        if decision["proposal"] == "routine":
            print("\nObservation only: proposed Linux 3.12 (both shards) and Windows smoke. "
                  "All 15 core jobs remain active.", file=stream)
        if not paths:
            print("\nFull checks: no verifiable PR diff.", file=stream)
        if env["GITHUB_EVENT_NAME"] == "pull_request" and decision["floors"]:
            print("\nAlso required: all five dependency floor shards.", file=stream)
        print("\n<pre>", file=stream)
        # Escape markup, control characters and undecodable bytes. Keep Actions outputs path-free.
        for path in sorted(paths):
            label = category(path, config["impact"]["portable_utilities"])
            print(label, html.escape(json.dumps(path)), file=stream)
        print("</pre>", file=stream)


def validate_required(needs, config, decision, sha):
    """Recompute the plan on a fresh checkout and reject every unjustified skip."""
    required = set(config["required_jobs"])
    optional = {"audit": "dependencies", "downstream": "api"}
    if set(needs) != required | set(optional):
        raise ValueError("Unexpected required workflow inventory")
    outputs = needs["preflight"].get("outputs", {})
    report = json.loads(outputs.get("impact", "null"))
    if (not isinstance(report, list) or len(report) != 3 or not isinstance(report[2], dict)
            or set(report[2]) != {"dependencies", "api"}):
        raise ValueError("Missing or malformed preflight impact")
    flags = report[2]
    if outputs != preflight_outputs(decision, sha, **flags):
        raise ValueError("Preflight impact does not match the checked-out revision")
    if needs["ci"].get("outputs", {}).get("verified_sha") != sha:
        raise ValueError("Unverified CI revision")
    for name, job in needs.items():
        skip = name in optional and outputs[optional[name]] == "false"
        expected = "skipped" if skip else "success"
        if job.get("result") != expected:
            raise ValueError(f"{name} must be {expected}")


def required_gate():
    sha = checkout(os.environ["GITHUB_SHA"])
    config = configuration()
    validate_required(json.loads(os.environ["OSS_NEEDS"]), config,
                      impact(event_paths(), config["impact"]), sha)


def profiles(event, requested, paths):
    """The observation phase never activates a new reduction."""
    if requested not in {"routine", "observe", "full"}:
        raise ValueError("Invalid CI profile")
    settings = configuration()["impact"]
    proposed = impact(paths, settings)["proposal"] if event == "pull_request" else "full"
    # Preserve only the previously tested Stage 1 opt-in for Markdown-only PRs.
    docs = all(category(path, ()) == "docs" for path in paths)
    return proposed, proposed if requested == "routine" and docs else "full"


def matrix(profile):
    """Keep every numerical shard except macOS in a qualified routine run."""
    platforms = [("ubuntu-latest", f"3.{minor}", 2) for minor in range(11, 15)]
    platforms.append(("windows-latest", "3.12", 5))
    if profile != "routine":
        platforms.append(("macos-latest", "3.12", 2))
    return [
        {"os": runner, "python-version": version, "shard": shard, "shards": count}
        for runner, version, count in platforms for shard in range(count)
    ]


def changed_paths(base):
    """List both sides of renames. Unknown history cannot qualify for reduced CI."""
    if not re.fullmatch("[0-9a-f]{40}", base):
        return []
    result = subprocess.run(
        ["git", "diff", "--no-renames", "--no-ext-diff", "--ignore-submodules=none",
         "--name-only", "-z", base, "HEAD", "--"],
        stdout=subprocess.PIPE, check=False,
    )
    if result.returncode or not result.stdout.endswith(b"\0") or b"\0\0" in result.stdout:
        return []
    return [os.fsdecode(path) for path in result.stdout.split(b"\0") if path]


def inventory(core, floors):
    """Expected cells are independent of the workflow's actual job outputs."""
    rendering = [{"suite": suite, "shard": i, "shards": count}
                 for suite, count in (("plots", 1), ("factsheets", 2)) for i in range(count)]
    shipped = [{"suite": "numerical", "shard": i, "shards": 2} for i in range(2)] + rendering
    jobs = {"test": core, "test-extras": [{"shard": i} for i in range(3)],
            "rendering": rendering, "wheel-tests": shipped}
    if floors:
        jobs["lowest-dependencies"] = shipped
    return jobs


def cell_key(cell):
    """Give every matrix cell a unique, portable GitHub output name."""
    if "os" in cell:
        os_name = cell["os"].removesuffix("-latest")
        version = cell["python-version"].replace(".", "")
        return f"{os_name}_{version}_{cell['shard']}_{cell['shards']}"
    if "suite" in cell:
        return f"{cell['suite']}_{cell['shard']}_{cell['shards']}"
    return f"extras_{cell['shard']}"


def receipt():
    """Emit evidence only as the last step of a successful matrix job."""
    sha = checkout(os.environ["TARGET_SHA"])
    cell = json.loads(os.environ["CELL"])
    if cell not in inventory(matrix("full"), True)[os.environ["GITHUB_JOB"]]:
        raise ValueError("Unexpected matrix cell")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print(f"{cell_key(cell)}={sha}", file=stream)


def check_receipts(outputs, cells, sha):
    expected = {cell_key(cell): sha for cell in cells}
    if len(expected) != len(cells) or outputs != expected:
        raise ValueError("Missing, unexpected or stale matrix receipts")


def select():
    env = os.environ
    paths = event_paths()
    event = env["GITHUB_EVENT_NAME"]
    proposed, effective = profiles(event, env["PROFILE"], paths)
    floors = env.get("DEFAULT_FLOORS", "false") == "true"
    if event == "pull_request":
        floors = impact(paths, configuration()["impact"])["floors"] or env["PROFILE"] == "full"
    return proposed, effective, paths, floors


def plan():
    """Describe the selected matrix without writing untrusted file names into Actions outputs."""
    env = os.environ
    actual = checkout(env["TARGET_SHA"])
    proposed, effective, paths, floors = select()
    cells = matrix(effective)
    mode = "live" if env["LIVE"] == "true" else "locked"
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print(f"cells={json.dumps(cells)}", file=stream)
        print(f"sha={actual}", file=stream)
        print(f"floors={str(floors).lower()}", file=stream)
    with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
        print(f"**{env['GITHUB_EVENT_NAME']}** · {actual} · {mode} dependencies", file=stream)
        print(f"\nProposed **{proposed}**, running **{effective}** "
              f"({len(cells)} core jobs, {len(paths)} changed paths inspected).", file=stream)
        for job, selected in inventory(cells, floors).items():
            print(f"\n- {job}: " + ", ".join(cell_key(c) for c in selected), file=stream)


def verify(results, expected, checked_out, floors):
    """Reject incomplete results, unexpected skips and evidence for another revision."""
    if not re.fullmatch("[0-9a-f]{40}", expected) or checked_out != expected:
        raise ValueError("CI evidence is missing or belongs to another commit")
    required = {"plan", "test", "test-extras", "rendering", "coverage", "wheel",
                "wheel-tests", "stack-policy", "lowest-dependencies"}
    if set(results) != required:
        raise ValueError("Incomplete or unexpected CI job inventory")
    for name, job in results.items():
        wanted = "skipped" if name == "lowest-dependencies" and not floors else "success"
        if job.get("result") != wanted:
            raise ValueError(f"{name} must be {wanted}, got {job.get('result')}")
    return checked_out


def record_result():
    """Bind the reusable workflow result to this run's verified revision."""
    env = os.environ
    results = json.loads(env["CI_NEEDS"])
    expected = checkout(env["TARGET_SHA"])
    _, effective, _, floors = select()
    outputs = results["plan"]["outputs"]
    sha = verify(results, expected, outputs["sha"], floors)
    cells = matrix(effective)
    if (json.loads(outputs["cells"]) != cells
            or outputs["floors"] != str(floors).lower()):
        raise ValueError("Matrix does not match the selected plan")
    for name, selected in inventory(cells, floors).items():
        check_receipts(results[name].get("outputs", {}), selected, sha)
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print(f"sha={sha}", file=stream)
