"""Choose the QIS core test matrix and verify its result using only the standard library."""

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


def profiles(event, requested, paths):
    """Return the suggested and effective profiles. Only explicit opt-in can reduce CI."""
    portable = event == "pull_request" and paths and all(
        path in {"AGENTS.md", "README.md", "CHANGELOG.md"}
        or re.fullmatch(r"(?:src/qis/)?docs/(?:[\w.-]+/)*[\w.-]+\.md", path)
        for path in paths
    )
    proposed = "routine" if portable else "full"
    return proposed, proposed if requested == "routine" else "full"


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
        ["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--"],
        stdout=subprocess.PIPE, check=False,
    )
    if result.returncode:
        return []
    return [os.fsdecode(path) for path in result.stdout.split(b"\0") if path]


def plan():
    """Describe the selected matrix without writing untrusted file names into Actions outputs."""
    env = os.environ
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if actual != env["TARGET_SHA"]:
        raise ValueError("Checkout differs from the requested commit")
    event = env["GITHUB_EVENT_NAME"]
    paths = changed_paths(env["BASE_SHA"]) if event == "pull_request" else []
    proposed, effective = profiles(event, env["PROFILE"], paths)
    cells = matrix(effective)
    mode = "live" if env["LIVE"] == "true" else "locked"
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print(f"cells={json.dumps(cells)}", file=stream)
        print(f"sha={actual}", file=stream)
    with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
        print(f"**{event}** · {actual} · {mode} dependencies", file=stream)
        print(f"\nProposed **{proposed}**, running **{effective}** "
              f"({len(cells)} core jobs, {len(paths)} changed paths inspected).", file=stream)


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
    sha = verify(results, env["TARGET_SHA"], results["plan"]["outputs"]["sha"],
                 env["FLOORS"] == "true")
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print(f"sha={sha}", file=stream)
