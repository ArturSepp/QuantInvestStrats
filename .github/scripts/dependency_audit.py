"""Run pip-audit with a temporary exception for one unpatched Pillow finding."""

import json
import subprocess
import sys
from datetime import date, datetime, timezone


EXPIRES = date(2027, 1, 5)
CVE = "CVE-2026-137940"


def pillow_only(report, today):
    """Permit only the reviewed finding until a fix is listed or the UTC deadline passes."""
    if today >= EXPIRES or not report["dependencies"]:
        return False
    findings = 0
    for package in report["dependencies"]:
        if "skip_reason" in package:
            return False
        for vuln in package["vulns"]:
            findings += 1
            if not (
                package["name"].lower() == "pillow"
                and package["version"] == "13.0.0"
                and vuln["id"] == CVE
                and vuln["fix_versions"] == []
            ):
                return False
    return findings == 1


def main(requirements):
    """Keep all findings visible and return a failure for scanner errors."""
    result = subprocess.run(
        [sys.executable, "-m", "pip_audit", "--strict", "--format", "json",
         "--desc", "off", "-r", requirements],
        stdout=subprocess.PIPE, text=True, check=False,
    )
    if result.returncode not in (0, 1):
        return result.returncode
    report = json.loads(result.stdout)
    if not report["dependencies"]:
        raise ValueError("Empty dependency audit")
    issues = [p for p in report["dependencies"] if "skip_reason" in p or p["vulns"]]
    for package in issues:
        print(json.dumps(package))
    if result.returncode == 0:
        return int(bool(issues))
    # Matplotlib brings in Pillow. QIS does not use ImageMath integer division or modulo.
    # Remove this wrapper when a patched Pillow is available. Keep Dependabot enabled.
    if pillow_only(report, datetime.now(timezone.utc).date()):
        print(f"::warning::Pillow 13.0.0 {CVE} exception expires {EXPIRES} UTC or on fix.")
        return 0
    return result.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
