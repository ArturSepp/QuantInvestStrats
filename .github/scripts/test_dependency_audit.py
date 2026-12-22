"""Boundary checks for the temporary ImageMath audit exception."""

import unittest
from datetime import date

from dependency_audit import pillow_only


class PillowExceptionTest(unittest.TestCase):
    """Ensure other advisories and incomplete scans remain blocking."""

    def setUp(self):
        self.today = date(2026, 12, 22)
        self.finding = {"id": "CVE-2026-137940", "fix_versions": []}
        self.package = {"name": "pillow", "version": "13.0.0", "vulns": [self.finding]}
        self.report = {"dependencies": [self.package]}

    def test_expires(self):
        self.assertTrue(pillow_only(self.report, self.today))
        self.assertFalse(pillow_only(self.report, date(2027, 1, 5)))

    def test_fix_available(self):
        self.finding["fix_versions"] = ["13.0.1"]
        self.assertFalse(pillow_only(self.report, self.today))

    def test_wrong_package_or_version(self):
        for change in ({"name": "another"}, {"version": "12.0.0"}):
            self.assertFalse(pillow_only({"dependencies": [self.package | change]}, self.today))

    def test_other_findings(self):
        self.package["vulns"].append({"id": "another", "fix_versions": []})
        self.assertFalse(pillow_only(self.report, self.today))

    def test_failed_or_incomplete_audit(self):
        self.assertFalse(pillow_only({"dependencies": []}, self.today))
        self.report["dependencies"].append({"name": "another", "skip_reason": "missing"})
        self.assertFalse(pillow_only(self.report, self.today))


if __name__ == "__main__":
    unittest.main()
