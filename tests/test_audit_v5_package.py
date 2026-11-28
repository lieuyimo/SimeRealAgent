"""Regression test for the zero-trust v5 Major Revision verification gate."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_v5_package  # noqa: E402


class TestAuditV5Package(unittest.TestCase):
    def test_v5_package_zero_p0_p1(self) -> None:
        report = audit_v5_package.run_audit(REPO_ROOT, strict=True, run_tests=False, render_qa_dir=None)
        self.assertEqual(report["p0_count"], 0, f"Unexpected P0 findings: {report['findings']}")
        self.assertEqual(report["p1_count"], 0, f"Unexpected P1 findings: {report['findings']}")
        self.assertTrue(report["ok"], f"v5 audit gate failed: {report['findings']}")


if __name__ == "__main__":
    unittest.main()
