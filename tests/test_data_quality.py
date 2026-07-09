from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finai_agent.config import DEFAULT_SETTINGS
from finai_agent.data_generator import generate_all
from finai_agent.data_quality import run_data_quality_checks


class DataQualityTest(unittest.TestCase):
    def test_data_quality_checks_run(self) -> None:
        settings = replace(DEFAULT_SETTINGS, customers=90, merchants=20, transactions=400, campaigns=140, support_cases=100)
        report = run_data_quality_checks(generate_all(settings))
        self.assertGreater(report["summary"]["checks_run"], 0)
        self.assertEqual(report["summary"]["checks_failed"], 0)
        self.assertTrue(report["summary"]["synthetic_data_only"])


if __name__ == "__main__":
    unittest.main()
