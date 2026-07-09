from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finai_agent.config import DEFAULT_SETTINGS
from finai_agent.data_generator import generate_all
from finai_agent.data_quality import REQUIRED_COLUMNS


class DataGeneratorTest(unittest.TestCase):
    def test_synthetic_data_generation_has_required_columns(self) -> None:
        settings = replace(DEFAULT_SETTINGS, customers=80, merchants=15, transactions=300, campaigns=120, support_cases=90)
        datasets = generate_all(settings)
        for name, columns in REQUIRED_COLUMNS.items():
            self.assertIn(name, datasets)
            self.assertTrue(set(columns).issubset(datasets[name].columns))
            self.assertGreater(len(datasets[name]), 0)


if __name__ == "__main__":
    unittest.main()
