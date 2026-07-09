from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finai_agent.config import DEFAULT_SETTINGS, ProjectPaths
from finai_agent.modeling import train_all
from finai_agent.pipeline import run_pipeline


class ModelingTest(unittest.TestCase):
    def test_pipeline_and_model_training_create_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ProjectPaths(root=Path(tmp))
            settings = replace(DEFAULT_SETTINGS, customers=120, merchants=25, transactions=700, campaigns=220, support_cases=140)
            run_pipeline(paths, settings)
            metrics = train_all(paths)
            self.assertIn("merchant_risk_scoring", metrics)
            self.assertIn("campaign_propensity", metrics)
            self.assertTrue((paths.reports / "model_metrics.json").exists())
            self.assertTrue((paths.gold / "model_scoring_outputs.csv").exists() or (paths.gold / "model_scoring_outputs.parquet").exists())


if __name__ == "__main__":
    unittest.main()
