from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finai_agent.config import DEFAULT_SETTINGS, ProjectPaths
from finai_agent.decision_engine import generate_decision_cards
from finai_agent.executive_summary import generate_executive_summary
from finai_agent.modeling import train_all
from finai_agent.pipeline import run_pipeline


class DecisionEngineTest(unittest.TestCase):
    def test_decision_cards_and_executive_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ProjectPaths(root=Path(tmp))
            settings = replace(DEFAULT_SETTINGS, customers=120, merchants=25, transactions=700, campaigns=220, support_cases=140)
            run_pipeline(paths, settings)
            train_all(paths)
            cards = generate_decision_cards(paths, limit=5)
            self.assertGreater(len(cards), 0)
            for field in ["title", "entity_type", "priority_level", "key_drivers", "recommended_action", "source_references"]:
                self.assertIn(field, cards[0])
            summary = generate_executive_summary(paths)
            self.assertIn("weekly_summary", summary)
            self.assertTrue((paths.reports / "executive_summary.md").exists())


if __name__ == "__main__":
    unittest.main()
