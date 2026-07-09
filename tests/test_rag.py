from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finai_agent.agent_graph import ask
from finai_agent.config import DEFAULT_SETTINGS, ProjectPaths
from finai_agent.evaluation import evaluate_rag
from finai_agent.modeling import train_all
from finai_agent.pipeline import run_pipeline
from finai_agent.rag_ingestion import build_vector_index
from finai_agent.rag_retrieval import retrieve


class RagTest(unittest.TestCase):
    def test_rag_index_and_agent_answer_with_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ProjectPaths(root=Path(tmp))
            settings = replace(DEFAULT_SETTINGS, customers=120, merchants=25, transactions=700, campaigns=220, support_cases=140)
            run_pipeline(paths, settings)
            train_all(paths)
            index = build_vector_index(paths)
            self.assertGreater(len(index["chunks"]), 0)
            retrieved = retrieve("What policy rules apply to chargeback monitoring?", paths, top_k=3)
            self.assertGreater(len(retrieved), 0)
            response = ask("What policy rules apply to chargeback monitoring?", paths)
            self.assertTrue(response["supporting_evidence"])
            self.assertTrue(response["sources"])

    def test_rag_eval_writes_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ProjectPaths(root=Path(tmp))
            settings = replace(DEFAULT_SETTINGS, customers=90, merchants=20, transactions=400, campaigns=160, support_cases=120)
            run_pipeline(paths, settings)
            train_all(paths)
            result = evaluate_rag(paths)
            self.assertIn("retrieval_hit_rate", result)
            self.assertTrue((paths.reports / "rag_eval_results.json").exists())


if __name__ == "__main__":
    unittest.main()
