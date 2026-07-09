from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from api import health, model_metrics


class ApiTest(unittest.TestCase):
    def test_fastapi_health_function(self) -> None:
        response = health()
        self.assertEqual(response["status"], "ok")
        self.assertTrue(response["synthetic_data_only"])

    def test_model_metrics_function_returns_mapping(self) -> None:
        response = model_metrics()
        self.assertIsInstance(response, dict)


if __name__ == "__main__":
    unittest.main()
