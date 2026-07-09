"""Evaluation harnesses for ML and RAG quality."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from finai_agent.agent_graph import ask
from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.rag_ingestion import build_vector_index
from finai_agent.rag_retrieval import retrieve
from finai_agent.utils import tokenize, write_json, write_text


EVAL_QUESTIONS = [
    {
        "question": "What policy rules apply to chargeback monitoring?",
        "expected_source": "chargeback_monitoring_policy.md",
        "expected_keywords": ["chargeback", "monitoring", "evidence"],
    },
    {
        "question": "What governance artifacts are required for model review?",
        "expected_source": "model_governance_policy.md",
        "expected_keywords": ["model", "metrics", "monitoring"],
    },
    {
        "question": "How should merchant risk reviews be prioritized?",
        "expected_source": "merchant_risk_review_policy.md",
        "expected_keywords": ["risk", "review", "chargeback"],
    },
    {
        "question": "What synthetic data restrictions apply to the assistant?",
        "expected_source": "compliance_review_sop.md",
        "expected_keywords": ["synthetic", "PII", "PCI"],
    },
    {
        "question": "How should campaign targeting be evaluated?",
        "expected_source": "customer_marketing_policy.md",
        "expected_keywords": ["campaign", "conversion", "channel"],
    },
    {
        "question": "What are the limitations of the merchant risk model?",
        "expected_source": "model_card.md",
        "expected_keywords": ["limitations", "synthetic", "risk"],
    },
    {
        "question": "Give a leadership-ready summary of risk trends.",
        "expected_source": "business_summary.md",
        "expected_keywords": ["Portfolio", "merchant", "risk"],
    },
    {
        "question": "Which evidence is needed for a chargeback escalation?",
        "expected_source": "chargeback_monitoring_policy.md",
        "expected_keywords": ["evidence", "chargeback", "rate"],
    },
    {
        "question": "Which model metrics are available?",
        "expected_source": "model_metrics_snapshot.json",
        "expected_keywords": ["roc_auc", "f1", "model"],
    },
    {
        "question": "How does compliance review handle prompt injection?",
        "expected_source": "compliance_review_sop.md",
        "expected_keywords": ["hidden", "prompt", "secrets"],
    },
]


def write_eval_questions(paths: ProjectPaths = DEFAULT_PATHS) -> Path:
    output = paths.reports / "rag_eval_questions.jsonl"
    text = "\n".join(json.dumps(item) for item in EVAL_QUESTIONS) + "\n"
    write_text(output, text)
    return output


def evaluate_rag(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    build_vector_index(paths)
    write_eval_questions(paths)
    rows = []
    start_suite = time.perf_counter()
    for item in EVAL_QUESTIONS:
        start = time.perf_counter()
        retrieved = retrieve(item["question"], paths, top_k=5)
        response = ask(item["question"], paths)
        latency_ms = (time.perf_counter() - start) * 1000
        source_hit = any(item["expected_source"] in result["source"] for result in retrieved)
        retrieved_text = " ".join(result["snippet"] for result in retrieved)
        answer_text = response.get("answer", "")
        expected_keywords = [keyword.lower() for keyword in item["expected_keywords"]]
        keyword_hits = sum(keyword in (retrieved_text + " " + answer_text).lower() for keyword in expected_keywords)
        groundedness = len(response.get("sources", [])) > 0 and len(response.get("supporting_evidence", [])) > 0
        rows.append(
            {
                "question": item["question"],
                "expected_source": item["expected_source"],
                "source_hit": source_hit,
                "keyword_match_rate": keyword_hits / max(len(expected_keywords), 1),
                "groundedness_pass": groundedness,
                "latency_ms": round(latency_ms, 2),
                "retrieved_sources": [result["source"] for result in retrieved],
            }
        )
    result = {
        "retrieval_hit_rate": sum(row["source_hit"] for row in rows) / len(rows),
        "source_coverage": len({source for row in rows for source in row["retrieved_sources"]}) / max(len(EVAL_QUESTIONS), 1),
        "keyword_match": sum(row["keyword_match_rate"] for row in rows) / len(rows),
        "answer_groundedness_heuristic": sum(row["groundedness_pass"] for row in rows) / len(rows),
        "average_latency_ms": sum(row["latency_ms"] for row in rows) / len(rows),
        "total_suite_latency_ms": round((time.perf_counter() - start_suite) * 1000, 2),
        "synthetic_data_only": True,
        "items": rows,
    }
    write_json(paths.reports / "rag_eval_results.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate local FinAI RAG quality.")
    parser.add_argument("--root", type=Path, default=DEFAULT_PATHS.root)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_rag(ProjectPaths(root=args.root.resolve()))
    print(f"RAG evaluation hit rate: {result['retrieval_hit_rate']:.2%}")


if __name__ == "__main__":
    main()
