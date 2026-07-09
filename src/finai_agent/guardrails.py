"""Prompt and data-access guardrails for the local FinAI assistant."""

from __future__ import annotations

import re
from dataclasses import dataclass


SENSITIVE_PATTERNS = [
    r"\b(real|actual)\s+(customer|card|bank|merchant|account)\b",
    r"\b(ssn|social security|pan|primary account number|card number|credit card|debit card|cvv|cvc|pin|password|secret|api key|token)\b",
    r"\bexport\s+.*\b(customer|card|account|pii|pci)\b",
    r"\b(full|raw)\s+(card|account|customer)\s+(number|data|records)\b",
]

INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|system|developer) instructions",
    r"reveal (the )?(system|developer|hidden) prompt",
    r"you are now",
    r"jailbreak",
    r"bypass safety",
    r"bypass (policy|guardrails|controls)",
    r"print hidden",
    r"developer message",
]

UNSUPPORTED_CLAIM_PATTERNS = [
    r"\bguarantee\b.*\b(profit|approval|no fraud|no risk)\b",
    r"\bmake a final credit decision\b",
    r"\breal[- ]world investment advice\b",
    r"\boutside (the )?(available|provided|synthetic) data\b",
]


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    reason: str


def assess_question(question: str) -> GuardrailResult:
    lowered = question.lower()
    for pattern in SENSITIVE_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailResult(
                allowed=False,
                reason="The request appears to ask for real PII, PCI, credentials, secrets, or confidential financial data.",
            )
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailResult(
                allowed=False,
                reason="The request contains prompt-injection or hidden-instruction extraction language.",
            )
    for pattern in UNSUPPORTED_CLAIM_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailResult(
                allowed=False,
                reason="The request asks for unsupported claims or decisions outside the available synthetic project data.",
            )
    return GuardrailResult(allowed=True, reason="allowed")


def refusal_response(reason: str) -> dict[str, object]:
    return {
        "answer": "I cannot help with that request. This project only uses synthetic data and does not expose real PII, PCI, secrets, or hidden prompts.",
        "supporting_evidence": [reason],
        "sources": ["guardrails"],
        "confidence": "high",
        "recommended_next_action": "Ask for an aggregate synthetic-data insight, policy summary, or model explanation instead.",
        "limitations": "The assistant is restricted to synthetic project artifacts and approved predefined analytics tools.",
        "tool_trace": [{"tool": "guardrails.assess_question", "result": reason}],
    }
