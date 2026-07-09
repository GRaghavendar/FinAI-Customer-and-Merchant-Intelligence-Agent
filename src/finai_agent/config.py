"""Configuration objects and project paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def default_project_root() -> Path:
    return Path(os.getenv("FINAI_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical paths used across the local portfolio project."""

    root: Path = default_project_root()

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def bronze(self) -> Path:
        return self.data / "bronze"

    @property
    def silver(self) -> Path:
        return self.data / "silver"

    @property
    def gold(self) -> Path:
        return self.data / "gold"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def docs(self) -> Path:
        return self.root / "docs"

    @property
    def knowledge_base(self) -> Path:
        return self.root / "knowledge_base"

    @property
    def vector_store(self) -> Path:
        return self.root / "vector_store"

    @property
    def models(self) -> Path:
        return self.root / "models"


@dataclass(frozen=True)
class Settings:
    """Runtime settings for deterministic local execution."""

    seed: int = int(os.getenv("FINAI_RANDOM_SEED", "42"))
    customers: int = int(os.getenv("FINAI_CUSTOMERS", "10000"))
    merchants: int = int(os.getenv("FINAI_MERCHANTS", "1000"))
    transactions: int = int(os.getenv("FINAI_TRANSACTIONS", "150000"))
    campaigns: int = int(os.getenv("FINAI_CAMPAIGNS", "25000"))
    support_cases: int = int(os.getenv("FINAI_SUPPORT_CASES", "15000"))
    start_date: str = os.getenv("FINAI_START_DATE", "2025-01-01")
    end_date: str = os.getenv("FINAI_END_DATE", "2025-12-31")
    use_ollama: bool = os.getenv("USE_OLLAMA", "false").lower() in {"1", "true", "yes"}
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")
    synthetic_data_note: str = "Synthetic data only; no real customer, bank, card, PCI, or PII data."


DEFAULT_PATHS = ProjectPaths()
DEFAULT_SETTINGS = Settings()
