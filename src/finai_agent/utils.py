"""Shared file, metric, and dataframe utilities."""

from __future__ import annotations

import json
import math
import pickle
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DATASETS = [
    "customers",
    "accounts",
    "merchants",
    "transactions",
    "campaigns",
    "support_cases",
]


def ensure_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=str)


def read_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_pickle(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(payload, file)


def read_pickle(path: Path) -> Any:
    with path.open("rb") as file:
        return pickle.load(file)


def write_table(df: pd.DataFrame, path: Path, write_csv_copy: bool = True) -> None:
    """Write a dataframe to CSV or Parquet with a CSV fallback when PyArrow is absent."""

    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
        return
    if suffix == ".parquet":
        try:
            df.to_parquet(path, index=False)
        except Exception as exc:
            fallback = path.with_suffix(".csv")
            df.to_csv(fallback, index=False)
            write_text(
                path.with_suffix(".parquet.unavailable.txt"),
                f"Parquet write skipped because a parquet engine is unavailable: {exc}\n"
                f"Install pyarrow or fastparquet, then rerun the pipeline. CSV fallback: {fallback.name}\n",
            )
        if write_csv_copy:
            df.to_csv(path.with_suffix(".csv"), index=False)
        return
    raise ValueError(f"Unsupported table suffix: {path}")


def read_table(path: Path) -> pd.DataFrame:
    """Read CSV or Parquet, falling back to a same-stem CSV when needed."""

    if path.exists() and path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.exists() and path.suffix.lower() == ".parquet":
        try:
            return pd.read_parquet(path)
        except Exception:
            csv_fallback = path.with_suffix(".csv")
            if csv_fallback.exists():
                return pd.read_csv(csv_fallback)
            raise
    csv_path = path.with_suffix(".csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    parquet_path = path.with_suffix(".parquet")
    if parquet_path.exists():
        return read_table(parquet_path)
    raise FileNotFoundError(path)


def normalize_series(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    min_value = float(values.min())
    max_value = float(values.max())
    if math.isclose(max_value, min_value):
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - min_value) / (max_value - min_value)


def safe_divide(numerator: Any, denominator: Any) -> Any:
    numerator_array = np.asarray(numerator, dtype=float)
    denominator_array = np.asarray(denominator, dtype=float)
    output = np.zeros_like(numerator_array, dtype=float)
    return np.divide(numerator_array, denominator_array, out=output, where=denominator_array != 0)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def cosine_similarity(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.array([])
    matrix_norm = np.linalg.norm(matrix, axis=1)
    vector_norm = np.linalg.norm(vector)
    denom = np.maximum(matrix_norm * vector_norm, 1e-12)
    return matrix.dot(vector) / denom


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    y_pred = (scores >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "threshold": threshold,
    }


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Small dependency-free ROC-AUC implementation using rank statistics."""

    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos_rank_sum = ranks[pos].sum()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def deterministic_train_test_mask(n: int, seed: int, train_fraction: float = 0.8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(n) < train_fraction
