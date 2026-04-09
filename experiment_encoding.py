"""
Feature encoding helpers with traceable metadata for experiment analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import pandas as pd


@dataclass(frozen=True)
class EncodedFeatureMetadata:
    encoded_feature_name: str
    raw_encoded_feature_name: str
    source_column: str
    feature_origin: str
    encoding: str
    category_value: str | None
    train_nonzero_rate: float
    test_nonzero_rate: float
    train_mean: float
    train_std: float
    test_mean: float
    test_std: float


@dataclass(frozen=True)
class EncodedFrames:
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame
    feature_metadata: tuple[EncodedFeatureMetadata, ...]


def _sanitize_feature_names(columns: pd.Index) -> list[str]:
    sanitized_columns: list[str] = []
    seen_counts: dict[str, int] = {}

    for column in columns:
        base_name = re.sub(r"[^0-9A-Za-z_]+", "_", str(column)).strip("_")
        if not base_name:
            base_name = "feature"

        suffix = seen_counts.get(base_name, 0)
        seen_counts[base_name] = suffix + 1
        sanitized_columns.append(base_name if suffix == 0 else f"{base_name}_{suffix}")

    return sanitized_columns


def _resolve_source_column(
    raw_feature_name: str,
    source_columns: Sequence[str],
    categorical_source_columns: Sequence[str],
) -> tuple[str, str | None, str]:
    if raw_feature_name in source_columns:
        return raw_feature_name, None, "numeric"

    candidates = [
        column for column in categorical_source_columns if raw_feature_name.startswith(f"{column}_")
    ]
    if not candidates:
        candidates = [column for column in source_columns if raw_feature_name.startswith(f"{column}_")]

    if candidates:
        source_column = max(candidates, key=len)
        category_value = raw_feature_name[len(source_column) + 1 :] or None
        return source_column, category_value, "one_hot"

    return raw_feature_name, None, "numeric"


def encode_feature_frames_with_metadata(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    context_source_columns: set[str] | None = None,
) -> EncodedFrames:
    """One-hot encode raw or enriched frames and keep feature lineage metadata."""
    context_source_columns = set(context_source_columns or set())

    train_features = train_df.drop(columns=[target_col], errors="ignore").copy()
    test_features = test_df.drop(columns=[target_col], errors="ignore").copy()

    source_columns = list(train_features.columns)

    for frame in (train_features, test_features):
        non_numeric_cols = frame.select_dtypes(exclude=["number"]).columns
        for column in non_numeric_cols:
            frame[column] = frame[column].astype("string")

    categorical_source_columns = list(train_features.select_dtypes(exclude=["number"]).columns)
    train_encoded = pd.get_dummies(train_features, dummy_na=True, dtype=float)
    test_encoded = pd.get_dummies(test_features, dummy_na=True, dtype=float)
    test_encoded = test_encoded.reindex(columns=train_encoded.columns, fill_value=0.0)

    sanitized_columns = _sanitize_feature_names(train_encoded.columns)
    feature_metadata: list[EncodedFeatureMetadata] = []

    for raw_feature_name, encoded_feature_name in zip(train_encoded.columns, sanitized_columns):
        source_column, category_value, encoding = _resolve_source_column(
            str(raw_feature_name),
            source_columns,
            categorical_source_columns,
        )
        feature_origin = "context" if source_column in context_source_columns else "base"

        train_series = train_encoded[raw_feature_name].astype("float32")
        test_series = test_encoded[raw_feature_name].astype("float32")

        feature_metadata.append(
            EncodedFeatureMetadata(
                encoded_feature_name=encoded_feature_name,
                raw_encoded_feature_name=str(raw_feature_name),
                source_column=source_column,
                feature_origin=feature_origin,
                encoding=encoding,
                category_value=category_value,
                train_nonzero_rate=float((train_series != 0).mean()),
                test_nonzero_rate=float((test_series != 0).mean()),
                train_mean=float(train_series.mean()),
                train_std=float(train_series.std(ddof=0)),
                test_mean=float(test_series.mean()),
                test_std=float(test_series.std(ddof=0)),
            )
        )

    train_encoded.columns = sanitized_columns
    test_encoded.columns = sanitized_columns

    return EncodedFrames(
        train_frame=train_encoded.astype("float32"),
        test_frame=test_encoded.astype("float32"),
        feature_metadata=tuple(feature_metadata),
    )