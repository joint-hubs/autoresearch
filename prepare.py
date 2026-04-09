"""
Fixed dataset, split, and evaluation utilities for autoresearch experiments on
Statistical Context Engineering (SCE).

Usage:
    uv run prepare.py
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from sce.io import get_dataset_info, load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Dataset campaign configs — one dict per dataset.
# Switch campaigns by changing ACTIVE_CAMPAIGN below.
# ---------------------------------------------------------------------------

CAMPAIGNS: dict[str, dict] = {
    "rental_poland_short": {
        "dataset_name": "rental_poland_short",
        "target_col": "price_PLN_per_night",
        "numeric_feature_cols": [
            "capacity",
            "host_rating",
            "host_review_count",
            "rating_cleanliness",
            "review_count",
        ],
        "categorical_feature_cols": [
            "city", "room_type", "property_type", "is_superhost",
        ],
        "test_size": 0.20,
        "time_budget": 90,
    },
    "melbourne_housing": {
        "dataset_name": "melbourne_housing",
        "target_col": "Price",
        "numeric_feature_cols": [
            "Rooms",
            "Distance",
            "Bedroom2",
            "Bathroom",
            "Car",
            "Landsize",
            "BuildingArea",
            "YearBuilt",
            "Propertycount",
            "month",
            "year",
        ],
        "categorical_feature_cols": [
            "Suburb",
            "Type",
            "Method",
            "Regionname",
            "CouncilArea",
            "Postcode",
        ],
        "test_size": 0.20,
        "time_budget": 120,
    },
}

# ---------------------------------------------------------------------------
# *** ACTIVE CAMPAIGN — change this one line to switch datasets ***
# ---------------------------------------------------------------------------
ACTIVE_CAMPAIGN = "melbourne_housing"

_campaign = CAMPAIGNS[ACTIVE_CAMPAIGN]
DATASET_NAME: str = _campaign["dataset_name"]
TARGET_COL: str = _campaign["target_col"]
NUMERIC_FEATURE_COLS: list[str] = _campaign["numeric_feature_cols"]
CATEGORICAL_FEATURE_COLS: list[str] = _campaign["categorical_feature_cols"]
FEATURE_COLUMNS = NUMERIC_FEATURE_COLS + CATEGORICAL_FEATURE_COLS
TEST_SIZE: float = _campaign["test_size"]
TIME_BUDGET: int = _campaign["time_budget"]
RANDOM_SEED = 42
SAMPLE_ROWS: int | None = None


def get_campaign_config(campaign_name: str | None = None) -> dict:
    resolved_name = campaign_name or ACTIVE_CAMPAIGN
    if resolved_name not in CAMPAIGNS:
        available = ", ".join(sorted(CAMPAIGNS))
        raise ValueError(f"Unknown campaign '{resolved_name}'. Available campaigns: {available}")
    return CAMPAIGNS[resolved_name]


@dataclass(frozen=True)
class DatasetBundle:
    dataset_name: str
    target_col: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame

    @property
    def n_train_rows(self) -> int:
        return len(self.train_df)

    @property
    def n_test_rows(self) -> int:
        return len(self.test_df)

    @property
    def n_rows(self) -> int:
        return self.n_train_rows + self.n_test_rows


def _clean_dataset(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset")

    missing_features = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_features:
        missing = ", ".join(missing_features)
        raise ValueError(f"Dataset is missing required feature columns: {missing}")

    df = df[[target_col, *FEATURE_COLUMNS]].copy()

    cleaned = df.dropna(subset=[target_col]).copy()
    cleaned = cleaned[cleaned[target_col] > 0].copy()
    return cleaned.reset_index(drop=True)


def _sample_dataset(df: pd.DataFrame, sample_rows: int | None) -> pd.DataFrame:
    if sample_rows is None or len(df) <= sample_rows:
        return df
    return df.sample(n=sample_rows, random_state=RANDOM_SEED).reset_index(drop=True)


def infer_categorical_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    feature_frame = df.drop(columns=[target_col], errors="ignore")
    return [
        column
        for column in feature_frame.columns
        if not pd.api.types.is_numeric_dtype(feature_frame[column])
    ]


def infer_numeric_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    feature_frame = df.drop(columns=[target_col], errors="ignore")
    return [
        column
        for column in feature_frame.columns
        if pd.api.types.is_numeric_dtype(feature_frame[column])
    ]


def load_experiment_dataset(sample_rows: int | None = SAMPLE_ROWS) -> DatasetBundle:
    return load_campaign_dataset(ACTIVE_CAMPAIGN, sample_rows=sample_rows)


def load_campaign_dataset(
    campaign_name: str,
    sample_rows: int | None = SAMPLE_ROWS,
) -> DatasetBundle:
    campaign = get_campaign_config(campaign_name)
    dataset_name = campaign["dataset_name"]
    target_col = campaign["target_col"]
    feature_columns = campaign["numeric_feature_cols"] + campaign["categorical_feature_cols"]

    global FEATURE_COLUMNS
    previous_feature_columns = FEATURE_COLUMNS
    FEATURE_COLUMNS = feature_columns

    try:
        df = load_dataset(dataset_name)
        df = _clean_dataset(df, target_col)
    finally:
        FEATURE_COLUMNS = previous_feature_columns

    df = _sample_dataset(df, sample_rows)

    train_df, test_df = train_test_split(
        df,
        test_size=campaign["test_size"],
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    return DatasetBundle(
        dataset_name=dataset_name,
        target_col=target_col,
        train_df=train_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
    )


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


def encode_feature_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One-hot encode raw or enriched frames into aligned numeric matrices."""
    train_features = train_df.drop(columns=[target_col], errors="ignore").copy()
    test_features = test_df.drop(columns=[target_col], errors="ignore").copy()

    for frame in (train_features, test_features):
        non_numeric_cols = frame.select_dtypes(exclude=["number"]).columns
        for column in non_numeric_cols:
            frame[column] = frame[column].astype("string")

    train_encoded = pd.get_dummies(train_features, dummy_na=True, dtype=float)
    test_encoded = pd.get_dummies(test_features, dummy_na=True, dtype=float)
    test_encoded = test_encoded.reindex(columns=train_encoded.columns, fill_value=0.0)
    train_encoded = train_encoded.reindex(columns=train_encoded.columns, fill_value=0.0)

    sanitized_columns = _sanitize_feature_names(train_encoded.columns)
    train_encoded.columns = sanitized_columns
    test_encoded.columns = sanitized_columns

    return train_encoded.astype("float32"), test_encoded.astype("float32")


def evaluate_predictions(y_true: pd.Series, predictions: pd.Series | list[float]) -> dict[str, float]:
    y_true_array = y_true.to_numpy(dtype=float)
    prediction_array = pd.Series(predictions).to_numpy(dtype=float)
    mse = mean_squared_error(y_true_array, prediction_array)
    return {
        "rmse": float(mse**0.5),
        "r2": float(r2_score(y_true_array, prediction_array)),
    }


def _print_setup_summary(bundle: DatasetBundle) -> None:
    dataset_info = get_dataset_info(DATASET_NAME)
    categorical_cols = infer_categorical_columns(bundle.train_df, bundle.target_col)
    numeric_cols = infer_numeric_columns(bundle.train_df, bundle.target_col)

    print(f"Dataset: {bundle.dataset_name}")
    print(f"Target: {bundle.target_col}")
    print(f"Source: {dataset_info.source}")
    print(f"Path: {dataset_info.path}")
    print(f"Rows: {bundle.n_rows} (train={bundle.n_train_rows}, test={bundle.n_test_rows})")
    print(f"Numeric feature columns: {len(numeric_cols)}")
    print(f"Categorical feature columns: {len(categorical_cols)} -> {categorical_cols}")
    print(f"Time budget: {TIME_BUDGET}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the fixed SCE experiment campaign")
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=SAMPLE_ROWS,
        help="Optional deterministic cap for the dataset size",
    )
    args = parser.parse_args()

    bundle = load_experiment_dataset(sample_rows=args.sample_rows)
    _print_setup_summary(bundle)
    print("Done! Ready to run experiments.")


if __name__ == "__main__":
    main()