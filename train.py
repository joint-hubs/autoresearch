"""
Single-run entry point for the autoresearch experiment harness.

Usage:
    uv run train.py
    uv run train.py --skip-database
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sce import AggregationMethod

from experiment_registry import ResultRegistry
from experiment_runner import ExperimentArtifacts, ExperimentConfig, run_experiment
from prepare import ACTIVE_CAMPAIGN, get_campaign_config


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "results" / "experiment_registry.sqlite"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "results" / "runs"

_ACTIVE_CAMPAIGN_CONFIG = get_campaign_config(ACTIVE_CAMPAIGN)

EXPERIMENT = ExperimentConfig(
    description="baseline default SCE all models all presets",
    experiment_name="single_run",
    campaign_name=ACTIVE_CAMPAIGN,
    tags=("single-run", ACTIVE_CAMPAIGN),
    model_types=("xgboost", "lightgbm", "catboost"),
    model_presets=("all",),
    categorical_cols=list(_ACTIVE_CAMPAIGN_CONFIG["categorical_feature_cols"]),
    aggregations=(
        AggregationMethod.MEAN,
        AggregationMethod.MEDIAN,
        AggregationMethod.STD,
        AggregationMethod.COUNT,
        AggregationMethod.Q05,
        AggregationMethod.Q20,
        AggregationMethod.Q80,
        AggregationMethod.Q95,
    ),
)


def _print_summary(artifacts: ExperimentArtifacts) -> None:
    result = artifacts.result
    top_context_features = artifacts.run_metadata["selected_feature_snapshot"][
        "sce_context_top_features"
    ]

    print("---")
    print(f"run_id:            {result.run_id}")
    print(f"campaign_name:     {result.campaign_name}")
    print(f"dataset:           {result.dataset}")
    print(f"target_col:        {result.target_col}")
    print(f"searched_model_types: {','.join(result.searched_model_types)}")
    print(f"requested_model_presets: {','.join(result.requested_model_presets)}")
    print(f"selected_model_type: {result.selected_model_type}")
    print(f"selected_model_preset: {result.selected_model_preset}")
    print(f"categorical_mode:  {result.categorical_mode}")
    print(f"context_variant:   {result.context_variant}")
    print(f"test_rmse:         {result.test_rmse:.6f}")
    print(f"test_r2:           {result.test_r2:.6f}")
    print(f"baseline_rmse:     {result.baseline_rmse:.6f}")
    print(f"baseline_r2:       {result.baseline_r2:.6f}")
    print(f"rmse_delta_pct:    {result.rmse_delta_pct:.2f}")
    print(f"runtime_seconds:   {result.runtime_seconds:.1f}")
    print(f"peak_ram_mb:       {result.peak_ram_mb:.1f}")
    print(f"n_train_rows:      {result.n_train_rows}")
    print(f"n_test_rows:       {result.n_test_rows}")
    print(f"n_raw_features:    {result.n_raw_features}")
    print(f"n_sce_features:    {result.n_sce_features}")
    print(f"n_context_features:{result.n_context_features}")
    print(f"aggregations:      {','.join(result.aggregation_names)}")
    print(f"categorical_cols:  {', '.join(result.categorical_cols) if result.categorical_cols else 'none'}")
    print(f"config_hash:       {result.config_hash}")
    print(f"git_sha:           {result.git_sha}")

    for candidate in artifacts.candidate_results:
        print(
            "candidate_result:  "
            f"{candidate.model_type}/{candidate.model_preset} | "
            f"test_rmse={candidate.test_rmse:.6f} | "
            f"baseline_rmse={candidate.baseline_rmse:.6f} | "
            f"test_r2={candidate.test_r2:.6f} | "
            f"rmse_delta_pct={candidate.rmse_delta_pct:.2f}"
        )

    for feature in top_context_features[:5]:
        print(
            "top_context_feature: "
            f"{feature['source_column']} | importance={feature['importance']:.6f} | "
            f"statistic={feature['context_statistic']}"
        )

    print(f"description:       {result.description}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a single SCE autoresearch experiment")
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="SQLite registry path for persisting results",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Directory for per-run JSON artifacts",
    )
    parser.add_argument(
        "--skip-database",
        action="store_true",
        help="Run the experiment without writing to the SQLite registry",
    )
    args = parser.parse_args()

    artifacts = run_experiment(EXPERIMENT)
    _print_summary(artifacts)

    if not args.skip_database:
        registry = ResultRegistry(args.database)
        artifact_path = registry.write_summary_artifact(artifacts, args.artifact_dir)
        registry.record(artifacts, artifact_path)
        print(f"database_path:     {args.database}")
        print(f"artifact_path:     {artifact_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())