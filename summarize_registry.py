"""
Generate comparison-friendly CSV and Markdown summaries from the experiment registry.

Usage:
    uv run summarize_registry.py
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "results" / "experiment_registry.sqlite"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis"


def _load_table(db_path: Path, query: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as connection:
        return pd.read_sql_query(query, connection)


def summarize_registry(db_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = _load_table(db_path, "SELECT * FROM experiment_runs")
    candidates = _load_table(db_path, "SELECT * FROM candidate_results")
    features = _load_table(db_path, "SELECT * FROM feature_impacts")

    if runs.empty:
        raise RuntimeError("The registry is empty. Run train.py or run_matrix.py first.")

    run_leaderboard = runs.sort_values(["test_rmse", "rmse_delta_pct"], ascending=[True, False])
    run_leaderboard.to_csv(output_dir / "run_leaderboard.csv", index=False)

    best_by_dataset = (
        run_leaderboard.groupby("dataset_name", as_index=False)
        .first()
        .sort_values("dataset_name")
    )
    best_by_dataset.to_csv(output_dir / "best_runs_by_dataset.csv", index=False)

    comparison_summary = (
        runs.groupby(["comparison_family", "comparison_label", "dataset_name"], dropna=False, as_index=False)
        .agg(
            run_count=("run_id", "count"),
            mean_rmse_delta_pct=("rmse_delta_pct", "mean"),
            best_test_rmse=("test_rmse", "min"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
        )
        .sort_values(["dataset_name", "comparison_family", "mean_rmse_delta_pct"], ascending=[True, True, False])
    )
    comparison_summary.to_csv(output_dir / "comparison_summary.csv", index=False)

    candidate_leaderboard = candidates.sort_values(
        ["test_rmse", "rmse_delta_pct"],
        ascending=[True, False],
    )
    candidate_leaderboard.to_csv(output_dir / "candidate_leaderboard.csv", index=False)

    selected_candidates = runs[["run_id", "selected_candidate_id"]]
    selected_features = features.merge(selected_candidates, on="run_id", how="inner")
    selected_features = selected_features[
        selected_features["candidate_id"] == selected_features["selected_candidate_id"]
    ]

    selected_context_features = selected_features[
        (selected_features["feature_space"] == "sce")
        & (selected_features["feature_origin"] == "context")
    ]
    top_context_features = (
        selected_context_features.groupby(
            ["source_column", "context_statistic"],
            dropna=False,
            as_index=False,
        )
        .agg(
            appearances=("source_column", "count"),
            mean_importance=("importance", "mean"),
            mean_rank=("importance_rank", "mean"),
        )
        .sort_values(["appearances", "mean_importance"], ascending=[False, False])
    )
    top_context_features.to_csv(output_dir / "top_context_features.csv", index=False)

    lines = [
        "# Experiment Registry Summary",
        "",
        f"Runs in registry: {len(runs)}",
        f"Candidate rows: {len(candidates)}",
        f"Feature impact rows: {len(features)}",
        "",
        "## Best Run Per Dataset",
        "",
        "| Dataset | Comparison | Best Model | Test RMSE | RMSE Delta % | Runtime (s) |",
        "|---|---|---|---:|---:|---:|",
    ]

    for _, row in best_by_dataset.iterrows():
        lines.append(
            f"| {row['dataset_name']} | {row['comparison_family'] or 'single_run'}:{row['comparison_label'] or 'default'} | "
            f"{row['selected_model_type']}/{row['selected_model_preset']} | {row['test_rmse']:.6f} | "
            f"{row['rmse_delta_pct']:+.2f} | {row['runtime_seconds']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Most Recurrent Context Features In Winning Runs",
            "",
            "| Source Column | Statistic | Appearances | Mean Importance | Mean Rank |",
            "|---|---|---:|---:|---:|",
        ]
    )

    for _, row in top_context_features.head(25).iterrows():
        statistic = row["context_statistic"] if pd.notna(row["context_statistic"]) else "n/a"
        lines.append(
            f"| {row['source_column']} | {statistic} | {int(row['appearances'])} | {row['mean_importance']:.6f} | {row['mean_rank']:.2f} |"
        )

    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize the autoresearch SQLite registry")
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="SQLite registry path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated CSV and Markdown summaries",
    )
    args = parser.parse_args()

    generated_dir = summarize_registry(args.database, args.output_dir)
    print(f"Summary written to: {generated_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())