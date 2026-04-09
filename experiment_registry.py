"""
SQLite-backed registry for experiment runs, candidates, and feature impacts.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from experiment_runner import ExperimentArtifacts, FeatureImpactRecord


class ResultRegistry:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def _initialize_schema(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    run_id TEXT PRIMARY KEY,
                    experiment_name TEXT NOT NULL,
                    comparison_family TEXT,
                    comparison_label TEXT,
                    description TEXT NOT NULL,
                    campaign_name TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    target_col TEXT NOT NULL,
                    searched_model_types_json TEXT NOT NULL,
                    requested_model_presets_json TEXT NOT NULL,
                    selected_candidate_id TEXT NOT NULL,
                    selected_model_type TEXT NOT NULL,
                    selected_model_preset TEXT NOT NULL,
                    categorical_mode TEXT NOT NULL,
                    context_variant TEXT NOT NULL,
                    test_rmse REAL NOT NULL,
                    test_r2 REAL NOT NULL,
                    baseline_rmse REAL NOT NULL,
                    baseline_r2 REAL NOT NULL,
                    rmse_delta_pct REAL NOT NULL,
                    runtime_seconds REAL NOT NULL,
                    peak_ram_mb REAL NOT NULL,
                    n_train_rows INTEGER NOT NULL,
                    n_test_rows INTEGER NOT NULL,
                    n_raw_features INTEGER NOT NULL,
                    n_sce_features INTEGER NOT NULL,
                    n_context_features INTEGER NOT NULL,
                    aggregation_names_json TEXT NOT NULL,
                    categorical_cols_json TEXT NOT NULL,
                    candidate_count INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    git_sha TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    run_metadata_json TEXT NOT NULL,
                    artifact_path TEXT
                );

                CREATE TABLE IF NOT EXISTS candidate_results (
                    candidate_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
                    model_type TEXT NOT NULL,
                    model_preset TEXT NOT NULL,
                    baseline_rmse REAL NOT NULL,
                    baseline_r2 REAL NOT NULL,
                    test_rmse REAL NOT NULL,
                    test_r2 REAL NOT NULL,
                    rmse_delta_pct REAL NOT NULL,
                    baseline_runtime_seconds REAL NOT NULL,
                    enriched_runtime_seconds REAL NOT NULL,
                    is_selected INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feature_impacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
                    candidate_id TEXT NOT NULL REFERENCES candidate_results(candidate_id) ON DELETE CASCADE,
                    feature_space TEXT NOT NULL,
                    encoded_feature_name TEXT NOT NULL,
                    raw_encoded_feature_name TEXT NOT NULL,
                    source_column TEXT NOT NULL,
                    feature_origin TEXT NOT NULL,
                    encoding TEXT NOT NULL,
                    category_value TEXT,
                    importance REAL NOT NULL,
                    importance_rank INTEGER NOT NULL,
                    train_nonzero_rate REAL NOT NULL,
                    test_nonzero_rate REAL NOT NULL,
                    train_mean REAL NOT NULL,
                    train_std REAL NOT NULL,
                    test_mean REAL NOT NULL,
                    test_std REAL NOT NULL,
                    context_group_json TEXT NOT NULL,
                    context_group_depth INTEGER NOT NULL,
                    context_statistic TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_runs_dataset ON experiment_runs(dataset_name);
                CREATE INDEX IF NOT EXISTS idx_runs_comparison ON experiment_runs(comparison_family, comparison_label);
                CREATE INDEX IF NOT EXISTS idx_candidates_run ON candidate_results(run_id);
                CREATE INDEX IF NOT EXISTS idx_features_run ON feature_impacts(run_id);
                CREATE INDEX IF NOT EXISTS idx_features_source ON feature_impacts(source_column, feature_origin);
                """
            )

    def write_summary_artifact(self, artifacts: "ExperimentArtifacts", artifact_dir: Path) -> Path:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = artifact_dir / f"{artifacts.result.run_id}.json"
        artifact_path.write_text(
            json.dumps(artifacts.to_summary_dict(), indent=2, default=str),
            encoding="utf-8",
        )
        return artifact_path

    def _feature_row(self, run_id: str, feature: "FeatureImpactRecord") -> tuple:
        return (
            run_id,
            feature.candidate_id,
            feature.feature_space,
            feature.encoded_feature_name,
            feature.raw_encoded_feature_name,
            feature.source_column,
            feature.feature_origin,
            feature.encoding,
            feature.category_value,
            feature.importance,
            feature.importance_rank,
            feature.train_nonzero_rate,
            feature.test_nonzero_rate,
            feature.train_mean,
            feature.train_std,
            feature.test_mean,
            feature.test_std,
            json.dumps(list(feature.context_group)),
            feature.context_group_depth,
            feature.context_statistic,
        )

    def record(self, artifacts: "ExperimentArtifacts", artifact_path: Path | None = None) -> None:
        result = artifacts.result

        with self._connect() as connection:
            connection.execute("DELETE FROM experiment_runs WHERE run_id = ?", (result.run_id,))
            connection.execute(
                """
                INSERT INTO experiment_runs (
                    run_id, experiment_name, comparison_family, comparison_label, description,
                    campaign_name, dataset_name, target_col, searched_model_types_json,
                    requested_model_presets_json, selected_candidate_id, selected_model_type,
                    selected_model_preset, categorical_mode, context_variant, test_rmse,
                    test_r2, baseline_rmse, baseline_r2, rmse_delta_pct, runtime_seconds,
                    peak_ram_mb, n_train_rows, n_test_rows, n_raw_features, n_sce_features,
                    n_context_features, aggregation_names_json, categorical_cols_json,
                    candidate_count, config_hash, git_sha, created_at, tags_json,
                    config_json, run_metadata_json, artifact_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.experiment_name,
                    result.comparison_family,
                    result.comparison_label,
                    result.description,
                    result.campaign_name,
                    result.dataset,
                    result.target_col,
                    json.dumps(list(result.searched_model_types)),
                    json.dumps(list(result.requested_model_presets)),
                    result.selected_candidate_id,
                    result.selected_model_type,
                    result.selected_model_preset,
                    result.categorical_mode,
                    result.context_variant,
                    result.test_rmse,
                    result.test_r2,
                    result.baseline_rmse,
                    result.baseline_r2,
                    result.rmse_delta_pct,
                    result.runtime_seconds,
                    result.peak_ram_mb,
                    result.n_train_rows,
                    result.n_test_rows,
                    result.n_raw_features,
                    result.n_sce_features,
                    result.n_context_features,
                    json.dumps(list(result.aggregation_names)),
                    json.dumps(list(result.categorical_cols)),
                    result.candidate_count,
                    result.config_hash,
                    result.git_sha,
                    result.created_at,
                    json.dumps(list(artifacts.run_metadata.get("config", {}).get("tags", []))),
                    json.dumps(artifacts.run_metadata.get("config", {})),
                    json.dumps(artifacts.run_metadata, default=str),
                    None if artifact_path is None else str(artifact_path),
                ),
            )

            connection.executemany(
                """
                INSERT INTO candidate_results (
                    candidate_id, run_id, model_type, model_preset, baseline_rmse,
                    baseline_r2, test_rmse, test_r2, rmse_delta_pct,
                    baseline_runtime_seconds, enriched_runtime_seconds, is_selected
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        candidate.candidate_id,
                        result.run_id,
                        candidate.model_type,
                        candidate.model_preset,
                        candidate.baseline_rmse,
                        candidate.baseline_r2,
                        candidate.test_rmse,
                        candidate.test_r2,
                        candidate.rmse_delta_pct,
                        candidate.baseline_runtime_seconds,
                        candidate.enriched_runtime_seconds,
                        int(candidate.candidate_id == result.selected_candidate_id),
                    )
                    for candidate in artifacts.candidate_results
                ],
            )

            connection.executemany(
                """
                INSERT INTO feature_impacts (
                    run_id, candidate_id, feature_space, encoded_feature_name,
                    raw_encoded_feature_name, source_column, feature_origin, encoding,
                    category_value, importance, importance_rank, train_nonzero_rate,
                    test_nonzero_rate, train_mean, train_std, test_mean, test_std,
                    context_group_json, context_group_depth, context_statistic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [self._feature_row(result.run_id, feature) for feature in artifacts.feature_impacts],
            )

            connection.commit()