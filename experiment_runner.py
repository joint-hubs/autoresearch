"""
Reusable experiment runner with rich metadata for single runs and matrices.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover - optional dependency
    psutil = None

from sce import AggregationMethod, CleanupConfig, ContextConfig, StatisticalContextEngine
from sce.baselines import resolve_context_variant_methods
from sce.io import get_dataset_info
from sce.model_presets import load_model_presets
from sce.models import build_model, extract_feature_importance

from experiment_encoding import EncodedFeatureMetadata, encode_feature_frames_with_metadata
from prepare import ACTIVE_CAMPAIGN, evaluate_predictions, get_campaign_config, load_campaign_dataset


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ExperimentConfig:
    description: str = "baseline xgboost with leakage-safe SCE features"
    experiment_name: str = "single_run"
    campaign_name: str = ACTIVE_CAMPAIGN
    comparison_family: str | None = None
    comparison_label: str | None = None
    tags: tuple[str, ...] = ()

    model_types: tuple[str, ...] = ("xgboost", "lightgbm", "catboost")
    model_presets: tuple[str, ...] = ("all",)
    model_type_presets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    model_params: dict[str, Any] = field(default_factory=dict)
    model_type_params: dict[str, dict[str, Any]] = field(default_factory=dict)

    context_variant: str = "sce"
    categorical_mode: str = "manual"
    categorical_cols: list[str] | None = None
    min_categorical_columns: int = 1
    max_cardinality: int = 100
    exclude_cols: tuple[str, ...] = ()

    aggregations: tuple[Any, ...] = (
        AggregationMethod.MEAN,
        AggregationMethod.MEDIAN,
        AggregationMethod.STD,
        AggregationMethod.COUNT,
        AggregationMethod.Q05,
        AggregationMethod.Q20,
        AggregationMethod.Q80,
        AggregationMethod.Q95,
    )
    min_group_size: int = 5
    use_cross_fitting: bool = True
    n_folds: int = 5
    include_global_stats: bool = True
    include_interactions: bool = True
    max_interaction_depth: int = 2
    include_fold_variance: bool = True
    fold_variance_features: tuple[str, ...] = ("std", "lower", "upper")
    add_backoff_depth: bool = False

    use_cleanup: bool = False
    cleanup_overrides: dict[str, Any] = field(default_factory=dict)

    use_log_target: bool = False
    sample_rows: int | None = None


@dataclass(frozen=True)
class CandidateResult:
    candidate_id: str
    model_type: str
    model_preset: str
    baseline_rmse: float
    baseline_r2: float
    test_rmse: float
    test_r2: float
    rmse_delta_pct: float
    baseline_runtime_seconds: float
    enriched_runtime_seconds: float


@dataclass(frozen=True)
class FeatureImpactRecord:
    candidate_id: str
    feature_space: str
    encoded_feature_name: str
    raw_encoded_feature_name: str
    source_column: str
    feature_origin: str
    encoding: str
    category_value: str | None
    importance: float
    importance_rank: int
    train_nonzero_rate: float
    test_nonzero_rate: float
    train_mean: float
    train_std: float
    test_mean: float
    test_std: float
    context_group: tuple[str, ...]
    context_group_depth: int
    context_statistic: str | None


@dataclass(frozen=True)
class ExperimentResult:
    run_id: str
    experiment_name: str
    comparison_family: str | None
    comparison_label: str | None
    description: str
    campaign_name: str
    dataset: str
    target_col: str
    searched_model_types: tuple[str, ...]
    requested_model_presets: tuple[str, ...]
    selected_candidate_id: str
    selected_model_preset: str
    selected_model_type: str
    categorical_mode: str
    context_variant: str
    test_rmse: float
    test_r2: float
    baseline_rmse: float
    baseline_r2: float
    rmse_delta_pct: float
    runtime_seconds: float
    peak_ram_mb: float
    n_train_rows: int
    n_test_rows: int
    n_raw_features: int
    n_sce_features: int
    n_context_features: int
    aggregation_names: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    candidate_count: int
    config_hash: str
    git_sha: str
    created_at: str


@dataclass(frozen=True)
class ExperimentArtifacts:
    result: ExperimentResult
    candidate_results: tuple[CandidateResult, ...]
    feature_impacts: tuple[FeatureImpactRecord, ...]
    run_metadata: dict[str, Any]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "result": asdict(self.result),
            "candidate_results": [asdict(candidate) for candidate in self.candidate_results],
            "run_metadata": self.run_metadata,
        }


@dataclass(frozen=True)
class ModelCandidate:
    model_type: str
    model_preset: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _serialize_config_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return [_serialize_config_value(item) for item in value]
    if isinstance(value, list):
        return [_serialize_config_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _serialize_config_value(item) for key, item in value.items()}
    if is_dataclass(value):
        return {key: _serialize_config_value(item) for key, item in asdict(value).items()}
    return value


def experiment_config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    return {
        field_.name: _serialize_config_value(getattr(config, field_.name))
        for field_ in fields(ExperimentConfig)
    }


def _config_hash(config: ExperimentConfig) -> str:
    payload = json.dumps(experiment_config_to_dict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _peak_ram_mb() -> float:
    if psutil is None:
        return 0.0

    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return float(info.peak_wset / (1024**2))
    return float(info.rss / (1024**2))


def _resolve_model_candidates(config: ExperimentConfig) -> tuple[ModelCandidate, ...]:
    candidates: list[ModelCandidate] = []
    requested_model_types = tuple(dict.fromkeys(config.model_types))
    if not requested_model_types:
        raise ValueError("model_types must contain at least one model backend")

    for model_type in requested_model_types:
        presets = load_model_presets(model_type)
        requested_presets = tuple(
            dict.fromkeys(config.model_type_presets.get(model_type, config.model_presets))
        )
        if any(preset.lower() == "all" for preset in requested_presets):
            resolved_presets = tuple(presets)
        else:
            unknown_presets = [preset for preset in requested_presets if preset not in presets]
            if unknown_presets:
                available = ", ".join(sorted(presets))
                raise ValueError(
                    f"Unknown preset(s) {unknown_presets!r} for model '{model_type}'. "
                    f"Available presets: {available}"
                )
            resolved_presets = requested_presets

        for model_preset in resolved_presets:
            candidates.append(ModelCandidate(model_type=model_type, model_preset=model_preset))

    if not candidates:
        raise ValueError("No model candidates were resolved")

    return tuple(candidates)


def _resolve_model_params(config: ExperimentConfig, candidate: ModelCandidate) -> dict[str, Any]:
    presets = load_model_presets(candidate.model_type)
    params = dict(presets[candidate.model_preset])
    params.update(config.model_params)
    params.update(config.model_type_params.get(candidate.model_type, {}))
    return params


def _resolve_cleanup_config(config: ExperimentConfig) -> CleanupConfig | None:
    if not config.use_cleanup:
        return None
    return CleanupConfig(**config.cleanup_overrides)


def _build_context_config(config: ExperimentConfig) -> ContextConfig:
    campaign = get_campaign_config(config.campaign_name)
    target_col = campaign["target_col"]
    default_categoricals = list(campaign["categorical_feature_cols"])

    if config.categorical_mode not in {"manual", "auto"}:
        raise ValueError("categorical_mode must be either 'manual' or 'auto'")

    categorical_cols = None if config.categorical_mode == "auto" else (config.categorical_cols or default_categoricals)
    resolved_aggregations = resolve_context_variant_methods(
        config.context_variant,
        list(config.aggregations),
    )
    include_fold_variance = config.include_fold_variance if config.context_variant == "sce" else False
    add_backoff_depth = config.add_backoff_depth if config.context_variant == "sce" else False

    return ContextConfig(
        target_col=target_col,
        categorical_cols=None if categorical_cols is None else list(categorical_cols),
        min_categorical_columns=config.min_categorical_columns,
        aggregations=resolved_aggregations,
        min_group_size=config.min_group_size,
        use_cross_fitting=config.use_cross_fitting,
        n_folds=config.n_folds,
        include_fold_variance=include_fold_variance,
        fold_variance_features=list(config.fold_variance_features),
        include_global_stats=config.include_global_stats,
        include_interactions=config.include_interactions,
        max_interaction_depth=config.max_interaction_depth,
        max_cardinality=config.max_cardinality,
        exclude_cols=list(config.exclude_cols),
        add_backoff_depth=add_backoff_depth,
        cleanup_config=_resolve_cleanup_config(config),
    )


def _fit_model_with_metrics(
    train_features,
    y_train,
    test_features,
    y_test,
    config: ExperimentConfig,
    candidate: ModelCandidate,
) -> tuple[np.ndarray, dict[str, float], float, Any]:
    model = build_model(candidate.model_type, _resolve_model_params(config, candidate))
    train_target = np.log1p(y_train.to_numpy(dtype=float)) if config.use_log_target else y_train

    start_time = time.perf_counter()
    model.fit(train_features, train_target)
    runtime_seconds = time.perf_counter() - start_time

    predictions = np.asarray(model.predict(test_features), dtype=float)
    if config.use_log_target:
        predictions = np.expm1(predictions)
    predictions = np.clip(predictions, a_min=0.0, a_max=None)

    metrics = evaluate_predictions(y_test, predictions)
    return predictions, metrics, runtime_seconds, model


def _parse_context_descriptor(source_column: str, target_col: str) -> tuple[tuple[str, ...], str | None]:
    marker = f"_{target_col}_"
    if marker not in source_column:
        return (), None
    group_part, statistic = source_column.split(marker, 1)
    return tuple(part for part in group_part.split("__") if part), statistic or None


def _build_feature_impacts(
    candidate_id: str,
    feature_space: str,
    metadata: tuple[EncodedFeatureMetadata, ...],
    model: Any,
    train_features,
    target_col: str,
) -> list[FeatureImpactRecord]:
    importance_df = extract_feature_importance(model, train_features.columns)
    metadata_by_feature = {item.encoded_feature_name: item for item in metadata}
    impacts: list[FeatureImpactRecord] = []

    ordered_importance = importance_df.sort_values("importance", ascending=False).reset_index(drop=True)
    for rank, row in enumerate(ordered_importance.itertuples(index=False), start=1):
        feature_name = str(row.feature)
        meta = metadata_by_feature.get(feature_name)
        if meta is None:
            continue

        context_group, context_statistic = _parse_context_descriptor(meta.source_column, target_col)
        impacts.append(
            FeatureImpactRecord(
                candidate_id=candidate_id,
                feature_space=feature_space,
                encoded_feature_name=meta.encoded_feature_name,
                raw_encoded_feature_name=meta.raw_encoded_feature_name,
                source_column=meta.source_column,
                feature_origin=meta.feature_origin,
                encoding=meta.encoding,
                category_value=meta.category_value,
                importance=float(row.importance),
                importance_rank=rank,
                train_nonzero_rate=meta.train_nonzero_rate,
                test_nonzero_rate=meta.test_nonzero_rate,
                train_mean=meta.train_mean,
                train_std=meta.train_std,
                test_mean=meta.test_mean,
                test_std=meta.test_std,
                context_group=context_group,
                context_group_depth=len(context_group),
                context_statistic=context_statistic,
            )
        )

    return impacts


def _feature_snapshot(
    feature_impacts: list[FeatureImpactRecord],
    selected_candidate_id: str,
    feature_space: str,
    feature_origin: str | None = None,
    limit: int = 15,
) -> list[dict[str, Any]]:
    records = [
        record
        for record in feature_impacts
        if record.candidate_id == selected_candidate_id and record.feature_space == feature_space
    ]
    if feature_origin is not None:
        records = [record for record in records if record.feature_origin == feature_origin]

    records = sorted(records, key=lambda item: item.importance, reverse=True)[:limit]
    return [
        {
            "feature": record.encoded_feature_name,
            "source_column": record.source_column,
            "feature_origin": record.feature_origin,
            "importance": record.importance,
            "importance_rank": record.importance_rank,
            "context_group": list(record.context_group),
            "context_statistic": record.context_statistic,
        }
        for record in records
    ]


def run_experiment(config: ExperimentConfig) -> ExperimentArtifacts:
    created_at = _utc_now()
    config_hash = _config_hash(config)
    git_sha = _git_sha()
    run_id = f"{config.campaign_name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}-{config_hash[:8]}"
    start_time = time.perf_counter()

    candidates = _resolve_model_candidates(config)
    searched_model_types = tuple(dict.fromkeys(candidate.model_type for candidate in candidates))
    bundle = load_campaign_dataset(config.campaign_name, sample_rows=config.sample_rows)
    dataset_info = get_dataset_info(bundle.dataset_name)
    campaign_config = get_campaign_config(config.campaign_name)

    baseline_bundle = encode_feature_frames_with_metadata(
        bundle.train_df,
        bundle.test_df,
        bundle.target_col,
    )

    engine = StatisticalContextEngine(_build_context_config(config))
    train_enriched = engine.fit_transform(bundle.train_df)
    test_enriched = engine.transform(bundle.test_df.drop(columns=[bundle.target_col]))
    context_source_columns = tuple(
        column for column in train_enriched.columns if column not in bundle.train_df.columns
    )
    enriched_bundle = encode_feature_frames_with_metadata(
        train_enriched,
        test_enriched,
        bundle.target_col,
        context_source_columns=set(context_source_columns),
    )

    aggregation_names = tuple(method.value for method in engine.config.aggregations)
    categorical_cols = tuple(getattr(engine, "_categorical_cols", []) or [])

    feature_impacts: list[FeatureImpactRecord] = []
    candidate_results: list[CandidateResult] = []
    target_train = bundle.train_df[bundle.target_col]
    target_test = bundle.test_df[bundle.target_col]

    for candidate in candidates:
        candidate_id = f"{run_id}:{candidate.model_type}:{candidate.model_preset}"
        _, baseline_metrics, baseline_runtime, baseline_model = _fit_model_with_metrics(
            baseline_bundle.train_frame,
            target_train,
            baseline_bundle.test_frame,
            target_test,
            config,
            candidate,
        )
        _, sce_metrics, sce_runtime, sce_model = _fit_model_with_metrics(
            enriched_bundle.train_frame,
            target_train,
            enriched_bundle.test_frame,
            target_test,
            config,
            candidate,
        )

        candidate_results.append(
            CandidateResult(
                candidate_id=candidate_id,
                model_type=candidate.model_type,
                model_preset=candidate.model_preset,
                baseline_rmse=baseline_metrics["rmse"],
                baseline_r2=baseline_metrics["r2"],
                test_rmse=sce_metrics["rmse"],
                test_r2=sce_metrics["r2"],
                rmse_delta_pct=100.0
                * (baseline_metrics["rmse"] - sce_metrics["rmse"])
                / baseline_metrics["rmse"],
                baseline_runtime_seconds=baseline_runtime,
                enriched_runtime_seconds=sce_runtime,
            )
        )
        feature_impacts.extend(
            _build_feature_impacts(
                candidate_id,
                "baseline",
                baseline_bundle.feature_metadata,
                baseline_model,
                baseline_bundle.train_frame,
                bundle.target_col,
            )
        )
        feature_impacts.extend(
            _build_feature_impacts(
                candidate_id,
                "sce",
                enriched_bundle.feature_metadata,
                sce_model,
                enriched_bundle.train_frame,
                bundle.target_col,
            )
        )

    if not candidate_results:
        raise RuntimeError("No model candidates were evaluated")

    best_candidate = min(candidate_results, key=lambda result: result.test_rmse)
    runtime_seconds = time.perf_counter() - start_time
    n_context_features = sum(
        1 for item in enriched_bundle.feature_metadata if item.feature_origin == "context"
    )

    result = ExperimentResult(
        run_id=run_id,
        experiment_name=config.experiment_name,
        comparison_family=config.comparison_family,
        comparison_label=config.comparison_label,
        description=config.description,
        campaign_name=config.campaign_name,
        dataset=bundle.dataset_name,
        target_col=bundle.target_col,
        searched_model_types=searched_model_types,
        requested_model_presets=config.model_presets,
        selected_candidate_id=best_candidate.candidate_id,
        selected_model_preset=best_candidate.model_preset,
        selected_model_type=best_candidate.model_type,
        categorical_mode=config.categorical_mode,
        context_variant=config.context_variant,
        test_rmse=best_candidate.test_rmse,
        test_r2=best_candidate.test_r2,
        baseline_rmse=best_candidate.baseline_rmse,
        baseline_r2=best_candidate.baseline_r2,
        rmse_delta_pct=best_candidate.rmse_delta_pct,
        runtime_seconds=runtime_seconds,
        peak_ram_mb=_peak_ram_mb(),
        n_train_rows=bundle.n_train_rows,
        n_test_rows=bundle.n_test_rows,
        n_raw_features=baseline_bundle.train_frame.shape[1],
        n_sce_features=enriched_bundle.train_frame.shape[1],
        n_context_features=n_context_features,
        aggregation_names=aggregation_names,
        categorical_cols=categorical_cols,
        candidate_count=len(candidate_results),
        config_hash=config_hash,
        git_sha=git_sha,
        created_at=created_at,
    )

    run_metadata = {
        "config": experiment_config_to_dict(config),
        "campaign_config": campaign_config,
        "dataset_info": {
            "source": dataset_info.source,
            "path": str(dataset_info.path),
            "remote_source": dataset_info.remote_source,
        },
        "context_source_columns": list(context_source_columns),
        "selected_feature_snapshot": {
            "baseline_top_features": _feature_snapshot(
                feature_impacts,
                best_candidate.candidate_id,
                "baseline",
            ),
            "sce_top_features": _feature_snapshot(
                feature_impacts,
                best_candidate.candidate_id,
                "sce",
            ),
            "sce_context_top_features": _feature_snapshot(
                feature_impacts,
                best_candidate.candidate_id,
                "sce",
                feature_origin="context",
            ),
        },
    }

    return ExperimentArtifacts(
        result=result,
        candidate_results=tuple(candidate_results),
        feature_impacts=tuple(feature_impacts),
        run_metadata=run_metadata,
    )