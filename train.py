"""
Autoresearch experiment runner for Statistical Context Engineering (SCE).

Edit the EXPERIMENT block to try new aggregation schemes, cleanup rules,
categorical grouping choices, model backends, and hyperparameters.

Usage:
    uv run train.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover - optional, but we install it by default
    psutil = None

from sce import (
    AggregationMethod,
    CleanupConfig,
    ContextConfig,
    StatisticalContextEngine,
    build_model,
    load_model_presets,
    resolve_context_variant_methods,
)

from prepare import (
    DATASET_NAME,
    TARGET_COL,
    TIME_BUDGET,
    DatasetBundle,
    encode_feature_frames,
    evaluate_predictions,
    load_experiment_dataset,
)


@dataclass(frozen=True)
class ExperimentConfig:
    description: str = "baseline xgboost with leakage-safe SCE features"

    model_types: tuple[str, ...] = ("xgboost", "lightgbm", "catboost")
    model_presets: tuple[str, ...] = ("all",)
    model_type_presets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    model_params: dict[str, Any] = field(default_factory=dict)
    model_type_params: dict[str, dict[str, Any]] = field(default_factory=dict)

    context_variant: str = "sce"
    categorical_mode: str = "manual"
    categorical_cols: list[str] | None = field(
        default_factory=lambda: ["city", "room_type", "property_type", "is_superhost"]
    )
    min_categorical_columns: int = 1
    max_cardinality: int = 100
    exclude_cols: tuple[str, ...] = ()

    aggregations: tuple[AggregationMethod, ...] = (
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


# ---------------------------------------------------------------------------
# Edit this block when you want to run a new experiment.
# ---------------------------------------------------------------------------

EXPERIMENT = ExperimentConfig(
    description="target_mean city+room_type no global_stats xgboost n_est=500",
    context_variant="target_mean",
    include_interactions=False,
    include_fold_variance=False,
    include_global_stats=False,
    categorical_cols=["city", "room_type"],
    model_types=("xgboost",),
    model_type_presets={"xgboost": ("shallow",)},
    model_type_params={"xgboost": {"n_estimators": 500, "learning_rate": 0.02}},
)


@dataclass(frozen=True)
class ModelCandidate:
    model_type: str
    model_preset: str


@dataclass(frozen=True)
class CandidateResult:
    model_type: str
    model_preset: str
    baseline_rmse: float
    baseline_r2: float
    test_rmse: float
    test_r2: float
    rmse_delta_pct: float


@dataclass(frozen=True)
class ExperimentResult:
    dataset: str
    target_col: str
    searched_model_types: tuple[str, ...]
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
    candidate_results: tuple[CandidateResult, ...]


def _check_time_budget(start_time: float, stage: str) -> None:
    elapsed = time.perf_counter() - start_time
    if elapsed > TIME_BUDGET:
        raise TimeoutError(
            f"Exceeded time budget after {stage}: {elapsed:.1f}s > {TIME_BUDGET}s"
        )


def _elapsed_seconds(start_time: float) -> float:
    return time.perf_counter() - start_time


def _peak_ram_mb() -> float:
    if psutil is None:
        return 0.0

    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return float(info.peak_wset / (1024**2))
    return float(info.rss / (1024**2))


def _resolve_model_types(config: ExperimentConfig) -> tuple[str, ...]:
    requested_model_types = tuple(dict.fromkeys(config.model_types))
    if not requested_model_types:
        raise ValueError("model_types must contain at least one model backend")

    for model_type in requested_model_types:
        load_model_presets(model_type)

    return requested_model_types


def _resolve_model_presets_for_type(
    config: ExperimentConfig,
    model_type: str,
) -> tuple[str, ...]:
    presets = load_model_presets(model_type)
    requested_presets = tuple(
        dict.fromkeys(config.model_type_presets.get(model_type, config.model_presets))
    )
    if not requested_presets:
        raise ValueError(
            f"No presets requested for model '{model_type}'. "
            "Set model_presets or model_type_presets."
        )

    if any(preset.lower() == "all" for preset in requested_presets):
        return tuple(presets)

    unknown_presets = [preset for preset in requested_presets if preset not in presets]
    if unknown_presets:
        available = ", ".join(sorted(presets))
        raise ValueError(
            f"Unknown preset(s) {unknown_presets!r} for model '{model_type}'. "
            f"Available presets: {available}"
        )

    return requested_presets


def _resolve_model_candidates(config: ExperimentConfig) -> tuple[ModelCandidate, ...]:
    candidates: list[ModelCandidate] = []
    for model_type in _resolve_model_types(config):
        for model_preset in _resolve_model_presets_for_type(config, model_type):
            candidates.append(ModelCandidate(model_type=model_type, model_preset=model_preset))

    if not candidates:
        raise ValueError("No model candidates were resolved")

    return tuple(candidates)


def _resolve_model_params(
    config: ExperimentConfig,
    model_type: str,
    model_preset: str,
) -> dict[str, Any]:
    presets = load_model_presets(model_type)
    params = dict(presets[model_preset])
    params.update(config.model_params)
    params.update(config.model_type_params.get(model_type, {}))
    return params


def _resolve_cleanup_config(config: ExperimentConfig) -> CleanupConfig | None:
    if not config.use_cleanup:
        return None
    return CleanupConfig(**config.cleanup_overrides)


def _build_context_config(config: ExperimentConfig) -> ContextConfig:
    if config.categorical_mode not in {"manual", "auto"}:
        raise ValueError("categorical_mode must be either 'manual' or 'auto'")

    categorical_cols = None if config.categorical_mode == "auto" else config.categorical_cols
    resolved_aggregations = resolve_context_variant_methods(
        config.context_variant,
        list(config.aggregations),
    )

    return ContextConfig(
        target_col=TARGET_COL,
        categorical_cols=None if categorical_cols is None else list(categorical_cols),
        min_categorical_columns=config.min_categorical_columns,
        aggregations=resolved_aggregations,
        min_group_size=config.min_group_size,
        use_cross_fitting=config.use_cross_fitting,
        n_folds=config.n_folds,
        include_fold_variance=config.include_fold_variance,
        fold_variance_features=list(config.fold_variance_features),
        include_global_stats=config.include_global_stats,
        include_interactions=config.include_interactions,
        max_interaction_depth=config.max_interaction_depth,
        max_cardinality=config.max_cardinality,
        exclude_cols=list(config.exclude_cols),
        add_backoff_depth=config.add_backoff_depth,
        cleanup_config=_resolve_cleanup_config(config),
    )


def _fit_model(
    train_features,
    y_train,
    test_features,
    config: ExperimentConfig,
    candidate: ModelCandidate,
) -> np.ndarray:
    model = build_model(
        candidate.model_type,
        _resolve_model_params(config, candidate.model_type, candidate.model_preset),
    )
    train_target = np.log1p(y_train.to_numpy(dtype=float)) if config.use_log_target else y_train
    model.fit(train_features, train_target)

    predictions = np.asarray(model.predict(test_features), dtype=float)
    if config.use_log_target:
        predictions = np.expm1(predictions)
    return np.clip(predictions, a_min=0.0, a_max=None)


def _prepare_baseline_features(bundle: DatasetBundle):
    return encode_feature_frames(
        bundle.train_df,
        bundle.test_df,
        bundle.target_col,
    )


def _prepare_sce_features(
    bundle: DatasetBundle,
    config: ExperimentConfig,
) -> tuple[Any, Any, tuple[str, ...], tuple[str, ...]]:
    engine = StatisticalContextEngine(_build_context_config(config))
    train_enriched = engine.fit_transform(bundle.train_df)
    test_enriched = engine.transform(bundle.test_df.drop(columns=[bundle.target_col]))

    sce_train, sce_test = encode_feature_frames(
        train_enriched,
        test_enriched,
        bundle.target_col,
    )
    resolved_categoricals = tuple(getattr(engine, "_categorical_cols", []) or [])
    aggregation_names = tuple(method.value for method in engine.config.aggregations)
    return sce_train, sce_test, aggregation_names, resolved_categoricals


def run_experiment(config: ExperimentConfig) -> ExperimentResult:
    start_time = time.perf_counter()
    candidates = _resolve_model_candidates(config)
    searched_model_types = tuple(dict.fromkeys(candidate.model_type for candidate in candidates))

    print(f"Running experiment: {config.description}")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Model types: {', '.join(searched_model_types)}")

    bundle = load_experiment_dataset(sample_rows=config.sample_rows)
    _check_time_budget(start_time, "dataset load")

    print("Preparing baseline features...")
    baseline_train, baseline_test = _prepare_baseline_features(bundle)
    raw_feature_count = baseline_train.shape[1]
    _check_time_budget(start_time, "baseline feature prep")

    print("Computing SCE features...")
    sce_train, sce_test, aggregation_names, categorical_cols = _prepare_sce_features(bundle, config)
    sce_feature_count = sce_train.shape[1]
    _check_time_budget(start_time, "sce feature prep")

    candidate_results: list[CandidateResult] = []
    total_candidates = len(candidates)

    for candidate_index, candidate in enumerate(candidates, start=1):
        print(
            f"Evaluating candidate {candidate_index}/{total_candidates}: "
            f"{candidate.model_type}/{candidate.model_preset}"
        )

        baseline_predictions = _fit_model(
            baseline_train,
            bundle.train_df[bundle.target_col],
            baseline_test,
            config,
            candidate,
        )
        baseline_metrics = evaluate_predictions(bundle.test_df[bundle.target_col], baseline_predictions)

        sce_predictions = _fit_model(
            sce_train,
            bundle.train_df[bundle.target_col],
            sce_test,
            config,
            candidate,
        )
        sce_metrics = evaluate_predictions(bundle.test_df[bundle.target_col], sce_predictions)

        candidate_results.append(
            CandidateResult(
                model_type=candidate.model_type,
                model_preset=candidate.model_preset,
                baseline_rmse=baseline_metrics["rmse"],
                baseline_r2=baseline_metrics["r2"],
                test_rmse=sce_metrics["rmse"],
                test_r2=sce_metrics["r2"],
                rmse_delta_pct=100.0
                * (baseline_metrics["rmse"] - sce_metrics["rmse"])
                / baseline_metrics["rmse"],
            )
        )

        if _elapsed_seconds(start_time) > TIME_BUDGET:
            print(
                "Reached time budget after candidate "
                f"'{candidate.model_type}/{candidate.model_preset}', stopping sweep."
            )
            break

    if not candidate_results:
        raise RuntimeError("No model candidates were evaluated")

    best_candidate = min(candidate_results, key=lambda result: result.test_rmse)
    runtime_seconds = _elapsed_seconds(start_time)

    return ExperimentResult(
        dataset=bundle.dataset_name,
        target_col=bundle.target_col,
        searched_model_types=searched_model_types,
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
        n_raw_features=raw_feature_count,
        n_sce_features=sce_feature_count,
        n_context_features=sce_feature_count - raw_feature_count,
        aggregation_names=aggregation_names,
        categorical_cols=categorical_cols,
        candidate_results=tuple(candidate_results),
    )


def _print_summary(result: ExperimentResult, config: ExperimentConfig) -> None:
    resolved_categorical_cols = ", ".join(result.categorical_cols) if result.categorical_cols else "none"
    aggregation_names = ",".join(result.aggregation_names)
    searched_model_types = ",".join(result.searched_model_types)

    print("---")
    print(f"dataset:           {result.dataset}")
    print(f"target_col:        {result.target_col}")
    print(f"searched_model_types: {searched_model_types}")
    print(f"requested_model_presets: {','.join(config.model_presets)}")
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
    print(f"aggregations:      {aggregation_names}")
    print(f"categorical_cols:  {resolved_categorical_cols}")
    for candidate_result in result.candidate_results:
        print(
            "candidate_result:  "
            f"{candidate_result.model_type}/{candidate_result.model_preset} | "
            f"test_rmse={candidate_result.test_rmse:.6f} | "
            f"baseline_rmse={candidate_result.baseline_rmse:.6f} | "
            f"test_r2={candidate_result.test_r2:.6f} | "
            f"rmse_delta_pct={candidate_result.rmse_delta_pct:.2f}"
        )
    print(f"description:       {config.description}")


if __name__ == "__main__":
    _print_summary(run_experiment(EXPERIMENT), EXPERIMENT)