"""
Run curated experiment comparison matrices and persist them to the registry.

Usage:
    uv run run_matrix.py --show-plan
    uv run run_matrix.py --comparison context_variants --comparison context_controls
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

from sce import AggregationMethod

from experiment_registry import ResultRegistry
from experiment_runner import ExperimentConfig, run_experiment
from prepare import CAMPAIGNS, get_campaign_config


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "results" / "experiment_registry.sqlite"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "results" / "runs"


@dataclass(frozen=True)
class ComparisonVariant:
    label: str
    overrides: dict[str, object]


@dataclass(frozen=True)
class ComparisonSpec:
    name: str
    description: str
    variants: tuple[ComparisonVariant, ...]
    tags: tuple[str, ...] = ()


DEFAULT_MODEL_TYPE_PRESETS = {
    "xgboost": ("default", "shallow"),
    "lightgbm": ("default", "shallow"),
    "catboost": ("default", "shallow"),
    "random_forest": ("default",),
    "extra_trees": ("default",),
    "gradient_boosting": ("default",),
    "ridge": ("default",),
}


DEFAULT_COMPARISONS = {
    "context_variants": ComparisonSpec(
        name="context_variants",
        description="Compare SCE against structured context baselines",
        tags=("baseline-family",),
        variants=(
            ComparisonVariant("sce_full", {"context_variant": "sce"}),
            ComparisonVariant("target_mean", {"context_variant": "target_mean"}),
            ComparisonVariant(
                "hierarchical_mean_count",
                {"context_variant": "hierarchical_mean_count"},
            ),
            ComparisonVariant(
                "hierarchical_mean_std_count",
                {"context_variant": "hierarchical_mean_std_count"},
            ),
        ),
    ),
    "context_controls": ComparisonSpec(
        name="context_controls",
        description="Ablate high-impact context engineering choices",
        tags=("context-controls",),
        variants=(
            ComparisonVariant("full_context", {}),
            ComparisonVariant("no_interactions", {"include_interactions": False}),
            ComparisonVariant("no_fold_variance", {"include_fold_variance": False}),
            ComparisonVariant("cleanup_enabled", {"use_cleanup": True}),
            ComparisonVariant("backoff_depth", {"add_backoff_depth": True}),
        ),
    ),
    "categorical_modes": ComparisonSpec(
        name="categorical_modes",
        description="Compare manual versus auto grouping discovery",
        tags=("grouping-mode",),
        variants=(
            ComparisonVariant("manual_groups", {"categorical_mode": "manual"}),
            ComparisonVariant("auto_groups", {"categorical_mode": "auto"}),
        ),
    ),
    "cross_fit_controls": ComparisonSpec(
        name="cross_fit_controls",
        description="Compare cross-fitting and fold depth choices",
        tags=("cross-fit",),
        variants=(
            ComparisonVariant("cross_fit_5", {"use_cross_fitting": True, "n_folds": 5}),
            ComparisonVariant("cross_fit_3", {"use_cross_fitting": True, "n_folds": 3}),
            ComparisonVariant("no_cross_fit", {"use_cross_fitting": False}),
        ),
    ),
}


def _base_config(campaign_name: str, sample_rows: int | None) -> ExperimentConfig:
    campaign = get_campaign_config(campaign_name)
    return ExperimentConfig(
        description=f"matrix comparison on {campaign_name}",
        experiment_name="matrix_run",
        campaign_name=campaign_name,
        tags=("matrix", campaign_name),
        model_types=(
            "xgboost",
            "lightgbm",
            "catboost",
            "random_forest",
            "extra_trees",
            "gradient_boosting",
            "ridge",
        ),
        model_presets=("default",),
        model_type_presets=DEFAULT_MODEL_TYPE_PRESETS,
        categorical_cols=list(campaign["categorical_feature_cols"]),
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
        sample_rows=sample_rows,
    )


def _expand_configs(
    campaign_names: list[str],
    comparison_names: list[str],
    sample_rows: int | None,
) -> list[ExperimentConfig]:
    expanded: list[ExperimentConfig] = []

    for campaign_name in campaign_names:
        base_config = _base_config(campaign_name, sample_rows)
        for comparison_name in comparison_names:
            spec = DEFAULT_COMPARISONS[comparison_name]
            for variant in spec.variants:
                overrides = {
                    "comparison_family": spec.name,
                    "comparison_label": variant.label,
                    "description": f"{spec.description}: {variant.label} on {campaign_name}",
                    "tags": tuple(dict.fromkeys(base_config.tags + spec.tags + (variant.label,))),
                }
                overrides.update(variant.overrides)
                expanded.append(replace(base_config, **overrides))

    return expanded


def _print_plan(configs: list[ExperimentConfig]) -> None:
    print(f"Planned runs: {len(configs)}")
    for index, config in enumerate(configs, start=1):
        print(
            f"[{index:02d}] {config.campaign_name} | {config.comparison_family} | "
            f"{config.comparison_label} | models={','.join(config.model_types)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a curated experiment matrix")
    parser.add_argument(
        "--campaign",
        action="append",
        dest="campaigns",
        help="Campaign name to include. Repeat to limit the matrix.",
    )
    parser.add_argument(
        "--comparison",
        action="append",
        dest="comparisons",
        choices=sorted(DEFAULT_COMPARISONS),
        help="Comparison family to include. Repeat to select multiple families.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Optional deterministic sample cap applied to every run",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="SQLite registry path for persisting the matrix",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Directory for per-run JSON artifacts",
    )
    parser.add_argument(
        "--show-plan",
        action="store_true",
        help="Print the expanded matrix without running it",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Optional cap on how many planned runs to execute",
    )
    args = parser.parse_args()

    campaign_names = args.campaigns or sorted(CAMPAIGNS)
    comparison_names = args.comparisons or sorted(DEFAULT_COMPARISONS)
    configs = _expand_configs(campaign_names, comparison_names, args.sample_rows)

    if args.max_runs is not None:
        configs = configs[: args.max_runs]

    _print_plan(configs)
    if args.show_plan:
        return 0

    registry = ResultRegistry(args.database)
    failures: list[tuple[ExperimentConfig, str]] = []

    for index, config in enumerate(configs, start=1):
        print(
            f"\n[{index}/{len(configs)}] running {config.campaign_name} | "
            f"{config.comparison_family} | {config.comparison_label}"
        )
        try:
            artifacts = run_experiment(config)
            artifact_path = registry.write_summary_artifact(artifacts, args.artifact_dir)
            registry.record(artifacts, artifact_path)
            print(
                f"  run_id={artifacts.result.run_id} | best={artifacts.result.selected_model_type}/"
                f"{artifacts.result.selected_model_preset} | rmse={artifacts.result.test_rmse:.6f} | "
                f"delta={artifacts.result.rmse_delta_pct:.2f}%"
            )
        except Exception as exc:
            failures.append((config, str(exc)))
            print(f"  FAILED: {exc}")

    print(f"\nCompleted runs: {len(configs) - len(failures)}")
    print(f"Failed runs: {len(failures)}")
    if failures:
        for config, message in failures:
            print(
                f"  - {config.campaign_name} | {config.comparison_family} | "
                f"{config.comparison_label}: {message}"
            )

    print(f"Database: {args.database}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())