# autoresearch

Autonomous and batch experiment harness for Statistical Context Engineering (SCE).

This repo keeps the lightweight single-run autoresearch loop, but now also supports larger comparison programs with a persistent results database. The intent is to let you iterate quickly on one campaign and, when needed, scale out to a structured experiment registry across datasets, models, baselines, and configuration families.

## What it does

- Runs one fixed campaign through `train.py` for the classic keep-or-discard loop.
- Runs curated multi-dataset comparison matrices through `run_matrix.py`.
- Persists run-level, candidate-level, and feature-level metadata into SQLite.
- Exports rollup CSV and Markdown summaries through `summarize_registry.py`.

## Repo layout

- `prepare.py` defines dataset campaigns, split rules, and evaluation helpers.
- `train.py` runs one campaign and writes its result to the registry by default.
- `run_matrix.py` expands curated comparison families across multiple campaigns.
- `experiment_runner.py` holds the reusable execution logic.
- `experiment_registry.py` manages the SQLite-backed results database.
- `experiment_encoding.py` keeps encoded-feature lineage and summary statistics.
- `summarize_registry.py` generates comparison-friendly exports from the database.
- `program.md` contains the autonomous research instructions.
- `pyproject.toml` points `uv` at the sibling SCE repo in `../sce`.

## Current default campaign

- Campaign: `melbourne_housing`
- Dataset: `melbourne_housing`
- Target: `Price`
- Primary metric: `test_rmse`
- Secondary metrics: `test_r2`, `baseline_rmse`, `runtime_seconds`, `peak_ram_mb`

The active campaign is controlled in `prepare.py`. Keep it fixed while an autonomous loop is running so comparisons remain meaningful.

## Quick start

Requirements:

- Python 3.10+
- `uv`
- The SCE repo checked out next to this repo at `../sce`

Commands:

```bash
uv sync
uv run prepare.py
uv run train.py
```

That will:

- load the active campaign
- run the model-and-preset sweep for that campaign
- print a concise run summary
- write a JSON artifact under `results/runs/`
- append run, candidate, and feature-impact rows to `results/experiment_registry.sqlite`

## Building a larger comparison database

Use the curated matrix runner when you want broad comparisons instead of one-off experiments.

Show the planned matrix first:

```bash
uv run run_matrix.py --show-plan
```

Run selected comparison families:

```bash
uv run run_matrix.py \
  --comparison context_variants \
  --comparison context_controls \
  --comparison categorical_modes
```

Limit the matrix to specific campaigns if needed:

```bash
uv run run_matrix.py --campaign melbourne_housing --campaign rental_poland_short
```

The matrix runner stores:

- one row per experiment run
- one row per evaluated model candidate
- one row per feature impact entry for baseline and SCE feature spaces

## Registry outputs

The SQLite registry lives at:

- `results/experiment_registry.sqlite`

Per-run JSON summaries live at:

- `results/runs/`

To export rollups for later comparison analysis:

```bash
uv run summarize_registry.py
```

This writes outputs under `results/analysis/`, including:

- `run_leaderboard.csv`
- `best_runs_by_dataset.csv`
- `comparison_summary.csv`
- `candidate_leaderboard.csv`
- `top_context_features.csv`
- `summary.md`

## What gets traced

Each run now captures more than the headline metric:

- config hash and git SHA
- campaign and dataset metadata
- selected model and all evaluated candidate models
- baseline and SCE runtime per candidate
- encoded feature lineage back to source columns
- feature importance for baseline and SCE feature spaces
- top context features for the winning candidate

## Experiment philosophy

For the classic autoresearch loop, keep changes small and comparable:

1. change one idea in `train.py`
2. run `uv run train.py`
3. compare the best `test_rmse` reported for the model-and-preset sweep
4. keep or discard

For wider benchmarking, use `run_matrix.py` instead of turning one `train.py` run into an unstructured mega-sweep.