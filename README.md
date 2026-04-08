# autoresearch

Autonomous experiment loop for Statistical Context Engineering (SCE).

This repo keeps the structure of the original `autoresearch` idea, but swaps the GPU LLM training workload for a CPU-friendly SCE feature-engineering workload. Instead of editing transformer code and training for five minutes, an agent edits a single experiment file, runs one downstream regression experiment, checks the held-out metric, and keeps or discards the change.

## Why this use case fits

SCE is a strong fit for autonomous experimentation:

- No large GPU requirement.
- A clear fixed metric on a held-out split.
- A large search space across aggregation methods, interactions, cleanup rules, model backends, and hyperparameters.
- Short runtimes, so you can run many experiments on a laptop.

## Repo layout

- `prepare.py` defines the fixed campaign: dataset, target, split, feature encoding, and evaluation helpers.
- `train.py` is the only file the agent should modify during an experiment campaign, and it can sweep multiple model backends plus multiple presets per backend in a single run.
- `program.md` contains the autonomous research instructions.
- `pyproject.toml` points `uv` at the sibling SCE repo in `../sce`.

## Default campaign

- Dataset: `rental_poland_short`
- Target: `price_PLN_per_night`
- Primary metric: `test_rmse` (lower is better)
- Secondary metrics: `test_r2`, `baseline_rmse`, `runtime_seconds`, `peak_ram_mb`
- Time budget: 90 seconds

The default dataset is bundled with the local SCE repo, so you can run this on CPU-only hardware.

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

## Changing the campaign later

If you want to run a different dataset later, change the fixed constants in `prepare.py` on a fresh branch before starting a new experiment family. Keep `prepare.py` fixed while a campaign is running so results remain comparable.

If you want to broaden the model search later, `train.py` already supports any backend exposed by the local SCE package:

- `xgboost`
- `lightgbm`
- `catboost`
- `ridge`
- `random_forest`
- `extra_trees`
- `gradient_boosting`

## Experiment philosophy

Keep changes small and comparable. A good autonomous loop here is:

1. change one idea in `train.py`
2. run `uv run train.py`
3. compare the best `test_rmse` reported for the model-and-preset sweep
4. keep or discard

One run can evaluate multiple model backends and multiple presets per backend. By default, the runner sweeps `xgboost`, `lightgbm`, and `catboost` with `model_presets=("all",)` and reports the best model/preset combination as the main experiment score.