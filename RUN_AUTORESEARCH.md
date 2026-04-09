# Run Autoresearch

This file explains how to use the SCE autoresearch harness in two modes:

- the classic single-run autonomous loop built around `train.py`
- the larger comparison workflow built around `run_matrix.py` and the SQLite registry

## What This Repo Runs

This repo is an experiment harness for Statistical Context Engineering (SCE).

- `prepare.py` defines campaign datasets, split logic, feature encoding helpers, and evaluation.
- `train.py` is the editable single-run experiment surface.
- `run_matrix.py` expands curated comparison families across campaigns.
- `summarize_registry.py` exports rollups from the SQLite registry.
- `program.md` is the instruction file for the coding agent that will run the research loop.

During one autonomous campaign, keep `prepare.py` fixed and let the agent modify only `train.py`.

## Prerequisites

- Windows PowerShell
- Python 3.10+
- `uv`
- The SCE repo checked out next to this repo at `../sce`

Current default campaign:

- Campaign: `melbourne_housing`
- Dataset: `melbourne_housing`
- Target: `Price`
- Primary metric: `test_rmse`
- Time budget per run: 120 seconds

## One-Time Setup

From the repo root, install dependencies:

```powershell
uv sync
```

Verify the fixed campaign:

```powershell
uv run prepare.py
```

You should see the dataset, target, row counts, and feature counts.

## Commit The Starting Point

Before starting autonomous research, commit the current harness state.

```powershell
git add README.md RUN_AUTORESEARCH.md prepare.py program.md pyproject.toml train.py run_matrix.py summarize_registry.py uv.lock
git commit -m "Set up SCE autoresearch harness"
```

## Initialize The Lightweight Log

Create `results.tsv` once and keep it out of git if you still want the simple commit log alongside the richer database:

```powershell
if (-not (Test-Path results.tsv)) {
  "commit`ttest_rmse`tbaseline_rmse`truntime_s`tstatus`tdescription" | Set-Content results.tsv
}
Add-Content .git/info/exclude "results.tsv"
```

## What The Registry Writes Automatically

`train.py` writes to the richer registry by default unless you pass `--skip-database`.

Default paths:

- SQLite registry: `results/experiment_registry.sqlite`
- Per-run JSON artifacts: `results/runs/`

The registry stores:

- one row per run
- one row per evaluated model candidate
- one row per feature impact entry

## Run The Baseline Once

This gives you the starting score before the agent begins changing `train.py`.

```powershell
uv run train.py > run.log 2>&1
Select-String -Path run.log -Pattern '^(selected_model_type|selected_model_preset|test_rmse|baseline_rmse|runtime_seconds|database_path|artifact_path):' | ForEach-Object { $_.Line }
git rev-parse --short HEAD
```

Append the baseline manually to `results.tsv` if you want the legacy log to start before the agent takes over.

## Start The Autonomous Loop

Open your coding agent in this repo and give it a prompt like this:

```text
Read program.md and start the autoresearch loop.
Keep prepare.py fixed.
Modify only train.py.
For each experiment:
1. make one change
2. git commit
3. run uv run train.py > run.log 2>&1
4. extract selected_model_type, selected_model_preset, test_rmse, baseline_rmse, runtime_seconds
5. append results.tsv
6. keep the commit only if test_rmse improves
7. continue until interrupted
```

`program.md` is the formal instruction file for the agent. The prompt above is just the clean way to kick it off.

## What One Run Does

By default, one run of `train.py`:

1. loads the fixed campaign from `prepare.py`
2. prepares raw baseline features
3. computes SCE-enriched features
4. evaluates multiple model backends
5. evaluates multiple presets per backend
6. reports the best model/preset pair by `test_rmse`
7. writes run, candidate, and feature-impact metadata into the SQLite registry

Current default sweep:

- model types: `xgboost`, `lightgbm`, `catboost`
- presets: all presets defined by SCE for each backend

## How To Read The Output

The main summary fields are:

- `run_id`: unique registry identifier for the run
- `selected_model_type`: the best backend in that run
- `selected_model_preset`: the best preset in that run
- `test_rmse`: the metric you optimize
- `baseline_rmse`: the same model on raw features without SCE
- `runtime_seconds`: total runtime for the whole sweep

Each `candidate_result:` line is one backend/preset pair.
Each `top_context_feature:` line is one of the most important winning SCE features for the selected model.

Example extraction:

```powershell
Select-String -Path run.log -Pattern '^(selected_model_type|selected_model_preset|test_rmse|baseline_rmse|runtime_seconds|candidate_result|top_context_feature):' | ForEach-Object { $_.Line }
```

## How To Narrow Or Broaden The Search

Edit the `EXPERIMENT = ExperimentConfig(...)` block in `train.py`.

Example: smaller sweep for more experiments per hour:

```python
EXPERIMENT = ExperimentConfig(
    model_types=("xgboost", "lightgbm"),
    model_type_presets={
        "xgboost": ("default", "boosted"),
        "lightgbm": ("shallow", "default"),
    },
)
```

Example: add CPU-only tree ensembles:

```python
EXPERIMENT = ExperimentConfig(
    model_types=("xgboost", "lightgbm", "catboost", "random_forest", "extra_trees"),
    model_presets=("default",),
)
```

## How To Build A Large Comparison Database

Use the matrix runner when you want broad, reproducible comparison coverage instead of a single evolving branch.

Show the matrix plan first:

```powershell
uv run run_matrix.py --show-plan
```

Run selected comparison families across all configured campaigns:

```powershell
uv run run_matrix.py --comparison context_variants --comparison context_controls --comparison categorical_modes
```

Limit it to particular campaigns if needed:

```powershell
uv run run_matrix.py --campaign melbourne_housing --campaign rental_poland_short
```

Summarize the registry afterward:

```powershell
uv run summarize_registry.py
```

That produces rollups in `results/analysis/` such as:

- `run_leaderboard.csv`
- `best_runs_by_dataset.csv`
- `comparison_summary.csv`
- `candidate_leaderboard.csv`
- `top_context_features.csv`

## Rules During A Campaign

- Keep `prepare.py` fixed.
- Let the agent change only `train.py`.
- Compare runs using `test_rmse` only.
- Keep `results.tsv` untracked.
- Keep the SQLite registry and `results/runs/` artifacts untracked.
- If you want a different dataset, start a new branch and change `prepare.py` before starting a new campaign.

## Stop And Resume

To stop, interrupt the agent.

To resume later:

1. make sure you are still on the experiment branch
2. inspect `results.tsv`
3. inspect `run.log` if the last run crashed
4. inspect the latest rows in the SQLite registry if you want the richer metadata view
5. ask the agent again to read `program.md` and continue the loop

Useful commands:

```powershell
git status --short
Get-Content results.tsv | Select-Object -Last 10
Get-Content run.log | Select-Object -Last 50
uv run summarize_registry.py
```

## Recommended First Run

If you want the safest start:

1. run `uv sync`
2. run `uv run prepare.py`
3. commit the harness state
4. initialize `results.tsv`
5. run one baseline manually
6. start the agent with the prompt above

That is enough to start autonomous SCE experimentation on this repo.