# autoresearch

This repo now runs autonomous experiments for Statistical Context Engineering (SCE), but it should still preserve the core philosophy of the original `karpathy/autoresearch` repo:

- `prepare.py` defines the fixed experiment harness
- `train.py` is the only file the autonomous loop edits
- `program.md` is the rule file the human updates when the research process itself changes

There are extra helper scripts in this fork for registry storage and batch comparisons, but those are infrastructure. They are not the core autoresearch surface.

## Setup

To set up a new experiment, work with the user to:

1. Agree on a run tag based on today's date, for example `apr9`.
2. Create a fresh branch: `git checkout -b autoresearch/<tag>`.
3. Read the in-scope files:
   - `README.md` for repo context.
   - `prepare.py` for the fixed campaign definition. Treat it as read-only during a run family.
   - `train.py` for the experiment configuration and execution flow. This is the file you modify.
   - `program.md` for the rules of the loop.
4. Ensure the sibling SCE repo exists at `../sce` and install dependencies with `uv sync`.
5. Verify setup with `uv run prepare.py`.
6. Initialize `results.tsv` with this header row if it does not exist:

```
commit	test_rmse	baseline_rmse	runtime_s	status	description
```

7. Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Core Autoresearch Rules

The original repo intentionally kept the system small. This fork should keep the same discipline during a run family.

### Core files

- `prepare.py`: fixed harness, read-only during a run family
- `train.py`: the only experiment surface the agent edits
- `program.md`: the human-maintained rule file

### Extra helper files in this fork

These exist for broader analysis and persistence, but they are not part of the default autonomous edit loop:

- `run_matrix.py`
- `summarize_registry.py`
- `experiment_runner.py`
- `experiment_registry.py`
- `experiment_encoding.py`

Do not modify these helper files during a normal run family unless the human explicitly asks to change the research infrastructure itself.

## Experimentation

Each experiment is a single SCE run on CPU. One run may evaluate multiple model backends and multiple presets per backend. The primary command stays simple and mirrors the original autoresearch philosophy:

```bash
uv run train.py
```

## What you CAN do

- Modify `train.py`.
- Change SCE aggregation methods, interaction settings, cleanup rules, categorical grouping mode, model backends, model presets, and model hyperparameters.
- Use any model backend already supported by the local SCE package.

## What you CANNOT do during a run family

- Do not modify `prepare.py` once the campaign has started. It defines the fixed dataset, split, encoding, and evaluation harness.
- Do not modify `run_matrix.py`, `summarize_registry.py`, or the registry helper modules during the autonomous loop unless the human explicitly asks for harness changes.
- Do not change the metric. The primary score is `test_rmse`, lower is better.
- Do not add new dependencies unless the human explicitly asks for a broader repo change.

If you want to switch datasets later, start a new branch and deliberately change `prepare.py` before beginning a new experiment family.

## Goal

Minimize `test_rmse` on the fixed holdout split while keeping the experiment simple and robust.

Secondary metrics are useful for context:

- `baseline_rmse`: the same downstream model on the raw encoded features without SCE.
- `test_r2`: held-out $R^2$.
- `runtime_seconds`: total runtime for the experiment.
- `peak_ram_mb`: peak or current process memory, depending on platform support.

All else equal, prefer simpler changes over fragile ones.

## Output format

At the end of a successful run, `train.py` prints a summary like this:

```
---
run_id:            melbourne_housing-20260409T160136723958-8cd400d0
dataset:           melbourne_housing
target_col:        Price
searched_model_types: xgboost,lightgbm,catboost
requested_model_presets: all
selected_model_type: lightgbm
selected_model_preset: shallow
categorical_mode:  manual
context_variant:   sce
test_rmse:         379266.784882
test_r2:           0.701234
baseline_rmse:     367145.112233
baseline_r2:       0.715678
rmse_delta_pct:    -3.30
runtime_seconds:   30.7
peak_ram_mb:       512.4
```

`test_rmse`, `test_r2`, `baseline_rmse`, and `baseline_r2` correspond to the selected best model/preset combination. Additional `candidate_result:` lines list the full sweep.

To extract the key lines from the log, use:

```powershell
Select-String -Path run.log -Pattern '^(selected_model_type|selected_model_preset|test_rmse|baseline_rmse|runtime_seconds|peak_ram_mb|candidate_result):' | ForEach-Object { $_.Line }
```

## Logging results

Append each experiment to `results.tsv` as tab-separated values.

Columns:

1. short git commit hash
2. `test_rmse`
3. `baseline_rmse`
4. `runtime_seconds`
5. `status`: `keep`, `discard`, or `crash`
6. short description of the change

Example:

```
commit	test_rmse	baseline_rmse	runtime_s	status	description
a1b2c3d	379266.784882	367145.112233	30.7	keep	baseline default SCE all models all presets
b2c3d4e	365900.552301	367145.112233	31.4	keep	disable interactions for melbourne housing
c3d4e5f	384000.008100	367145.112233	28.9	discard	enable cleanup
d4e5f6g	0.000000	0.000000	0.0	crash	unsupported model parameter combination
```

Note: this fork also writes richer metadata to a SQLite registry automatically when `train.py` runs, but `results.tsv` remains the simplest ledger for the autonomous branch loop.

## The experiment loop

The experiment runs on a dedicated branch such as `autoresearch/stat-context-accuracy`.

Loop forever:

1. Check the current branch and commit. Review all commits pushed to the current branch. 
2. Check last decision and based on this remove or keep last change then tune `train.py` with additional experimental idea.
3. Commit the change.
4. Run the experiment: `uv run train.py > run.log 2>&1`.
5. Read the result summary with `Select-String`.
6. If the summary is missing, inspect the traceback from `run.log`, attempt a fix if it is simple, otherwise log `crash` and move on.
7. Append the result to `results.tsv`.
8. Commit with message change descritpion and evaluation results, also decide whether to keep the change, message commit the decision, push the changes.

Timeout policy:

- Runs should usually finish well under the configured time budget.
- If a run is clearly hung or exceeds about 3 minutes total on the default CPU setup, kill it and treat it as a crash.

## Optional Infrastructure Mode

If the human explicitly asks for broader comparisons or for building a large results database, you may use the extra helper scripts:

- `uv run run_matrix.py` for curated comparison sweeps
- `uv run summarize_registry.py` for exported summaries

But this is not the default autoresearch loop. The default loop remains: edit only `train.py`, run `uv run train.py`, keep-or-discard, repeat.

Never stop on your own once the loop has started. Keep exploring new SCE configurations, model presets, aggregation subsets, cleanup rules, and categorical grouping strategies until the human interrupts you.