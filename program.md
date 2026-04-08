# autoresearch

This repo now runs autonomous experiments for Statistical Context Engineering (SCE).

## Setup

To set up a new experiment, work with the user to:

1. Agree on a run tag based on today's date, for example `apr8`.
2. Create a fresh branch: `git checkout -b autoresearch/<tag>`.
3. Read the in-scope files:
   - `README.md` for repo context.
   - `prepare.py` for the fixed campaign definition. Treat it as read-only during a run family.
   - `train.py` for the experiment configuration and execution flow. This is the file you modify.
4. Ensure the sibling SCE repo exists at `../sce` and install dependencies with `uv sync`.
5. Verify setup with `uv run prepare.py`.
6. Initialize `results.tsv` with this header row if it does not exist:

```
commit	test_rmse	baseline_rmse	runtime_s	status	description
```

7. Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment is a single SCE run on CPU. One run may evaluate multiple model backends and multiple presets per backend. The script has a fixed soft time budget of 90 seconds and prints the held-out test metric for the best model/preset combination at the end.

Launch each run as:

```bash
uv run train.py
```

## What you CAN do

- Modify `train.py`.
- Change SCE aggregation methods, interaction settings, cleanup rules, categorical grouping mode, model backends, model presets, and model hyperparameters.
- Use any model backend already supported by the local SCE package.

## What you CANNOT do during a run family

- Do not modify `prepare.py` once the campaign has started. It defines the fixed dataset, split, encoding, and evaluation harness.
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
dataset:           rental_poland_short
target_col:        price_PLN_per_night
searched_model_types: xgboost,lightgbm,catboost
requested_model_presets: all
selected_model_type: xgboost
selected_model_preset: shallow
categorical_mode:  manual
context_variant:   sce
test_rmse:         22541.123456
test_r2:           0.712345
baseline_rmse:     27368.987654
baseline_r2:       0.601234
rmse_delta_pct:    17.63
runtime_seconds:   11.7
peak_ram_mb:       428.5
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
a1b2c3d	22541.123456	27368.987654	11.7	keep	baseline xgboost with default SCE config
b2c3d4e	22100.552301	27368.987654	12.4	keep	enable cleanup and lower min_group_size to 3
c3d4e5f	22790.008100	27368.987654	10.9	discard	disable interactions
d4e5f6g	0.000000	0.000000	0.0	crash	switch to unsupported model params
```

Do not commit `results.tsv`.

## Experiment loop

The experiment runs on a dedicated branch such as `autoresearch/apr8`.

Loop forever:

1. Check the current branch and commit.
2. Tune `train.py` with one experimental idea.
3. Commit the change.
4. Run the experiment: `uv run train.py > run.log 2>&1`.
5. Read the result summary with `Select-String`.
6. If the summary is missing, inspect the traceback from `run.log`, attempt a fix if it is simple, otherwise log `crash` and move on.
7. Append the result to `results.tsv`.
8. If `test_rmse` improved, keep the commit.
9. If `test_rmse` is equal or worse, revert to the previous commit.

Timeout policy:

- Runs should usually finish well under 90 seconds.
- If a run is clearly hung or exceeds about 3 minutes total, kill it and treat it as a crash.

Never stop on your own once the loop has started. Keep exploring new SCE configurations, model presets, aggregation subsets, cleanup rules, and categorical grouping strategies until the human interrupts you.