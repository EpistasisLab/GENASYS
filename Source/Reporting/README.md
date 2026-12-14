# Reporting/

Writes results. Computes nothing.

| Module | Writes |
|---|---|
| `team_logs.py` | `Team_Results/Team_{id}/Eval_{i}/`: `team.txt`, `run_history.log`, `{role}_transcripts.json`, `feature_decisions.json`, `feature_mean_details.csv`, `feature_fold{k}_details.csv`, `Provider_Failures/`. `team_evaluations.csv` is written by `EvaluationRecorder` through `append_team_evaluation`. |
| `generation_summary.py` | Console summary, `generation_summary.csv`, `generation_members.csv`. Each member's origin is `init`, `carried`, `m`, `c`, `cm`, or `r` (a random fallback, which has no parents). Also the run's file names (`RUN_STATUS`, `ARCHIVE_JSON`, `OFFSPRING_ACCOUNTING`, `ACCOUNTING_COLUMNS`) and `append_offspring_accounting` (`offspring_accounting.csv`). The run's file names live here so every reader uses the same ones, and the tests' run audit (`Tests/run_audit.py`) reads a run without importing the EA. |
| `plots.py` | `plot_front`: one generation's Pareto front PNG. |
| `holdout.py` | `holdout_results.json` and the final console summary (only when the run asks for the holdout). |
| `archive_fronts.py` | `archive_fronts.csv`: one row per archive entry, with its lineage, medians and front rank under each objective. Front zero is the frozen front. `write_archive_fronts`, `read_archive_fronts`, `front_zero_ids`, `plot_archive_fronts`. Reads the archive only; scores nothing. Also `python -m Source.Reporting.archive_fronts <run_dir> [--plot --objective_2 usd_cost]`. |
| `run_history.py` | Reads a run folder back into a `RunHistory`. |
| `animations.py` | Per-generation frames and GIFs under `{run_dir}/Visuals/`. |

## Used by

| File | Uses |
|---|---|
| `Evaluation/evaluator.py` | `team_logs`: every `write_*`, `print_evaluation`, `eval_dir`, `attempt_dir`, and `append_team_evaluation` (via `EvaluationRecorder`). |
| `Optimizer/evolver.py` | Each generation: `generation_summary`, `plot_front`, `save_generation_frames`. After the search: `archive_fronts`, and `holdout` if asked. The file names and `append_offspring_accounting` come from `generation_summary`. |
| `runner.py` | `make_run_gifs` after the run. |
| `animations.py` | `run_history` (internal). |

## Depends on

`Evaluation/` result types (`team_logs.py`, `holdout.py`), `Optimizer/objectives.py`,
`Team_Builder/` (`Team`), `Utils/` (`format_duration`).
