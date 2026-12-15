# Optimizer/

The NSGA-II loop that evolves teams. Top of the dependency graph.

| Module | Contents |
|---|---|
| `evolver.py` | `EA`: owns the run (config, task, catalog, user services, factories, topology, archive, `RayBackend`, `EvaluationRecorder`). Runs the generation loop and the holdout stage. Schedules each team's evaluation attempts across Ray workers, pinning each to an Azure resource. It also holds the run's size (`expected_evaluations`, and the `run_size_message` it prints), the fresh-folder check (`check_fresh_run_dir`), and the atomic JSON writes of `run_status.json` and `model_rates.json` (`_write_json`). |
| `backend.py` | `RayBackend` submits attempts to Ray workers. `InlineBackend` runs them in the calling process, for tests. Both offer `submit`, `wait` and `cancel`. |
| `worker.py` | What a Ray worker runs: `RunContext` (sent to each worker once), `run_attempt`, the Ray task `evaluate_remote`, and the per-process tool cache (`build_tools`, `store_dir`). Each worker builds its matcher, retriever and KG once per run, from the recipes. |
| `preflight.py` | Startup checks: `check_factories_cover_topology`, `factories_in_use`, `probe_matcher` / `probe_retriever` / `probe_kg`, and the opt-in live `check_models`. |
| `reproduction.py` | `Reproduction`: offspring by mutation and crossover within the topology and each `param_space`. `propose_offspring` is the one breeding step; `generate_random_team` is the common sampler, also used for random fallbacks. `fill_offspring_batch` fills one batch with configurations new to the run: each slot gets up to `max_variation_proposals` proposals, then up to `max_fallback_draws` random draws; `BatchStats` counts them. The fill is pure: no EA, Ray or credentials. |
| `nsga_tool.py` | `non_dominated_sorting`, `crowding_distance`, `nds_tournament`, `nds_truncate`, `front_indices`. |
| `archive.py` | `Archive` (every evaluated team, `reserve` / `finalize`, `archive.json`). |
| `objectives.py` | Objective names (`OBJECTIVE_USD_COST`, `OBJECTIVE_APWT`), labels, `format_objective_2`. |

`evolver.py` is the only caller of `preflight`, `reproduction`, `nsga_tool`, `archive`,
`backend` and `worker`.

## How a run works (`--gens`)

A complete run evaluates exactly `pop_size x (gens + 1)` distinct team configurations: the initial batch
of `pop_size` random teams, then `gens` offspring batches of `pop_size` each. `gens == 0` is random
search: one batch of random teams and no generations. The run prints this size first
(`run_size_message`), before it loads the task, catalog, models or Ray.

- **Schedule.** `expected_evaluations` gives the run's size. `EA.__init__` takes `gens`, which is
  required, fixes `self.gens` and `self.expected_evaluations`, and rejects a negative `gens`.
  `EA.evolve` takes no generation count.
- **Start.** Every run starts with an empty archive and an empty output folder
  (`check_fresh_run_dir`). This keeps artifacts from earlier incomplete runs separate.
- **Batches.** `EA._breed` fills each batch with `P` configurations the run has not evaluated,
  using `Reproduction.fill_offspring_batch`. Before the batch starts, `variation_order` gives each
  slot its operator (`m` or `c`), and `parent_selection` gives every slot its parents
  (`Reproduction.split_parents` cuts them per slot). A slot keeps that operator and those
  parents for all of its tries; each try redraws only the variation. A slot whose tries all
  repeat a configuration the run already has is drawn at random with the common sampler, up
  to `max_fallback_draws` (`100 * P` when set to `None`), labelled `r` (`RANDOM_FALLBACK`). The slot's
  parents go unused then. A slot that no draw fills leaves the batch short and sets the run's
  reason. `max_variation_proposals` is the number of tries per slot. The runner sets both
  limits in `ea_config`.
- **Evaluation.** The batch goes straight to `EA.evaluation`, whose assert is the uniqueness
  check.
- **Survival.** A team with zero median performance counts once toward the expected count and is
  ineligible as a parent. A zero-generation random search can complete with an empty front if
  all its teams fail.
- **Files.** `run_status.json` is written at the start, after every generation, and at the end. It
  holds `expected_evaluations`, `gens`, the scoring seed, and the cost objective.
  `complete` is true only when the run finished with
  `expected_evaluations` distinct configurations and no reason. `offspring_accounting.csv` has one
  row per generation. The initial batch is generation -1 and records random duplicate redraws
  in `initial_dups`. At the end of search, `archive_fronts.csv` records front ranks for the
  entire archive.
  `model_rates.json` holds the rates each model is charged at, written before the first team runs.

## Used by

| Name | File | Use |
|---|---|---|
| `EA` | `runner.py` | Builds and runs it; `--check_models` calls `EA.check_models`. |
| Objective names | `runner.py` | Set `objective_2` in `ea_config`. |
| Objective names, labels, `format_objective_2` | `Reporting/` (all modules except `team_logs.py`, which takes only `PERFORMANCE_LABEL`) | Column names, axis labels, number formatting. |

`objectives.py` imports nothing, so `Reporting/` and `runner.py` can use it without
importing the EA.

## Depends on

Every other package.
