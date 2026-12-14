"""The evolutionary algorithm (``EA``) that evolves agent teams with NSGA-II.

The two objectives are:
  1. Median CV ROC-AUC on the dev split (to be maximized)
  2. The team's cost (to be minimized), whichever objective_2 names: USD (each agent priced
     at its model's usd rates) for "usd_cost", or APWT (each agent's tokens weighted by its
     model's apwt rates) for "apwt".

Variation operators (``reproduction.py``):
  1. Mutation: randomly alter an agent's parameters, or the team's roster
  2. Crossover: swap entire agents between two parents to create an offspring team

A run evaluates ``pop_size * (gens + 1)`` distinct team configurations (its size is printed when
it starts), starting from an empty archive. Each generation's offspring batch is filled with configurations the run has
not evaluated (``reproduction.py``). Each slot's operator and parents are drawn before the batch
starts; the slot retries variation on those parents, and takes a random draw only when every try
repeats a configuration. Every configuration the run evaluates is therefore new. The schedule and the
files that record it are named in ``generation_summary.py`` and checked by the tests' run audit
(``Tests/run_audit.py``).

The startup checks are in ``preflight.py``.
"""

import numpy as np
import pandas as pd
import ray
from typeguard import typechecked
import os
import sys
from typing import Callable, List, Tuple, Dict, Any, Optional
import time
import json
import uuid
import numpy.typing as npt

from ..Models.chat_model import check_param_names
from ..Agents.Tools.tool_resources import ToolResources
from ..Factories.base_factory import AgentFactory
from ..Factories.factory_set import split_factories
from ..Team_Builder.topology import build_topology_rules
from ..Models.model_config import ModelConfig
from ..Team_Builder.team import RANDOM_FALLBACK, Team
from .reproduction import BatchStats, Reproduction
from .archive import Archive
from ..Models.credentials import require_credentials
from ..Models.resources import ResourceAllocator, detect_resource_count
from ..Utils.log import warn
from ..Task.task import Task
from ..Task.data_split import describe_split, write_split_manifest
from ..Evaluation.evaluator import EvaluationRecorder, ProviderAbort
from ..Evaluation.result import EvalResult
from ..Evaluation.scoring import assert_enough_per_class, score_holdout
from ..Knowledge.catalog import assert_catalog_matches, load_catalog
from ..Knowledge.features import build_feature_frame
from ..Knowledge.knowledge_graph import KnowledgeGraph
from ..Knowledge.retriever import Retriever
from ..Knowledge.semantic_matcher import SemanticMatcher
from ..Team_Builder.graph import ModelBuilder, TeamGraphBuilder
from .objectives import OBJECTIVE_USD_COST, VALID_OBJECTIVES
from . import nsga_tool, preflight
from .backend import RayBackend
from .worker import RunContext, build_tools, store_dir
from ..Reporting.animations import ALL_FRONT_DIR, VISUALS_DIR, save_generation_frames
from ..Reporting.generation_summary import (ARCHIVE_JSON, MODEL_RATES, OFFSPRING_ACCOUNTING,
                                            RUN_STATUS, GenerationMember, GenerationSummary,
                                            Quartiles, append_generation_members,
                                            append_generation_summary,
                                            append_offspring_accounting,
                                            print_generation_summary)
from ..Reporting.holdout import (HOLDOUT_RESULTS, HoldoutResult, print_holdout_summary,
                                 write_holdout_results)
from ..Reporting.archive_fronts import (ALL_FRONT_TITLE, ARCHIVE_FRONTS, front_zero_ids,
                                       plot_archive_fronts, read_archive_fronts,
                                       write_archive_fronts)


@typechecked
class EA:
    def __init__(self,
                 seed: int,
                 scoring_seed: int,
                 pop_size: int,
                 gens: int,
                 factories: List[AgentFactory],
                 task_name: str,
                 target_column: str,
                 mut_parameters_cnt: int,
                 crossover_prob: float,
                 prob_mut_blueprint: float,
                 prob_mut_parameters: float,
                 prob_mut_topology: float,
                 cores: int,
                 eval_cnt: int,
                 csv_path: str,
                 catalog_path: str,
                 make_matcher: Callable[[], SemanticMatcher],
                 make_retriever: Optional[Callable[[str], Retriever]],
                 make_kg: Optional[Callable[[], KnowledgeGraph]],
                 save_directory: str,
                 holdout_fraction: float,
                 split_seed: int,
                 cv_folds: int,
                 model_config_path: str,
                 objective_2: str,
                 topology_rules: Dict[str, Any],
                 base_url: Optional[str] = None,
                 num_ctx: Optional[int] = None,
                 azure_deployment: Optional[str] = None,
                 api_version: Optional[str] = None,
                 build_model: Optional[ModelBuilder] = None,
                 stagger_seconds: float = 5.0,
                 max_variation_proposals: int = 100,
                 max_fallback_draws: Optional[int] = None) -> None:
        """
        Main class for the evolutionary algorithm.

        Parameters:

        seed: int
            Seed of the search: the EA's random number generator (parent selection,
            variation, survivor ties). Nothing that scores a team uses it.
        scoring_seed: int
            Seed of the scoring: the CV fold assignment and XGBoost's random state, for
            every team and every run. Kept apart from ``seed`` so that every arm and run
            scores on the same folds while each run searches with its own seed.
        pop_size: int
            Population size.
        gens: int
            Offspring generations after the initial batch of ``pop_size`` random teams. The run
            evaluates ``pop_size * (gens + 1)`` distinct configurations, printed at the start;
            ``gens == 0`` is random search. The run starts with an empty archive, and every
            offspring batch is filled with configurations it has not evaluated before
            (reproduction.py).
        max_variation_proposals: int
            Maximum variation proposals per offspring slot, counting the first, before the slot
            falls back to a random draw.
        max_fallback_draws: Optional[int]
            Maximum number of random draws per slot after variation gives up. None means ``100 * pop_size``.
        factories: List[AgentFactory]
            Every agent factory this run can field: at most one SupervisorFactory
            (leads teams with workers), at most one SingleAgentFactory (fills the
            Supervisor slot on a team with no workers), and one factory per worker
            role. The worker factories' role names are the roles teams are bred
            from, and each factory carries its role's prompts and data paths. Which
            of the two Supervisor-slot factories is required follows from
            topology_rules.
        topology_rules: Optional[Dict[str, Any]]
            required_workers / available_workers / restricted_teams; see
            ``Team_Builder.topology``. Name roles by a factory's ``role_name``.
        task_name: str
            Name of the task to evolve pipelines for.
        target_column: str
            Name of the target column in the dataset.
        mut_parameters_cnt: int
            Number of parameters to swap when an agent draws the "mutate
            parameters" outcome (clamped per model to what it exposes).
        prob_mut_topology: float
            Probability of a topology-level mutation, which adds or removes
            exactly one teammate (skipped if neither is possible).
        crossover_prob: float
            Probability that an offspring is produced by crossover; otherwise it
            is produced by mutation. A crossover child is then mutated with
            probability 1 - crossover_prob, so raising it also means fewer
            crossover children are mutated. 0.5 gives an even split.
        prob_mut_blueprint: float
            Per-agent probability of the "generate a whole new blueprint"
            mutation outcome (new model + fresh parameter set).
        prob_mut_parameters: float
            Per-agent probability of the "mutate mut_parameters_cnt parameters"
            outcome. prob_mut_blueprint + prob_mut_parameters must be <= 1; the
            remainder is the probability of keeping the agent unchanged.
        cores: int
            Number of Ray worker processes, and the most evaluation attempts in flight
            at once. ``cores=1`` evaluates one attempt at a time.
        csv_path: str
            Path to the cohort CSV. Read and split into dev / holdout once, here.
        catalog_path: str
            The feature catalog (``catalog.json``) the agents stage features from and
            the Evaluator encodes them with. Checked against the cohort here.
        make_matcher: Callable[[], SemanticMatcher]
            Builds the matcher behind the ``Semantic_Matcher`` tool, with no arguments.
            Must be built on ``catalog_path``; probed once here. Every worker process
            builds its own (``worker.py``), so pass a recipe, not a live object.
        make_retriever: Optional[Callable[[str], Retriever]]
            Builds the literature retriever behind the ``retrieve_context`` tool. Called
            with a folder the process may copy the store into. Required when a role in
            use retrieves (RAG, single agent); probed once here.
        make_kg: Optional[Callable[[], KnowledgeGraph]]
            Builds the biomedical graph and its node -> feature mapping, behind the
            ``kg_*`` tools, with no arguments. Required when a role in use searches it
            (KG, single agent); its mapped features must be in ``catalog_path``; probed
            once here.
        save_directory: str
            Directory to save results to.
        num_ctx: Optional[int]
            Ollama context window. Bounds prompt + completion together, so it must
            exceed the rendered system prompt plus the model's ``max_tokens`` knob. Ollama's own
            default is 4096, which silently truncates the supervisor prompt.
        holdout_fraction: float
            Proportion of the dataset reserved as the final test set. Split off
            before anything else runs and withheld from the agents for the whole
            search; scored once, at the end, on the Pareto front.
        split_seed: int
            Seed for the dev/holdout split. Deliberately separate from ``seed`` so
            that re-running the search with a different evolutionary seed still
            holds out the same patients and the two runs stay comparable.
        model_config_path: Optional[str]
            Path to the model_config.json describing each model's provider,
            capabilities and rates (a usd and an apwt block per model). Required: a missing file
            fails rather than pricing every model at zero.
        objective_2: str
            What NSGA-II minimizes alongside performance: "usd_cost" (each agent
            priced at its own model's usd rates) or "apwt" (each agent's tokens weighted
            by its model's apwt rates). See ``objectives.py``. Required: the two produce
            different fronts.
        azure_deployment: Optional[str]
            Default Azure deployment name for models with no config entry.
        api_version: Optional[str]
            Default Azure API version for models with no config entry.
        cv_folds: int
            Stratified folds used to score each pipeline within the dev split.
        build_model: Optional[ModelBuilder]
            Builds each agent's chat model from its blueprint; ``build_chat_model``
            by default. Replaced in tests; a replacement must pickle, as it is sent to
            the workers.
        stagger_seconds: float
            Minimum gap between launching one evaluation attempt and the next, so the
            teams do not all start their LLM calls at once and exhaust the provider's
            per-minute token limit.

        """
        assert 0 < pop_size, f"Population size must be greater than 0: {pop_size}."
        assert 0 < cores, f"Number of cores must be greater than 0: {cores}."
        assert os.path.isdir(save_directory), f"Save directory does not exist: {save_directory}."
        assert len(task_name) > 0, f"Task name cannot be empty: {task_name}."
        assert len(target_column) > 0, f"Target column cannot be empty: {target_column}."
        assert eval_cnt > 0, f"Number of evaluations must be greater than 0: {eval_cnt}."
        assert 0.0 < holdout_fraction < 1.0, f"Holdout fraction must be strictly between 0 and 1: {holdout_fraction}."
        assert cv_folds >= 2, f"Cross-validation needs at least 2 folds: {cv_folds}."
        assert stagger_seconds >= 0.0, f"stagger_seconds must be non-negative: {stagger_seconds}."
        assert max_variation_proposals >= 1, (
            f"max_variation_proposals must be at least 1: {max_variation_proposals}.")
        assert max_fallback_draws is None or max_fallback_draws >= 0, (
            f"max_fallback_draws cannot be negative: {max_fallback_draws}.")

        # The run's size comes first: the task, catalog, models and Ray are all set up after
        # it, so a user can cancel before anything is spent.
        assert gens >= 0, f"--gens cannot be negative: {gens}."
        self.expected_evaluations = pop_size * (gens + 1)
        print(self.run_size_message(pop_size, gens, eval_cnt), flush=True)

        self.seed = seed
        self.scoring_seed = scoring_seed
        self.pop_size = pop_size
        self.cores = cores
        self.save_directory = save_directory
        self.task_name = task_name
        self.target_column = target_column
        self.holdout_fraction = holdout_fraction
        self.split_seed = split_seed
        self.cv_folds = cv_folds
        self.stagger_seconds = float(stagger_seconds)

        # The task is built once and shared by every later reader, so the CSV is
        # read and split a single time. A missing file or target column fails
        # here, before any model is called.
        self.task = Task(task_name=task_name, csv_path=csv_path,
                         target_column=target_column,
                         holdout_fraction=holdout_fraction, split_seed=split_seed)
        # Every team is scored with cv_folds-fold stratified CV on the dev split, so
        # a dev split too small for that fails now rather than at the first score.
        assert_enough_per_class(self.task.get_dataframe()[target_column].to_numpy(),
                                cv_folds)
        # Every catalog feature must be encodable from the cohort (dev and holdout), so a
        # catalog built from other data fails now, not when a team commits a feature.
        self.catalog = load_catalog(catalog_path)
        assert_catalog_matches(self.catalog, pd.concat([self.task.get_dataframe(),
                                                        self.task.get_holdout_dataframe()]))
        # Everything this run writes goes under {save_directory}/runs/{task_name}.
        self.run_dir = os.path.join(save_directory, "runs", task_name)
        # The run must start from nothing, in a folder no earlier run used. Checked before any
        # model is set up.
        self.check_fresh_run_dir(self.run_dir)
        # The generations after the initial batch. Fixed for the run, so evolve() takes none.
        self.gens: int = gens
        # Digits generation numbers are zero-padded to in the GIF frame names, so the files sort
        # in generation order. Random search has no generations, so one digit does.
        self.gen_width: int = len(str(max(self.gens - 1, 0)))
        self.max_variation_proposals = int(max_variation_proposals)
        self.max_fallback_draws = (int(max_fallback_draws) if max_fallback_draws is not None
                                   else 100 * pop_size)
        # Why the run is not complete (an unfillable slot), None while nothing has gone wrong.
        self.run_reason: Optional[str] = None
        # The run's tools, built here for the probes and for check_models. Each worker
        # process builds its own from the same recipes (worker.py).
        matcher, retriever, kg = build_tools(make_matcher, make_retriever, make_kg,
                                             store_dir(self.run_dir, "driver"))
        # The statistics tools analyse the dev split only, the rows the CV folds come from.
        # Checked before the probes, so a tool of the wrong type fails as such.
        resources = ToolResources(catalog=self.catalog, matcher=matcher,
                                  dataset=self.task.get_dataframe(),
                                  target_column=target_column, retriever=retriever, kg=kg)
        preflight.probe_matcher(matcher, self.catalog, catalog_path)

        # remote Ollama server settings (Ollama agent runtime, wired when agents.py lands)
        self.base_url = base_url
        self.num_ctx = num_ctx
        # The run's model table: provider, per-model param_space, and pricing.
        # Constructed here and held for the run -- there is no process-wide
        # singleton -- so Reproduction below can read the model pool out of it.
        # NOTE: base_url / num_ctx configure the Ollama *agent* runtime, which lives
        # in agents.py and is not yet refactored into Source/; wire that here when it
        # lands. They are already stored on self above.
        self.model_config = ModelConfig(model_config_path,
                                        azure_deployment=azure_deployment,
                                        api_version=api_version)
        # Objective 2 is dollars or tokens; the EA owns this choice, not the config.
        self.objective_2 = str(objective_2)
        if self.objective_2 not in VALID_OBJECTIVES:
            raise ValueError(
                f"objective_2 must be one of {VALID_OBJECTIVES}, got '{self.objective_2}'")
        # With every rate of the run's objective at zero, objective 2 is constant 0.0 and
        # NSGA-II collapses to single-objective.
        if self.model_config.all_rates_zero(self.objective_2):
            warn(f"objective_2 is '{self.objective_2}' but every model in the model pool has "
                 f"zero rates for it. Objective 2 will be constant 0.0 and NSGA-II collapses "
                 f"to single-objective. Fill in those rates in model_config.json.")
        # Offline, before anything is spent: every param_space knob must be one its
        # model's client recognizes. Whether the API accepts the values is check_models.
        check_param_names(self.model_config)
        self.eval_cnt = eval_cnt

        self.recursion_limit = self.model_config.recursion_limit
        self.model_call_limit = self.model_config.model_call_limit
        # The factories decide which roles exist; topology_rules decides which
        # teams of them are allowed. Checked together, so a run never breeds a
        # team it cannot build.
        self.factories = split_factories(factories)
        self.topology = build_topology_rules(topology_rules, self.factories.workers)
        preflight.check_factories_cover_topology(self.factories, self.topology)

        # Reproduction draws models and parameter values from the model config and
        # compositions from the topology; it is the only place teams are made.
        self.reproduction = Reproduction(topology=self.topology,
                                         model_config=self.model_config,
                                         crossover_prob=crossover_prob,
                                         prob_mut_blueprint=prob_mut_blueprint,
                                         prob_mut_parameters=prob_mut_parameters,
                                         mut_parameters_cnt=mut_parameters_cnt,
                                         prob_mut_topology=prob_mut_topology)

        # rng to be used for all random operations within the evolver to ensure reproducibility
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # the population of pipelines to be evolved
        self.population: List[Team] = []

        # The archive of every genome evaluated this run. It hands each new team a sequential
        # integer id (which is what offspring lineage is recorded against) and stores the full
        # evaluation record. Every team is evaluated once, so nothing is evaluated twice.
        self.archive: Archive = Archive(recursion_limit=self.recursion_limit,
                                        model_call_limit=self.model_call_limit)

        # current generation index (-1 = initial population, 0 = first round of
        # selection and offspring); used to namespace per-run history files.
        self.current_gen: int = -1

        # Filled by self.evaluation() so the caller can report timings without
        # threading them back through the return value: the whole call's wall
        # time, and each evaluated team's time across its eval_cnt evaluations.
        self.last_eval_seconds: float = 0.0
        self.last_team_seconds: List[float] = []
        # Filled by evaluation: the most attempts in flight at once during the last batch.
        self.last_peak_in_flight: int = 0

        self._set_run_paths()

        # Azure resources (R1_.., R2_.. in the env) to spread evaluations across;
        # a gap in the numbering raises. ModelConfig above has already loaded .env.
        # Each in-flight evaluation is pinned to one of them (see evaluation), so no
        # (resource, model) deployment is shared.
        self.n_resources = detect_resource_count()
        print(f"Resource pool: {self.n_resources} Azure resource(s)"
              + (f" (R1..R{self.n_resources})" if self.n_resources else ""), flush=True)

        # Fail on a missing API key here. Only the providers the model pool can actually
        # reach are checked, so an unused provider in the config never blocks a local run.
        require_credentials(self.model_config.providers_in_use(
            self.reproduction.model_pool))

        # Only factories some allowed team is built from are checked, so an unused role
        # never blocks a run.
        in_use = preflight.factories_in_use(self.factories, self.topology)
        preflight.probe_retriever(retriever, self.catalog, in_use)
        preflight.probe_kg(kg, self.catalog, in_use)
        # Fail fast if a role's external service is unreachable.
        for factory in in_use:
            factory.preflight()

        # Built once, for check_models: each worker builds its own tools (worker.py).
        build_graph = TeamGraphBuilder(self.factories, resources, self.task,
                                       self.model_config, resource=1,
                                       build_model=build_model)
        # The same builder the teams use, for check_models.
        self.build_model: ModelBuilder = build_graph.build_model
        # The run's record of every evaluation: the CSV, and the provider-abort count (too
        # many evaluations in a row lost to the provider raise ProviderAbort).
        self.recorder = EvaluationRecorder(
            self.run_dir, abort_after=self.model_config.abort_after_consecutive_infra_failures)
        # Ray runs the evaluation attempts, one per CPU of its worker processes. It starts
        # here, after ModelConfig has loaded .env, so the workers inherit the credentials.
        # The workers import this run's modules from the driver's own import path. The
        # dashboard is served while the run lasts; Ray prints its URL here.
        ray.init(num_cpus=cores, ignore_reinit_error=True, include_dashboard=True,
                 runtime_env={"env_vars": {"PYTHONPATH": os.pathsep.join(sys.path)}})
        self.run_context = RunContext(
            run_key=uuid.uuid4().hex, run_dir=self.run_dir, task=self.task,
            catalog=self.catalog, factories=self.factories, model_config=self.model_config,
            cv_folds=cv_folds, scoring_seed=scoring_seed, make_matcher=make_matcher,
            make_retriever=make_retriever, make_kg=make_kg, build_model=build_model)
        self.backend = RayBackend(self.run_context)
        print(flush=True)

    def _set_run_paths(self) -> None:
        """Every file this run writes, under ``self.run_dir``. Set once by __init__."""
        # Every plot, GIF and the generation CSV go under the run folder; the plots
        # and GIFs under its Visuals/ folder.
        self.front_png_dir = os.path.join(self.run_dir, VISUALS_DIR, ALL_FRONT_DIR)
        self.generation_csv = os.path.join(self.run_dir, "generation_summary.csv")
        # Each generation's candidates by archive id: origin, parents, front, outcome.
        self.members_csv = os.path.join(self.run_dir, "generation_members.csv")
        # Every genome evaluated so far, rewritten after each generation.
        self.archive_path = os.path.join(self.run_dir, ARCHIVE_JSON)
        # The rates each model is charged at, written once when the run starts.
        self.model_rates_path = os.path.join(self.run_dir, MODEL_RATES)
        # Front zero of the whole archive, scored on the holdout, written once at the end.
        self.holdout_path = os.path.join(self.run_dir, HOLDOUT_RESULTS)
        # The run's status, written when it starts and as it goes.
        self.run_status_path = os.path.join(self.run_dir, RUN_STATUS)
        # One row per generation: the batch's counts.
        self.accounting_path = os.path.join(self.run_dir, OFFSPRING_ACCOUNTING)
        # Every archive entry with its front rank under each objective (archive_fronts.py).
        # Front zero of it is the run's frozen front, which the holdout scores.
        self.archive_fronts_path = os.path.join(self.run_dir, ARCHIVE_FRONTS)

    def check_models(self, models: List[str]) -> None:
        """The live hello-world check of ``models`` (``preflight.check_models``), with the
        builder the teams use. Run before ``evolve`` (runner.py ``--check_models``)."""
        preflight.check_models(models, self.model_config, self.build_model)

    def log_data_split(self) -> None:
        """Announce the dev/holdout split and write its manifest.

        Called once, before the first team runs, so the run log opens with the row
        counts and class balance on each side. The manifest lists the holdout row indices.
        """
        dev, holdout = self.task.get_dataframe(), self.task.get_holdout_dataframe()
        print(f"\n{'=' * 80}", flush=True)
        print(f"  DATA SPLIT (seed {self.split_seed}, "
              f"holdout {self.holdout_fraction:.0%})", flush=True)
        print(f"  {describe_split(dev, holdout, self.target_column)}", flush=True)
        print(f"  team scores are {self.cv_folds}-fold cross-validated within "
              f"the dev split", flush=True)
        os.makedirs(self.run_dir, exist_ok=True)
        path = write_split_manifest(
            out_dir=self.run_dir, dev=dev, holdout=holdout,
            target_column=self.target_column, holdout_fraction=self.holdout_fraction,
            seed=self.split_seed, csv_path=self.task.csv_path)
        print(f"  split manifest      : {path}", flush=True)
        print(f"{'=' * 80}\n", flush=True)

    def log_model_rates(self) -> None:
        """Write the rates each model is charged at to ``model_rates.json``.

        Called once, at the start of ``evolve``, so a run's costs can be re-derived from its
        folder even after litellm's price table has changed. Written through a temporary file,
        then renamed, so a crash mid-write leaves no truncated file. Not caught: a run that
        cannot record its rates does not start.
        """
        self._write_json(self.model_rates_path, self.model_config.rates_manifest())
        print(f"  model rates         : {self.model_rates_path}", flush=True)

    # -------------------------------- evolver -----------------------------------------

    def evolve(self, run_holdout: bool = False) -> None:
        """
        Evolve the population of teams for the ``gens`` generations the run was given.

        NSGA-II algorithm, with every offspring batch filled with configurations the run has
        not evaluated (reproduction.py):
            1. Initialize and evaluate the population (generation -1).
            2. For generations 0 .. gens-1 (``self.gens``, from ``--gens``):
                a. Draw each slot's operator and parents once, then fill the offspring batch:
                   ``pop_size`` configurations new to the run. A slot retries variation on its
                   own parents; a slot whose tries all repeat a configuration takes a random draw.
                b. Evaluate the offspring. Each is new by construction.
                c. Record the batch's counts in offspring_accounting.csv.
                d. Select survivors from the current population and offspring.
                e. Save the archive.
                f. Report the generation (members rows, GIF frames, summary), then rewrite
                   run_status.json.
            3. Write ``archive_fronts.csv``: one row per archive entry, with its front rank under
               each objective. Its front zero is the run's frozen front. Then plot every team the
               run evaluated (``all_front.png``) from that file.
            4. Score front zero of the whole archive on the holdout, only if ``run_holdout``.
               Otherwise that front is scored offline from ``archive_fronts.csv``.

        ``run_status.json`` is written as incomplete when the run starts and again as it
        goes, and at the end says whether the run completed. An exception is recorded in it
        before it propagates.

        Args:
            run_holdout: Score the holdout once the search is over. Off by default, so the
                holdout is only touched by a run that asks for it.
        """
        # step 0: split the data before running, and record it, with the rates the models are
        # charged at.
        self.log_data_split()
        self.log_model_rates()

        # The run is recorded as incomplete from its start, so a run that stops early is
        # recognizable from its folder alone.
        self.run_reason = None
        self._write_run_status(complete=False)

        try:
            self._search()
            # step 4: the search is over, so the holdout is finally used, once. Off unless asked.
            if run_holdout:
                self.holdout_evaluation()
            else:
                print("Holdout scoring skipped (run_holdout=False); score archive_fronts.csv "
                      "offline.", flush=True)
        except BaseException as exc:
            # The status must still say why the run did not finish. Best effort: a failed
            # write must not hide the error that stopped the run.
            self.run_reason = "; ".join(r for r in (self.run_reason, repr(exc)) if r)
            try:
                self._write_run_status(complete=False)
            except Exception as status_exc:
                print(f"[reporting] run_status.json failed: {status_exc!r}", flush=True)
            raise

        self._write_run_status(complete=self._is_complete())
        return

    def _search(self) -> None:
        """The population's initialization and the generation loop, then the archive's front.
        Holdout scoring is left to evolve()."""
        # step 1: initialize the population. It saves the archive before the check
        # below, so a run whose initial teams all failed still keeps what it paid for.
        self.initialize_population()
        assert self.population, (
            "Every initial team failed; there is nothing to evolve. Check the evaluation "
            "logs before rerunning.")

        # step 2: evolve for self.gens generations (0 .. gens-1)
        print(f"Starting evolution for {self.gens} generations...", flush=True)
        for gen in range(self.gens):
            # Generation -1 is the initial population; generation 0 is the first
            # round of offspring.
            self.current_gen = gen
            print(f"Generation {gen} ({gen + 1}/{self.gens})", flush=True)
            gen_start = time.time()

            # steps 2a and 2b: draw the slots' operators and parents, fill the batch with new
            # configurations, then evaluate it. Every offspring is new by construction, and
            # evaluation asserts it.
            offspring, stats, stage_times = self._breed(gen)
            self.evaluation(offspring)
            # step 2c: record the batch's counts in offspring_accounting.csv.
            append_offspring_accounting(self.accounting_path, gen, stats,
                                        evaluated=len(offspring),
                                        failed=self._count_failed(offspring))

            # Every candidate this generation, failures included, before truncation.
            candidates = self.population + offspring

            # step 2d: select survivors from the population and the offspring that
            # scored. The population is carried forward already viable.
            time_start = time.time()
            self.population = self.survival_selection(
                self.population + self.exclude_failed_teams(offspring))
            stage_times["survival"] = time.time() - time_start

            # step 2e: save the archive, so a crash loses at most this generation. Saved
            # before the report, so every id in the members rows is in archive.json.
            self.save_archive()

            # step 2f: report the generation (members rows, GIF frames, summary)
            self.report_generation(generation=gen,
                                   gen_seconds=time.time() - gen_start,
                                   stage_times=stage_times,
                                   candidates=candidates)
            self._write_run_status(complete=False)

        # step 3: the archive's rows, with each team's front rank under each objective, are
        # written before anything is scored. The whole-archive plot is drawn from those rows.
        self._write_archive_fronts()
        self._save_archive_front()

    def _breed(self, gen: int) -> Tuple[List[Team], BatchStats, Dict[str, float]]:
        """Steps 2a and 2b: the next batch of ``pop_size`` offspring, each a configuration this
        run has not evaluated (reproduction.py).

        The operator and parents of every slot are drawn once, before the batch starts: one
        operator per slot, then the parents for all slots, in slot order. A slot keeps its
        operator and parents for every variation try, so a try that repeats a configuration is
        retried on the same parents, and only the variation is redrawn. A slot that variation
        cannot fill is drawn at random with the common sampler, labelled ``RANDOM_FALLBACK``; its
        pre-drawn parents go unused. The batch is always aimed at ``pop_size``, even when failures
        have shrunk the population. If a slot stays empty, the run's reason is recorded and the
        batch goes on short.
        """
        population_ids = [self.archive.get_id(team) for team in self.population]

        # Step 2a: every slot's operator and parents, drawn before any try. Parent ids come back
        # in slot order and are cut into one list per slot.
        time_start = time.time()
        order, parent_cnt = self.reproduction.variation_order(self.rng, self.pop_size)
        parent_ids = self.parent_selection(parent_cnt)
        slot_parents = self.reproduction.split_parents(order, parent_ids)
        assert len(slot_parents) == self.pop_size, (
            f"{len(slot_parents)} slots were drawn for a batch of {self.pop_size}.")
        parent_seconds = time.time() - time_start

        def vary(slot: int) -> Team:
            # One try for ``slot``: its operator and parents are fixed, only the variation is redrawn.
            return self.reproduction.propose_offspring(
                rng=self.rng, population=self.population, population_ids=population_ids,
                parent_ids=slot_parents[slot], op=order[slot], generation=gen)

        def draw_random() -> Team:
            return self.reproduction.generate_random_team(
                rng=self.rng, generation=gen, variation=RANDOM_FALLBACK)

        # Every archived configuration counts as seen: the population, and everything this run
        # evaluated before, including members that have since been cut.
        population_keys = {self.archive.key(team) for team in self.population}
        archive_keys = {record.key for record in self.archive.records()}

        # Step 2b's input: fill the batch slot by slot (reproduction.py).
        time_start = time.time()
        offspring, stats = self.reproduction.fill_offspring_batch(
            batch_size=self.pop_size, vary=vary, draw_random=draw_random,
            key=self.archive.key, population_keys=population_keys, archive_keys=archive_keys,
            max_variation_proposals=self.max_variation_proposals,
            max_fallback_draws=self.max_fallback_draws)
        offspring_seconds = time.time() - time_start

        if stats.unfilled_slots:
            self._note_reason(
                f"gen {gen}: {stats.unfilled_slots} slots unfilled after "
                f"{self.max_variation_proposals} proposals and {self.max_fallback_draws} "
                f"fallback draws")
        return offspring, stats, {"parent selection": parent_seconds,
                                  "offspring": offspring_seconds}

    def _note_reason(self, reason: str) -> None:
        """Add ``reason`` to the run's reason, which run_status.json records as incomplete."""
        print(f"  [run] {reason}", flush=True)
        self.run_reason = "; ".join(r for r in (self.run_reason, reason) if r)

    def _count_failed(self, teams: List[Team]) -> int:
        """How many of ``teams`` failed: median performance 0, as in viable_positions."""
        return len(teams) - len(self.viable_positions(teams))

    def _n_distinct_evaluated(self) -> int:
        """Distinct team configurations this run has evaluated (archive entries with a record)."""
        return sum(1 for record in self.archive.records() if record.is_evaluated())

    def _is_complete(self) -> bool:
        """Whether the run reached its end with nothing unfilled and exactly
        ``expected_evaluations`` distinct configurations evaluated."""
        return (self.run_reason is None
                and self._n_distinct_evaluated() == self.expected_evaluations)

    def _write_run_status(self, complete: bool) -> None:
        """Write run_status.json with this run's settings, its distinct evaluations so far, and
        the status. Raises if it cannot be written: a run that cannot record its status should
        say so rather than run on."""
        self._write_json(self.run_status_path, {
            "seed": self.seed,
            "scoring_seed": self.scoring_seed,
            "split_seed": self.split_seed,
            "pop_size": self.pop_size,
            "expected_evaluations": self.expected_evaluations,
            "gens": self.gens,
            "eval_cnt": self.eval_cnt,
            "max_variation_proposals": self.max_variation_proposals,
            "max_fallback_draws": self.max_fallback_draws,
            "complete": bool(complete),
            "reason": self.run_reason,
            "n_distinct_evaluated": self._n_distinct_evaluated(),
        })

    def _write_archive_fronts(self) -> None:
        """Write ``archive_fronts.csv``: one row per archive entry, with its lineage, medians and
        front rank under each objective (archive_fronts.py). Its front zero is the run's frozen
        front. Not caught: the holdout and the offline scoring both read this file, so a run
        without it has nothing to score."""
        path = write_archive_fronts(self.run_dir)
        front = front_zero_ids(read_archive_fronts(path), self.objective_2)
        print(f"  Saved archive fronts to {path}: front zero under {self.objective_2} has "
              f"{len(front)} teams.", flush=True)

    def initialize_population(self) -> None:
        """
        Function to initialize the population of pipelines for self.population.
        Size of self.population must be self.pop_size.
        """

        print(f"Initializing population...", flush=True)
        start_time = time.time()

        # Fill the population with distinct random teams
        max_attempts = 100 * self.pop_size
        seen_keys = set()
        attempts = 0
        while len(self.population) < self.pop_size and attempts < max_attempts:
            attempts += 1
            # Initial-population teams have no parents and belong to generation -1;
            # generation 0 is the first round of selection and offspring.
            team = self.reproduction.generate_random_team(rng=self.rng, generation=-1)
            key = self.archive.key(team)
            if key not in seen_keys:
                seen_keys.add(key)
                self.population.append(team)
        assert len(self.population) == self.pop_size, (
            f"Found only {len(self.population)} distinct teams in {max_attempts} attempts; "
            f"pop_size is {self.pop_size}. Lower pop_size or widen the param_space/topology.")
        if attempts > self.pop_size:
            print(f"  Drew {attempts} random teams to get {self.pop_size} distinct ones.", flush=True)

        # evaluate the initialized population. Every team is new: the archive is empty.
        full_population = self.population
        self.evaluation(full_population)
        # The initial batch's row of the accounting: nothing was proposed, so only what was
        # evaluated and how many of those failed is filled in.
        append_offspring_accounting(self.accounting_path, -1, BatchStats(),
                                    evaluated=len(full_population),
                                    failed=self._count_failed(full_population))

        # Only pipelines not failed are carried forward
        self.population = self.exclude_failed_teams(full_population)

        print(f"Population initialized and evaluated in {time.time() - start_time:.2f} seconds.", flush=True)

        # Saved before the report, so every id in the members rows is in archive.json.
        self.save_archive()

        # Generation -1 is the initial population
        self.report_generation(generation=-1, gen_seconds=time.time() - start_time,
                               stage_times={}, candidates=full_population)
        return

    def holdout_evaluation(self) -> List[HoldoutResult]:
        """Score front zero of the whole archive on the holdout, once, after evolution.

        The teams are the front-zero rows of ``archive_fronts.csv`` under this run's objective,
        each scored from its archive record, not from the final population: a team that
        survival selection cut is still on the archive's front, and it is scored.

        No LLM is called. Each front team's median-evaluation features
        (``Team.get_median_features``) are encoded on dev and on the holdout, both
        fitted on dev, and one XGBoost model fitted on all of dev is scored on the
        holdout. Nothing feeds back into selection, so the holdout stays an estimate of
        performance on unseen rows. Teams run one at a time, cheapest first; the
        results go to ``holdout_results.json`` and the console.

        Every front team scored above 0, so it committed features that were already
        encoded and scored on dev; a failure here is a bug. It is printed with the
        team's archive id and raised. The archive is saved before this runs.
        """
        dev, holdout = self.task.get_dataframe(), self.task.get_holdout_dataframe()
        rows = read_archive_fronts(self.archive_fronts_path)
        median = {row.id: getattr(row, f"median_{self.objective_2}") for row in rows}
        ids = sorted(front_zero_ids(rows, self.objective_2), key=lambda team_id: median[team_id])
        assert ids, "the archive has no viable team to score"
        records = {record.id: record.team for record in self.archive.records()}
        print(f"Scoring the {len(ids)}-team archive front on the holdout...", flush=True)

        results: List[HoldoutResult] = []
        for team_id in ids:
            team = records[team_id]
            features = team.get_median_features()
            try:
                names = [record["feature_name"] for record in features]
                dev_frame = build_feature_frame(dev, names, self.catalog, self.target_column,
                                                fit_df=dev)
                holdout_frame = build_feature_frame(holdout, names, self.catalog,
                                                    self.target_column, fit_df=dev)
                score = score_holdout(dev_frame, holdout_frame, self.target_column,
                                      self.scoring_seed)
            except Exception as exc:
                print(f"  [holdout] team {team_id} failed: {type(exc).__name__}: {exc}",
                      flush=True)
                raise
            results.append(HoldoutResult(team_id=team_id,
                                         evaluation=team.median_evaluation(),
                                         median_roc_auc=team.get_median_performance(),
                                         median_token_count=team.get_median_token_count(),
                                         median_usd_cost=team.get_median_usd_cost(),
                                         median_apwt=team.get_median_apwt(),
                                         dev_metrics=team.get_median_metrics(),
                                         features=features,
                                         score=score))

        write_holdout_results(self.holdout_path, task_name=self.task_name,
                              objective_2=self.objective_2, seed=self.seed,
                              scoring_seed=self.scoring_seed,
                              n_dev_rows=len(dev), n_holdout_rows=len(holdout),
                              results=results)
        print_holdout_summary(results, objective_2=self.objective_2,
                              n_holdout_rows=len(holdout), path=self.holdout_path)
        return results

    # -------------------------------- objectives -----------------------------------------

    def objective_2_of(self, team: Team) -> float:
        """The value NSGA-II minimizes alongside performance.

        The median across the team's evaluations, matching the median performance
        NSGA-II ranks on, so both objectives describe its typical run. USD when the
        run optimizes usd_cost, APWT when it optimizes apwt.
        """
        if self.objective_2 == OBJECTIVE_USD_COST:
            return float(team.get_median_usd_cost())
        return float(team.get_median_apwt())

    def objective_2_values(self, teams: List[Team]) -> List[float]:
        return [self.objective_2_of(team) for team in teams]

    def get_team_scores(self, teams: List[Team]) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """(median performance, objective 2) for each team, by position.

        Both as measured: nsga_tool maximizes the first and minimizes the second
        itself, so nothing is negated or weighted here.
        """
        return (np.array([team.get_median_performance() for team in teams], dtype=np.float64),
                np.array(self.objective_2_values(teams), dtype=np.float64))

    @staticmethod
    def viable_positions(teams: List[Team]) -> List[int]:
        """Positions of the teams that actually produced a score.

        A median performance of 0.0 is the sentinel every failure path writes (the
        Supervisor never returned a feature set, it was empty, or XGBoost errored).
        Selection and reporting use this one rule.
        """
        return [i for i, team in enumerate(teams) if team.get_median_performance() > 0.0]

    def exclude_failed_teams(self, teams: List[Team]) -> List[Team]:
        """The teams that scored (see ``viable_positions``), in their original order."""
        return [teams[i] for i in self.viable_positions(teams)]

    # -------------------------------- selection -----------------------------------------

    def parent_selection(self, parent_cnt: int) -> List[int]:
        """Positions in ``self.population`` of ``parent_cnt`` parents, by binary tournament.

        Each tournament draws two teams and keeps the lower NSGA-II rank, then the larger crowding
        distance. A population of one has no tournament to run: that member is every parent.
        """
        assert parent_cnt > 0, f"parent_cnt must be positive: {parent_cnt}."
        n = len(self.population)
        assert n > 0, "Population is empty; nothing to select parents from."
        assert len(self.viable_positions(self.population)) == n, (
            "Population holds a failed team; only teams that scored are carried forward.")
        if n == 1:
            return [0] * parent_cnt

        performances, objective2 = self.get_team_scores(self.population)
        ranks = nsga_tool.non_dominated_sorting(performances, objective2)
        distances = nsga_tool.crowding_distance(performances, objective2, ranks)
        parent_ids = []
        for _ in range(parent_cnt):
            t1, t2 = self.rng.choice(n, size=2, replace=False)
            parent_ids.append(nsga_tool.nds_tournament(ranks, distances, int(t1), int(t2)))
        return parent_ids

    def survival_selection(self, candidates: List[Team]) -> List[Team]:
        """The next population: up to ``pop_size`` of ``candidates`` by NSGA-II.

        ``candidates`` are the population and the offspring that scored. When more
        than ``pop_size`` remain, whole fronts are kept in rank order and the front
        that does not fit is split by crowding distance (ties broken with self.rng).
        """
        assert candidates, "No candidates to select survivors from."
        assert len(self.viable_positions(candidates)) == len(candidates), (
            "Candidates hold a failed team; exclude failures before survival selection.")
        keys = {self.archive.key(team) for team in candidates}
        assert len(keys) == len(candidates), (
            "Candidates hold a duplicated genome; batch filling keeps every offspring new "
            "to the population and the archive.")

        if len(candidates) <= self.pop_size:
            if len(candidates) < self.pop_size:
                print(f"  [selection] only {len(candidates)} candidates scored; population "
                      f"shrinks to {len(candidates)} (pop_size={self.pop_size}) rather "
                      f"than carrying failures.", flush=True)
            return list(candidates)

        performances, objective2 = self.get_team_scores(candidates)
        ranks = nsga_tool.non_dominated_sorting(performances, objective2)
        distances = nsga_tool.crowding_distance(performances, objective2, ranks)
        survivor_ids = nsga_tool.nds_truncate(ranks, distances, self.pop_size, self.rng)
        assert len(survivor_ids) == self.pop_size, (
            f"nds_truncate kept {len(survivor_ids)} survivors, expected {self.pop_size}.")
        return [candidates[i] for i in survivor_ids]

    # -------------------------------- evaluation -----------------------------------------

    def evaluation(self, teams: List[Team]) -> None:
        """Evaluate each team ``eval_cnt`` times through the backend and archive it.

        Every team gets its id up front, since its results folder (``Team_Results/Team_{id}``)
        is named after it, and its ``eval_cnt`` attempts are queued smallest team first. At
        most ``cores`` attempts are in flight. Each is pinned to one Azure resource (resource 1
        when none are configured), so no two in flight share a (resource, model) deployment's
        token quota, and launches are at least ``stagger_seconds`` apart. A team's record is
        attached once its last attempt lands. ``teams`` must all be configurations the run has
        not evaluated before: the batch fill and the initial population guarantee it, and this
        method checks it.

        ``ProviderAbort`` (too many evaluations in a row lost to the provider) cancels the
        attempts still running and saves the archive, then re-raises. The teams finished so far
        are on disk, but a rerun needs a fresh run folder (``check_fresh_run_dir`` refuses one that
        holds an archive.json), so it evaluates from the start. A team not yet finished is saved
        without results. Any other error cancels the attempts still running and propagates: it
        is a bug, and it stops the run.
        """
        start_time = time.time()
        for team in teams:
            assert not self.archive.contains(team), (
                f"Team {self.archive.get_id(team)} is already archived; a batch must hold only "
                f"configurations the run has not evaluated (reproduction.py).")
        team_ids = [self.archive.reserve(team) for team in teams]

        team_sizes = [len(team.get_roster()) for team in teams]
        model_sets = [{str(bp.get_model()) for bp in team.get_roster().values()}
                      for team in teams]
        for pos, models in enumerate(model_sets):
            assert models, f"team at position {pos} has an empty model set"
        # Smallest teams first: they reserve the fewest (resource, model) pairs, so they pack
        # densely and drain first. Ties keep the batch order.
        order = sorted(range(len(teams)),
                       key=lambda pos: (team_sizes[pos], len(model_sets[pos]), pos))
        work: List[Tuple[int, int]] = [(pos, e) for pos in order for e in range(self.eval_cnt)]
        allocator = ResourceAllocator(self.n_resources) if self.n_resources else None

        results: List[Dict[int, EvalResult]] = [dict() for _ in teams]
        seconds = [0.0] * len(teams)
        # handle -> (team position, eval index, resource id)
        inflight: Dict[Any, Tuple[int, int, int]] = {}
        next_launch = 0.0
        peak = 0

        def launch_ready() -> None:
            """Launch queued attempts while the window has room, smallest team first. An
            attempt no resource can host right now is skipped, so it does not block the
            queue behind it."""
            nonlocal next_launch, peak
            i = 0
            while len(inflight) < self.cores and i < len(work):
                if time.monotonic() < next_launch:
                    break
                pos, eval_index = work[i]
                resource_id = 1
                if allocator is not None:
                    assigned = allocator.try_assign(model_sets[pos])
                    if assigned is None:
                        i += 1
                        continue
                    resource_id = assigned
                del work[i]  # the list shifts, so do not advance i
                handle = self.backend.submit(teams[pos], team_ids[pos], eval_index, resource_id)
                inflight[handle] = (pos, eval_index, resource_id)
                next_launch = time.monotonic() + self.stagger_seconds
                peak = max(peak, len(inflight))
            return

        try:
            launch_ready()
            while inflight or work:
                if not inflight:
                    # Nothing is running, so only the stagger holds the next launch.
                    time.sleep(max(0.0, next_launch - time.monotonic()))
                    launch_ready()
                    assert inflight, "nothing in flight and nothing launchable"
                    continue
                timeout = None
                if work and len(inflight) < self.cores and time.monotonic() < next_launch:
                    # The stagger is what holds the next launch: wake up when it ends.
                    timeout = max(0.0, next_launch - time.monotonic())
                finished = self.backend.wait(list(inflight), timeout)
                if finished is None:
                    launch_ready()
                    continue
                handle, result = finished
                pos, eval_index, resource_id = inflight.pop(handle)
                if allocator is not None:
                    allocator.release(resource_id, model_sets[pos])
                results[pos][eval_index] = result
                seconds[pos] += result.eval_seconds
                self.recorder.record(result)
                if len(results[pos]) == self.eval_cnt:
                    self._archive_team(teams[pos], results[pos])
                launch_ready()
        except BaseException as exc:
            self.backend.cancel(list(inflight))
            if isinstance(exc, ProviderAbort):
                self.save_archive()
            raise

        assert not work, f"{len(work)} attempts were never launched"
        assert allocator is None or allocator.busy_pairs() == 0, (
            f"allocator leaked {allocator.busy_pairs()} busy (resource, model) pairs")
        self.last_eval_seconds = time.time() - start_time
        self.last_team_seconds = seconds
        self.last_peak_in_flight = peak
        return

    def _archive_team(self, team: Team, results: Dict[int, Any]) -> None:
        """Attach a team's ``eval_cnt`` results (``EvalResult``s, by evaluation index) in
        evaluation order, so the latest is the highest-indexed attempt, then finalize its
        archive record."""
        for eval_index in range(self.eval_cnt):
            team.set_evaluation_result(**results[eval_index].team_kwargs())
        self.archive.finalize(team)
        return

    # ------------------------------- data tracking -----------------------------------------

    def report_generation(self, generation: int, gen_seconds: float,
                          stage_times: Dict[str, float], candidates: List[Team]) -> None:
        """Record each candidate's origin, front and outcome, save the generation's
        GIF frames, print the generation summary and append its CSV row.

        ``candidates`` are every team that competed this generation (the initial
        population, or the population plus offspring before truncation); the summary
        describes them, so it is a snapshot of the whole generation. The frames are
        drawn from the run folder (``archive.json``, saved before this call, and the
        members rows just appended), scaled to the run so far; the GIFs, and every frame
        redrawn on the whole run's scale, are made once the run ends (runner.py).
        Errors are caught and printed here: reporting must never take
        down a run that has already spent hours of LLM time.
        """
        # ---- membership rows, on their own so a failed plot cannot skip them
        try:
            append_generation_members(generation, self._generation_members(generation, candidates),
                                      self.members_csv)
        except Exception as exc:
            print(f"  [reporting] generation {generation} members failed: {exc!r}", flush=True)

        # ---- GIF frames, on their own so a failed plot cannot skip the summary
        plot_path = self._save_generation_frames(generation)

        try:
            # ---- candidate snapshot (distinct genomes, as in the plots)
            teams, _ = self._front_plot_data(candidates)
            viable = set(self.viable_positions(teams))
            successful = [t for i, t in enumerate(teams) if i in viable]
            failed = [t for i, t in enumerate(teams) if i not in viable]

            def total(group: List[Team], values: str) -> float:
                return float(sum(sum(getattr(t, values)()) for t in group))

            total_tokens = int(total(teams, "get_all_token_count"))
            total_cost = total(teams, "get_all_usd_cost")
            total_apwt = total(teams, "get_all_apwt")
            failed_tokens = int(total(failed, "get_all_token_count"))
            failed_cost = total(failed, "get_all_usd_cost")
            failed_apwt = total(failed, "get_all_apwt")

            n_new = len(self.last_team_seconds)
            n_carried = len(teams) - n_new
            assert n_carried >= 0, (
                f"{len(teams)} distinct candidates but {n_new} new.")

            # The best team's median evaluation, so the metrics match the median ROC-AUC
            # it was ranked on.
            best_metrics: Dict[str, Any] = {}
            if successful:
                best_metrics = max(successful, key=lambda t: t.get_median_performance()).get_median_metrics()
            team_seconds = self.last_team_seconds or [0.0]
            summary = GenerationSummary(
                generation=generation,
                n_candidates=len(teams),
                n_new=n_new,
                n_carried=n_carried,
                n_successful=len(successful),
                n_failed=len(failed),
                n_survivors=len(self.population),
                successful_roc_auc=self._quartiles([t.get_median_performance() for t in successful]),
                successful_tokens=self._quartiles([t.get_median_token_count() for t in successful]),
                successful_usd_cost=self._quartiles([t.get_median_usd_cost() for t in successful]),
                failed_tokens=self._quartiles([t.get_median_token_count() for t in failed]),
                failed_usd_cost=self._quartiles([t.get_median_usd_cost() for t in failed]),
                total_tokens=total_tokens,
                total_usd_cost=total_cost,
                failed_total_tokens=failed_tokens,
                failed_total_usd_cost=failed_cost,
                failed_tokens_pct=100.0 * failed_tokens / total_tokens if total_tokens else 0.0,
                failed_usd_cost_pct=100.0 * failed_cost / total_cost if total_cost else 0.0,
                successful_apwt=self._quartiles([t.get_median_apwt() for t in successful]),
                failed_apwt=self._quartiles([t.get_median_apwt() for t in failed]),
                total_apwt=total_apwt,
                failed_total_apwt=failed_apwt,
                failed_apwt_pct=100.0 * failed_apwt / total_apwt if total_apwt else 0.0,
                generation_seconds=float(gen_seconds),
                evaluation_seconds=float(self.last_eval_seconds),
                team_seconds_mean=float(np.mean(team_seconds)),
                team_seconds_min=float(min(team_seconds)),
                team_seconds_max=float(max(team_seconds)),
                stage_times=dict(stage_times),
                best_metrics=dict(best_metrics),
                plot_path=plot_path)
            print_generation_summary(summary)
            append_generation_summary(summary, self.generation_csv)
        except Exception as exc:
            print(f"  [reporting] generation {generation} report failed: {exc!r}", flush=True)
        return

    def _generation_members(self, generation: int, candidates: List[Team]) -> List[GenerationMember]:
        """One row per candidate, in order: where it came from, its parents, its
        NSGA-II rank among the successful candidates, and whether it succeeded and
        survived (``self.population`` must already be the survivors).

        A candidate bred before ``generation`` is a carried-over survivor; the rest
        were bred this generation (or are initial teams, in generation -1) and give
        the lineage stamped on them by propose_offspring.
        The ranks are over the same teams and scores survival selection ranked, so
        a survivor's front 0 is front zero of the population too.
        """
        survivor_ids = {self.archive.get_id(team) for team in self.population}
        viable = self.viable_positions(candidates)
        fronts: List[Optional[int]] = [None] * len(candidates)
        if viable:
            performances, objective2 = self.get_team_scores([candidates[i] for i in viable])
            for i, rank in zip(viable, nsga_tool.non_dominated_sorting(performances, objective2)):
                fronts[i] = int(rank)
        members = []
        for team, front in zip(candidates, fronts):
            bred_in = team.get_generation()
            assert bred_in <= generation, (
                f"A generation {generation} candidate was bred in generation {bred_in}.")
            if bred_in < generation:
                origin, parent_ids = "carried", None
            elif team.get_variation() is None:
                origin, parent_ids = "init", None
            elif team.get_variation() == RANDOM_FALLBACK:
                # A random draw has no parents: its parent ids are the -1 placeholders.
                origin, parent_ids = RANDOM_FALLBACK, None
            else:
                origin, parent_ids = team.get_variation(), team.get_parent_ids()
            team_id = self.archive.get_id(team)
            members.append(GenerationMember(id=team_id, origin=origin, parent_ids=parent_ids,
                                            front=front, successful=front is not None,
                                            survived=team_id in survivor_ids))
        return members

    @staticmethod
    def _quartiles(values: List[float]) -> Optional[Quartiles]:
        """Min, Q1, median, Q3 and max of ``values`` (numpy's linear interpolation);
        None for an empty group."""
        if not values:
            return None
        q = np.percentile(np.asarray(values, dtype=np.float64), [0, 25, 50, 75, 100])
        return Quartiles(*(float(v) for v in q))

    def save_archive(self) -> None:
        """Write every genome evaluated so far (id, source, genome and full
        evaluation record) to ``archive.json`` in the run folder, replacing the
        previous save.

        The archive only grows, so the latest save holds the whole run so far.
        Errors are caught and printed here: a failed save must not take down a run
        that has already spent hours of LLM time.
        """
        try:
            self.archive.save_json(self.archive_path)
            print(f"  Saved archive ({len(self.archive)} teams) to {self.archive_path}.",
                  flush=True)
        except Exception as exc:
            print(f"  [reporting] archive save failed: {exc!r}", flush=True)
        return

    def _save_generation_frames(self, generation: int) -> Optional[str]:
        """Save ``generation``'s frame of each GIF from the run folder, and return its
        population frame (``None`` if saving failed). Errors are caught and printed
        here: reporting must never take down a run that has already spent hours of
        LLM time.
        """
        try:
            return save_generation_frames(self.run_dir, self.objective_2, self.gen_width,
                                          generation)[0]
        except Exception as exc:
            print(f"  [reporting] generation {generation} frames failed: {exc!r}", flush=True)
            return None

    def _save_archive_front(self) -> None:
        """Plot every team in the archive, failures included, to
        ``Visuals/All_Front_PNG/all_front.png``, from ``archive_fronts.csv``.

        The end-of-run companion to the per-generation plots: one marker per unique genome the
        run evaluated, so the picture spans every generation. The x-axis is the run's objective
        2. Errors are caught and printed here: reporting must never take down a run that has
        already spent hours of LLM time.
        """
        filename = "all_front.png"
        try:
            plot_archive_fronts(self.archive_fronts_path, self.objective_2,
                                os.path.join(self.front_png_dir, filename), ALL_FRONT_TITLE)
        except Exception as exc:
            print(f"  [reporting] {filename} failed: {exc!r}", flush=True)
        return

    def _front_plot_data(self, teams: List[Team]) -> Tuple[List[Team], Dict[str, Any]]:
        """Everything ``plot_front`` needs about ``teams``, ready to draw, and the
        distinct teams those positions refer to.

        A genome present more than once (e.g. in both the population and the
        offspring) shares one archive id and is drawn once. The front is computed
        over the viable teams only (see ``viable_positions``) and ordered by
        objective 2; the failed teams are drawn but kept off it.
        """
        unique: Dict[int, Team] = {}
        for team in teams:
            unique.setdefault(self.archive.get_id(team), team)
        ids = list(unique)
        unique_teams = list(unique.values())
        performances, objective2 = self.get_team_scores(unique_teams)

        viable = np.asarray(self.viable_positions(unique_teams), dtype=np.int64)
        front = np.empty(0, dtype=np.int64)
        if viable.size:
            front = viable[nsga_tool.front_indices(performances[viable], objective2[viable])]
            front = front[np.argsort(objective2[front], kind="stable")]
        return unique_teams, {"objective2": objective2,
                              "performances": performances,
                              "ids": ids,
                              "front": front,
                              "dominated": np.setdiff1d(viable, front).astype(np.int64),
                              "failed": np.setdiff1d(np.arange(len(unique_teams)),
                                                     viable).astype(np.int64)}

    # ------------------------------- static messages -----------------------------------------

    @staticmethod
    def run_size_message(pop_size: int, gens: int, eval_cnt: int) -> str:
        """The run's size, printed before the run touches its task, catalog, models or Ray, so a
        user who did not mean to run that many configurations can cancel within seconds."""
        total = pop_size * (gens + 1)
        attempts = total * eval_cnt
        if gens == 0:
            head = (f"Run size: pop_size {pop_size}, random search -> {total} distinct team "
                    f"configurations")
            detail = f"({pop_size} initial random teams, no generations)"
        else:
            noun = "generation" if gens == 1 else "generations"
            head = (f"Run size: pop_size {pop_size}, {gens} {noun} -> {total} distinct team "
                    f"configurations")
            detail = f"({pop_size} initial + {gens} x {pop_size} offspring)"
        return f"{head}\n          {detail}, {attempts} evaluation attempts at eval_cnt {eval_cnt}."

    @staticmethod
    def check_fresh_run_dir(run_dir: str) -> None:
        """Fail unless the run folder has no archive.json yet.

        Every run starts with an empty archive, so a folder that already holds one belongs to
        an earlier run, and writing into it would mix two runs' records. The caller should give
        each run its own ``--save_directory`` (the folder is
        ``<save_directory>/runs/<task_name>``). The EA checks this before any model is set up.
        """
        archive_path = os.path.join(run_dir, ARCHIVE_JSON)
        assert not os.path.exists(archive_path), (
            f"{archive_path} already exists, so this folder belongs to an earlier run. Give each "
            f"run its own --save_directory (e.g. one per seed).")

    @staticmethod
    def _write_json(path: str, payload: Dict[str, Any]) -> None:
        """Write ``payload`` to ``path`` as JSON, through a temporary file, so a crash mid-write
        leaves the previous file rather than a truncated one."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)