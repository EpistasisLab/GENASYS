# The comparison runs for GENASYS: the same EA, teams, tools, evaluator and holdout as
# runner.py, with no evolution.
#
#   --team full    one fixed team, the Supervisor and every worker
#   --team single  one fixed team, the single agent alone
#   --team random  pop_size random teams under runner.py's topology rules (the random
#                  control: GENASYS stopped before its first generation)
#
# A fixed team has a single genome, so it is one team evaluated eval_cnt times
# (--pop_size 1 --eval_cnt 10), not pop_size copies of it: the archive would replay the
# copies instead of running them. With a model_config whose param_space has one value
# per knob (no temperature), every agent runs on its model's own defaults.
#
# The run itself is EA.evolve() with --gens 0, so its folder holds what a GENASYS run's
# does (archive.json, archive_fronts.csv, run_status.json). On top of that, every
# evaluation of every team, failed ones included, is scored on the holdout and written to
# holdout_all_results.json: the baselines report all their evaluations, and the random
# control its whole distribution, not only its Pareto front. The split and the XGBoost
# seed are runner.py's (split_seed and scoring_seed 42), so every condition shares one
# holdout.
#
# python baseline_runner.py --team full --seed 0 --pop_size 1 --eval_cnt 10 --gens 0 <runner.py's other arguments>

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import xgboost  # noqa: F401  (initialize xgboost's OpenMP before torch loads; see runner.py)

import functools
import json

import runner
from Experiment.KG.hiv_graph import HIVKnowledgeGraph
from Experiment.Semantic_Matcher.pubmed_matcher import PubMedBertMatcher
from Source.Evaluation.scoring import score_holdout
from Source.Factories.domain_expert_factory import DomainExpertFactory
from Source.Factories.kg_factory import KGFactory
from Source.Factories.rag_factory import RAGFactory
from Source.Factories.single_agent_factory import SingleAgentFactory
from Source.Factories.statistician_factory import StatisticianFactory
from Source.Factories.supervisor_factory import SupervisorFactory
from Source.Knowledge.features import build_feature_frame
from Source.Optimizer.evolver import EA
from Source.Optimizer.objectives import OBJECTIVE_APWT

HOLDOUT_ALL_RESULTS = "holdout_all_results.json"
TEAMS = ("full", "single", "random")

# The settings runner.py's ea_config shares across runs, copied here because runner.py
# builds them inside main(). Keep them equal to runner.py's: they set the split, the
# folds, the XGBoost seed and the archive key, so a mismatch makes the conditions
# incomparable. eval_cnt is the exception: it comes from --eval_cnt, since a fixed team
# is one genome evaluated eval_cnt times. The mutation settings are unused (nothing
# evolves) but the EA requires them.
SHARED_SETTINGS = {
    'task_name': 'hiv_poc',
    'target_column': 'HIV_DETECTABLE',
    'scoring_seed': 42,
    'split_seed': 42,
    'cv_folds': 5,
    'holdout_fraction': 0.2,
    'mut_parameters_cnt': 1,
    'prob_mut_topology': 0.5,
    'crossover_prob': 0.5,
    'prob_mut_blueprint': 0.45,
    'prob_mut_parameters': 0.45,
    'max_variation_proposals': 100,
    'max_fallback_draws': None,
    'stagger_seconds': 5.0,
    'objective_2': OBJECTIVE_APWT,
}


def topology_rules(team, worker_roles, restricted_pair):
    """runner.py's rules for --team random; one allowed composition for full and single."""
    if team == "full":
        return {"required_workers": set(worker_roles), "available_workers": set(worker_roles)}
    if team == "single":
        return {"required_workers": set(), "available_workers": set()}
    return {"required_workers": set(), "available_workers": set(worker_roles),
            "restricted_teams": (restricted_pair,)}


def build_ea(args):
    """The EA runner.py builds, with this run's topology rules and --gens 0."""
    with open(runner.MATCHER_CONFIG, encoding="utf-8") as f:
        make_matcher = functools.partial(PubMedBertMatcher, **json.load(f))
    make_retriever = functools.partial(runner.open_chroma_copy, runner.retriever_config(args))
    with open(runner.KG_CONFIG, encoding="utf-8") as f:
        make_kg = functools.partial(HIVKnowledgeGraph, **json.load(f))

    supervisor = SupervisorFactory(*runner.prompt_files(args.prompt_dir, "supervisor"))
    single_agent = SingleAgentFactory(*runner.prompt_files(args.prompt_dir, "single_agent"))
    rag = RAGFactory(*runner.prompt_files(args.prompt_dir, "rag_search"))
    kg = KGFactory(*runner.prompt_files(args.prompt_dir, "kg_search"))
    statistician = StatisticianFactory(*runner.prompt_files(args.prompt_dir, "statistician"))
    domain_expert = DomainExpertFactory(*runner.prompt_files(args.prompt_dir, "domain_expert"))
    workers = [domain_expert.role_name, statistician.role_name, rag.role_name, kg.role_name]

    ea_config = {
        **SHARED_SETTINGS,
        'eval_cnt': int(args.eval_cnt),
        'seed': int(args.seed),
        'pop_size': int(args.pop_size),
        'gens': int(args.gens),
        'factories': [supervisor, single_agent, rag, kg, statistician, domain_expert],
        'csv_path': args.csv_path,
        'catalog_path': args.catalog_path,
        'make_matcher': make_matcher,
        'make_retriever': make_retriever,
        'make_kg': make_kg,
        'base_url': args.base_url,
        'num_ctx': int(args.num_ctx),
        'cores': int(args.cores),
        'save_directory': args.save_directory,
        'topology_rules': topology_rules(args.team, workers,
                                         {supervisor.role_name, statistician.role_name}),
        'model_config_path': args.model_config,
        'azure_deployment': args.azure_deployment,
        'api_version': args.api_version,
    }
    print(f"team: {args.team}", flush=True)
    for key, value in ea_config.items():
        print(f'{key}: {value}', flush=True)
    with open(args.model_config, encoding="utf-8") as f:
        settings = json.load(f)
    for key in ("model_call_limit", "recursion_limit", "team_time_limit_s"):
        print(f'{key}: {settings.get(key)}', flush=True)
    return EA(**ea_config)


def holdout_all(ea):
    """Score every evaluation of every archived team on the holdout; write and return the rows.

    An evaluation that scored 0 on dev (no features committed, or a failed run) has no
    feature set to score: its row keeps the dev values and holdout_metrics None.
    """
    dev, holdout = ea.task.get_dataframe(), ea.task.get_holdout_dataframe()
    rows = []
    for record in ea.archive.records():
        team = record.team
        roster = {role: {"model": bp.get_model(), "parameters": bp.get_params()}
                  for role, bp in team.get_roster().items()}
        for i, (performance, usd_cost, apwt, tokens, metrics, features) in enumerate(zip(
                team.get_all_performance(), team.get_all_usd_cost(), team.get_all_apwt(),
                team.get_all_token_count(), team.get_all_metrics(), team.get_all_features())):
            holdout_metrics = None
            if performance > 0.0 and features:
                names = [entry["feature_name"] for entry in features]
                dev_frame = build_feature_frame(dev, names, ea.catalog, ea.target_column,
                                                fit_df=dev)
                holdout_frame = build_feature_frame(holdout, names, ea.catalog,
                                                    ea.target_column, fit_df=dev)
                holdout_metrics = score_holdout(dev_frame, holdout_frame, ea.target_column,
                                                ea.scoring_seed).metrics
            rows.append({"team_id": record.id, "evaluation": i, "roster": roster,
                         "dev_roc_auc": performance, "usd_cost": usd_cost, "apwt": apwt,
                         "token_count": tokens, "n_features": len(features),
                         "dev_metrics": metrics, "holdout_metrics": holdout_metrics,
                         "features": features})

    path = os.path.join(ea.run_dir, HOLDOUT_ALL_RESULTS)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"task_name": ea.task_name, "seed": ea.seed, "scoring_seed": ea.scoring_seed,
                   "n_dev_rows": len(dev), "n_holdout_rows": len(holdout),
                   "evaluations": rows}, f, indent=2)

    scored = [r for r in rows if r["holdout_metrics"] is not None]
    print("\n" + "=" * 80, flush=True)
    print(f"  HOLDOUT, every evaluation: {len(scored)} of {len(rows)} scored "
          f"on the {len(holdout)}-row holdout", flush=True)
    for r in rows:
        held = (f"{r['holdout_metrics']['roc_auc']:.4f}" if r["holdout_metrics"] is not None
                else "   -  ")
        print(f"  team {r['team_id']:>3} eval {r['evaluation']:>2}  feats {r['n_features']:>3}  "
              f"dev {r['dev_roc_auc']:.4f}  holdout {held}  apwt {r['apwt']:.0f}", flush=True)
    print(f"  results: {path}\n" + "=" * 80, flush=True)
    return rows


def main(args):
    assert args.team in TEAMS, f"--team must be one of {TEAMS}: {args.team}"
    assert args.gens == 0, f"baseline_runner.py does not evolve: pass --gens 0, not {args.gens}"
    ea = build_ea(args)
    print("EA initialized", flush=True)
    if args.check_models:
        ea.check_models(args.check_models)
    # With --gens 0, evolve() evaluates the pop_size initial teams, failed ones included in
    # the archive, and writes archive_fronts.csv and run_status.json. The holdout stays off
    # there: holdout_all scores every evaluation below instead of front zero only.
    ea.evolve(run_holdout=False)
    holdout_all(ea)


def build_parser():
    parser = runner.build_parser()
    parser.description = "Run a GENASYS baseline or the random control (no evolution)"
    parser.add_argument('--team', type=str, required=True, choices=TEAMS,
                        help="full: the Supervisor and every worker; single: the single agent; "
                             "random: pop_size random teams (the random control)")
    parser.add_argument('--eval_cnt', type=int, required=True,
                        help="Evaluations per team: 10 for a fixed team (full, single), 1 for "
                             "the random control")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
