"""How much of a holdout score is luck: rescore finished runs' holdout feature sets.

No LLM is called and no run is changed. For every scored entry of each run given
(GENASYS: the holdout_results.json front teams; baselines: holdout_all_results.json
evaluations) the committed features are rebuilt exactly as the run built them, and:

  refit     one XGBoost fitted on all of dev, scored on the holdout (the run's own
            number, recomputed as a check), with a bootstrap 95% CI over holdout rows
  folds     the 5 cross-validation fold models (the run's folds and seed), each scored
            on the holdout: their median, and their averaged probabilities (ensemble)

Then, per group, the mean refit score, and for every pair of groups the difference in
mean score with a paired bootstrap 95% CI (the same resampled holdout rows for both,
and each group's entries resampled too).
GENASYS runs contribute one team per seed: the front team with the best dev ROC-AUC.

Run from the repo root on the server, for example:

  python holdout_check.py \
      --run genasys=Experiments/genasys/mixed/seed1/runs/hiv_poc \
      --run genasys=Experiments/genasys/mixed/seed2/runs/hiv_poc \
      --run single=Experiments/baselines/single/seed0/runs/hiv_poc \
      --out holdout_check.json
"""

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

from Source.Evaluation.scoring import _metrics_from_proba, _new_model, xgboost_columns
from Source.Knowledge.catalog import load_catalog
from Source.Knowledge.features import build_feature_frame
from Source.Task.data_split import SPLIT_MANIFEST
from Source.Task.task import Task

METRICS = ("roc_auc", "pr_auc")


def scores(y: np.ndarray, proba: np.ndarray) -> Dict[str, float]:
    m = _metrics_from_proba(y, proba)
    return {k: m[k] for k in METRICS}


def entries(run_dir: str) -> Tuple[int, List[dict]]:
    """The run's seed and its scored entries: name, features, dev ROC-AUC, stored holdout
    metrics, and whether the entry counts toward its group's mean (``picked``)."""
    genasys = os.path.join(run_dir, "holdout_results.json")
    if os.path.isfile(genasys):
        doc = json.load(open(genasys))
        rows = [dict(name=f"team {t['team_id']}", features=t["features"],
                     dev=t["median_roc_auc"], stored=t["holdout_metrics"])
                for t in doc["teams"]]
        best = max(rows, key=lambda r: r["dev"])
        for r in rows:
            r["picked"] = r is best
        return doc["seed"], rows
    doc = json.load(open(os.path.join(run_dir, "holdout_all_results.json")))
    rows = [dict(name=f"team {e['team_id']} eval {e['evaluation']}", features=e["features"],
                 dev=e["dev_roc_auc"], stored=e["holdout_metrics"], picked=True)
            for e in doc["evaluations"] if e["holdout_metrics"]]
    return doc["seed"], rows


def ci(values: np.ndarray) -> List[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", action="append", required=True,
                        help="GROUP=RUN_DIR (the folder holding the holdout results JSON)")
    parser.add_argument("--catalog_path", default="Experiment/Feature_Catalog/catalog.json")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    runs = [r.split("=", 1) for r in args.run]
    manifest = json.load(open(os.path.join(runs[0][1], SPLIT_MANIFEST)))
    for _, run_dir in runs:  # every run must share the one holdout
        other = json.load(open(os.path.join(run_dir, SPLIT_MANIFEST)))
        assert other["holdout_row_index"] == manifest["holdout_row_index"], \
            f"{run_dir} was scored on a different holdout"
    target = manifest["target_column"]
    task = Task("holdout_check", manifest["csv_path"], target,
                manifest["holdout_fraction"], manifest["split_seed"])
    dev, holdout = task.get_dataframe(), task.get_holdout_dataframe()
    catalog = load_catalog(args.catalog_path)
    y_hold = holdout[target].to_numpy()

    # One set of resampled holdout rows, shared by every entry, so group differences
    # are paired. Draws with a single class are redrawn.
    rng = np.random.default_rng(0)
    boot = []
    while len(boot) < args.n_boot:
        idx = rng.integers(0, len(y_hold), len(y_hold))
        if 0 < y_hold[idx].sum() < len(idx):
            boot.append(idx)

    results, group_boot = [], defaultdict(list)
    for group, run_dir in runs:
        seed, rows = entries(run_dir)
        for row in rows:
            names = [f["feature_name"] for f in row["features"]]
            dev_frame = build_feature_frame(dev, names, catalog, target, fit_df=dev)
            hold_frame = build_feature_frame(holdout, names, catalog, target, fit_df=dev)
            cols = [c for c in dev_frame.columns if c != target]
            X_dev = dev_frame[cols].set_axis(xgboost_columns(cols), axis=1)
            X_hold = hold_frame[cols].set_axis(xgboost_columns(cols), axis=1)
            y_dev = dev_frame[target].to_numpy()

            model = _new_model(seed)
            model.fit(X_dev, y_dev, verbose=False)
            p_refit = model.predict_proba(X_hold)[:, 1]

            fold_probas = []
            splitter = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=seed)
            for train_idx, _ in splitter.split(X_dev, y_dev):
                fold_model = _new_model(seed)
                fold_model.fit(X_dev.iloc[train_idx], y_dev[train_idx], verbose=False)
                fold_probas.append(fold_model.predict_proba(X_hold)[:, 1])
            fold_scores = [scores(y_hold, p) for p in fold_probas]

            refit = scores(y_hold, p_refit)
            drawn = [scores(y_hold[i], p_refit[i]) for i in boot]
            boot_scores = {m: np.array([d[m] for d in drawn]) for m in METRICS}
            if row["picked"]:
                group_boot[group].append(boot_scores)
            results.append(dict(
                group=group, run_dir=run_dir, seed=seed, entry=row["name"],
                picked=row["picked"], n_features=len(names), dev_roc_auc=row["dev"],
                stored={m: row["stored"][m] for m in METRICS},
                refit=refit, refit_ci={m: ci(boot_scores[m]) for m in METRICS},
                folds_median={m: float(np.median([s[m] for s in fold_scores])) for m in METRICS},
                folds_ensemble=scores(y_hold, np.mean(fold_probas, axis=0)),
                folds_each=fold_scores))
            r = results[-1]
            print(f"{group:8s} seed {seed} {row['name']:22s}{' *' if row['picked'] else '  '} "
                  f"stored {r['stored']['roc_auc']:.3f}  refit {refit['roc_auc']:.3f} "
                  f"[{r['refit_ci']['roc_auc'][0]:.3f}, {r['refit_ci']['roc_auc'][1]:.3f}]  "
                  f"folds median {r['folds_median']['roc_auc']:.3f}  "
                  f"ensemble {r['folds_ensemble']['roc_auc']:.3f}  |  AUPRC refit "
                  f"{refit['pr_auc']:.3f} folds median {r['folds_median']['pr_auc']:.3f} "
                  f"ensemble {r['folds_ensemble']['pr_auc']:.3f}", flush=True)

    # Per group and draw: the mean over its picked entries, themselves resampled with
    # replacement, so the CI covers both the holdout rows and which seeds or
    # evaluations happened to run.
    group_means = {}
    for g, bs in group_boot.items():
        pick = rng.integers(0, len(bs), (args.n_boot, len(bs)))
        group_means[g] = {m: np.array([np.mean([bs[e][m][d] for e in pick[d]])
                                       for d in range(args.n_boot)]) for m in METRICS}
    summary = {}
    print("\nGroup means (refit; GENASYS: best-dev team per seed), bootstrap 95% CI:")
    for g in group_means:
        picked = [r for r in results if r["group"] == g and r["picked"]]
        summary[g] = {m: dict(mean=float(np.mean([r["refit"][m] for r in picked])),
                              ci=ci(group_means[g][m]), n=len(picked)) for m in METRICS}
        print(f"  {g:8s} n={len(picked):2d}  " + "  ".join(
            f"{m} {summary[g][m]['mean']:.3f} [{summary[g][m]['ci'][0]:.3f}, "
            f"{summary[g][m]['ci'][1]:.3f}]" for m in METRICS))
    pairs = {}
    print("\nPaired differences (row minus column), bootstrap 95% CI; excludes 0 = real:")
    groups = list(group_means)
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            pairs[f"{a} - {b}"] = {}
            for m in METRICS:
                diff = group_means[a][m] - group_means[b][m]
                point = summary[a][m]["mean"] - summary[b][m]["mean"]
                pairs[f"{a} - {b}"][m] = dict(diff=float(point), ci=ci(diff))
                print(f"  {a} - {b}  {m} {point:+.3f} [{ci(diff)[0]:+.3f}, {ci(diff)[1]:+.3f}]")

    json.dump(dict(n_boot=args.n_boot, n_folds=args.n_folds, entries=results,
                   groups=summary, pairs=pairs), open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
