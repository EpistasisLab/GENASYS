#!/bin/bash
#SBATCH --job-name=Base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH -p preemptable,defq
#SBATCH --time=7-00:00:00
#SBATCH --output=Logs/baseline_%j.out
#SBATCH --error=Logs/baseline_%j.err
#
# The comparison runs for GENASYS, through baseline_runner.py (no evolution):
#   EXPERIMENT=full    the full team, one model on its defaults: 1 team x 10 evaluations
#   EXPERIMENT=single  the single agent, the same: 1 team x 10 evaluations
#                      (the model is servers_155.json's, or MODEL at ENDPOINT, e.g.
#                      MODEL=qwen4 ENDPOINT=http://172.21.0.155:11434)
#   EXPERIMENT=random  the random control, the 8-model pool as in the mixed GENASYS runs:
#                      50 random teams x 1 evaluation
# Every evaluation is scored on the same holdout as the GENASYS runs (split_seed 42).
# Served from .155 as servers_155.json places it; the three can run at once.
#
# Submit from the repo root:
#
#   mkdir -p Logs
#   EXPERIMENT=full SEED=0 sbatch --job-name=B_full submit_baselines.sbatch
#
# Runs go to Experiments/<NAME>/<EXPERIMENT>/seed<SEED>/ (NAME defaults to baselines).

set -euo pipefail

set +u
source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-apex}"
set -u

cd "$SLURM_SUBMIT_DIR"
[ -f baseline_runner.py ] || { echo "ERROR: no baseline_runner.py in $SLURM_SUBMIT_DIR; submit from the repo root" >&2; exit 1; }
echo "repo: $(pwd)  commit: $(git log -1 --format=%h 2>/dev/null || echo unknown)"

EXPERIMENT="${EXPERIMENT:?set EXPERIMENT to full, single or random}"
SEED="${SEED:?set SEED}"
MASTER=Experiment/model_config_local.json
PLACEMENT=servers_155.json
# POP_SIZE and EVAL_CNT override these only for a smoke test (with NAME=smoke).
case "$EXPERIMENT" in
    full|single) POP_SIZE="${POP_SIZE:-1}";  EVAL_CNT="${EVAL_CNT:-10}" ;;
    random)      POP_SIZE="${POP_SIZE:-50}"; EVAL_CNT="${EVAL_CNT:-1}" ;;
    *) echo "ERROR: EXPERIMENT must be full, single or random, not $EXPERIMENT" >&2; exit 1 ;;
esac

SAVE="Experiments/${NAME:-baselines}/$EXPERIMENT/seed$SEED"
if [ -e "$SAVE/runs" ]; then
    echo "ERROR: $SAVE already holds a run; move it aside (mv $SAVE ${SAVE}_old) and resubmit" >&2
    exit 1
fi
mkdir -p "$SAVE"
CONFIG="$SAVE/model_config.json"

# The master entries this experiment uses, each pointed at its .155 server. The fixed
# teams drop temperature from param_space, so every agent runs on its model's defaults;
# the random control keeps the master's param_space, as the GENASYS runs do.
# NUM_CTX, if set, replaces every model's num_ctx (the single agent overflows 32k), and
# TIME_LIMIT the master's team_time_limit_s.
# MODEL and ENDPOINT, if both set, replace the placement: that one model at that URL.
python - "$MASTER" "$PLACEMENT" "$EXPERIMENT" "$CONFIG" "${NUM_CTX:-}" "${TIME_LIMIT:-}" "${MODEL:-}" "${ENDPOINT:-}" <<'PY'
import json, sys
master, placement, experiment, dest, num_ctx, time_limit, model, endpoint = sys.argv[1:]
cfg = json.load(open(master))
if bool(model) != bool(endpoint):
    sys.exit("ERROR: set MODEL and ENDPOINT together")
servers = {model: endpoint} if model else json.load(open(placement))[experiment]
missing = sorted(set(servers) - set(cfg["models"]))
if missing:
    sys.exit(f"ERROR: {missing} are placed in {placement} but not in {master}")
models = {}
for name, url in servers.items():
    entry = dict(cfg["models"][name], endpoint=url)
    if experiment != "random":
        entry["param_space"] = {k: v for k, v in entry["param_space"].items()
                                if k != "temperature"}
    if num_ctx:
        entry["param_space"] = dict(entry["param_space"], num_ctx=[int(num_ctx)])
    models[name] = entry
cfg["models"] = models
if time_limit:
    cfg["team_time_limit_s"] = int(time_limit)
json.dump(cfg, open(dest, "w"), indent=2)
PY

echo "experiment $EXPERIMENT  model ${MODEL:-placement}  seed $SEED  pop $POP_SIZE  eval_cnt $EVAL_CNT  num_ctx ${NUM_CTX:-master}  time_limit ${TIME_LIMIT:-master}  config $CONFIG  host $(hostname)"

for url in $(python -c 'import json,sys; print(" ".join(sorted({e["endpoint"] for e in json.load(open(sys.argv[1]))["models"].values()})))' "$CONFIG"); do
    curl -s -m 10 "$url/api/tags" > /dev/null || { echo "ERROR: $url unreachable" >&2; exit 1; }
    echo "  $url reachable"
done

if [ -z "${OLLAMA_EMBEDDING_URL:-}" ]; then
    OLLAMA_EMBEDDING_URL=$(python -c 'import json,sys; m=json.load(open(sys.argv[1]))["models"]; print([m[k]["endpoint"] for k in sorted(m) if m[k].get("provider")=="ollama"][0])' "$CONFIG")
    export OLLAMA_EMBEDDING_URL
fi
echo "  embedder: $OLLAMA_EMBEDDING_URL"

export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"

# The task, split, folds, XGBoost seed and the (unused) mutation settings are fixed in
# baseline_runner.py's SHARED_SETTINGS, equal to runner.py's ea_config.
python baseline_runner.py \
    --team "$EXPERIMENT" \
    --seed "$SEED" \
    --pop_size "$POP_SIZE" \
    --gens 0 \
    --eval_cnt "$EVAL_CNT" \
    --csv_path test_data/cohort_v1_latest_no_PHI.csv \
    --prompt_dir Experiment/Default_Prompts \
    --catalog_path Experiment/Feature_Catalog/catalog.json \
    --model_config "$CONFIG" \
    --save_directory "$SAVE" \
    --cores "${CORES:-6}" \
    ${CHECK_MODELS:+--check_models $CHECK_MODELS}

echo "end: $(date)"
