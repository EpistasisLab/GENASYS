#!/bin/bash
#SBATCH --job-name=Exp1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH -p defq
#SBATCH --time=7-00:00:00
#SBATCH --output=Logs/genasys_%A_%a.out
#SBATCH --error=Logs/genasys_%A_%a.err
#SBATCH --array=0-59%6
#
# Experiment 1: 60 GENASYS runs of 40 distinct teams each, the mixed pool of
# Experiment/model_config_local.json, at most 6 at once. Array tasks start in index order:
#   tasks  0-19  pop10    --pop_size 10 --gens 3   seeds   0-19
#   tasks 20-39  pop5     --pop_size 5  --gens 7   seeds 100-119
#   tasks 40-59  random   --pop_size 40 --gens 0   seeds 200-219
# Each task takes a free slot of 6, two per GPU group in servers.json (slots 0-1 group 0,
# 2-3 group 1, 4-5 group 2), and holds it until it ends, so a finished run frees its
# slot for the next task.
#
# Submit from the repo root:
#
#   mkdir -p Logs
#   sbatch submit_genasys.sbatch
#
# To leave a group out (e.g. its host is down), list the slots to use and match the
# array's %N to their count. Group 0 out:
#
#   SLOT_IDS="2 3 4 5" sbatch --array=<indices>%4 submit_genasys.sbatch
#
# Runs go to Experiments/<NAME>/<arm>/seed<SEED>/ (NAME defaults to exp1).

set -euo pipefail

set +u
source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-apex}"
set -u

cd "$SLURM_SUBMIT_DIR"
[ -f runner.py ] || { echo "ERROR: no runner.py in $SLURM_SUBMIT_DIR; submit from the repo root" >&2; exit 1; }
echo "repo: $(pwd)  commit: $(git log -1 --format=%h 2>/dev/null || echo unknown)"

MASTER=Experiment/model_config_local.json
PLACEMENT=servers.json
ARMS=(pop10 pop5 random)
POP_SIZES=(10 5 40)
GENS=(3 7 0)
SEED_BASES=(0 100 200)
RUNS_PER_ARM=20

i="$SLURM_ARRAY_TASK_ID"
a=$((i / RUNS_PER_ARM))
[ "$a" -lt "${#ARMS[@]}" ] || { echo "ERROR: task $i is past the last arm" >&2; exit 1; }
ARM="${ARMS[$a]}"
SEED=$((SEED_BASES[a] + i % RUNS_PER_ARM))

SAVE="Experiments/${NAME:-exp1}/$ARM/seed$SEED"
if [ -e "$SAVE/runs" ]; then
    echo "ERROR: $SAVE already holds a run; delete it and resubmit this task" >&2
    exit 1
fi
mkdir -p "$SAVE"

# Take the first free slot. flock releases it when this job ends, however it ends.
SLOTS="Experiments/${NAME:-exp1}/slots"
mkdir -p "$SLOTS"
SLOT=""
while [ -z "$SLOT" ]; do
    for s in ${SLOT_IDS:-0 1 2 3 4 5}; do
        exec 9>"$SLOTS/slot$s.lock"
        if flock -n 9; then SLOT=$s; break; fi
        exec 9>&-
    done
    [ -n "$SLOT" ] || sleep 30
done
GROUP=$((SLOT / 2))

# Every master entry, pointed at its copy for GROUP.
CONFIG="$SAVE/model_config.json"
python - "$MASTER" "$PLACEMENT" "$GROUP" "$CONFIG" <<'PY'
import json, sys
master, placement, group, dest = sys.argv[1:]
cfg = json.load(open(master))
servers = json.load(open(placement))["models"]
missing = sorted(set(cfg["models"]) - set(servers))
if missing:
    sys.exit(f"ERROR: {missing} are in {master} but not placed in {placement}")
cfg["models"] = {m: dict(e, endpoint=servers[m][int(group)]) for m, e in cfg["models"].items()}
json.dump(cfg, open(dest, "w"), indent=2)
PY

echo "task $i: $ARM  seed $SEED  pop ${POP_SIZES[$a]}  gens ${GENS[$a]}  slot $SLOT  group $GROUP  config $CONFIG  host $(hostname)"

for url in $(python -c 'import json,sys; print(" ".join(sorted({e["endpoint"] for e in json.load(open(sys.argv[1]))["models"].values()})))' "$CONFIG"); do
    # Python, not curl: curl on the nodes exits 43 against a reachable server.
    python -c 'import sys, urllib.request as u; u.urlopen(sys.argv[1] + "/api/tags", timeout=10)' "$url" \
        2>/dev/null || { echo "ERROR: $url unreachable" >&2; exit 1; }
    echo "  $url reachable"
done

if [ -z "${OLLAMA_EMBEDDING_URL:-}" ]; then
    OLLAMA_EMBEDDING_URL=$(python -c 'import json,sys; m=json.load(open(sys.argv[1]))["models"]; print([m[k]["endpoint"] for k in sorted(m) if m[k].get("provider")=="ollama"][0])' "$CONFIG")
    export OLLAMA_EMBEDDING_URL
fi
echo "  embedder: $OLLAMA_EMBEDDING_URL"

export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"

# eval_cnt, the task, split, folds, XGBoost seed and mutation settings are fixed in
# runner.py's ea_config. The holdout stays off; it is scored offline after all runs.
python runner.py \
    --seed "$SEED" \
    --pop_size "${POP_SIZES[$a]}" \
    --gens "${GENS[$a]}" \
    --csv_path test_data/cohort_v1_latest_no_PHI.csv \
    --prompt_dir Experiment/Default_Prompts \
    --catalog_path Experiment/Feature_Catalog/catalog.json \
    --model_config "$CONFIG" \
    --save_directory "$SAVE" \
    --cores "${CORES:-6}"

echo "end: $(date)"
