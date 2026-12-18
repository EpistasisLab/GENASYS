#!/usr/bin/env bash
#
# Load every model onto its servers once and keep it there, so no run waits on a load.
# Run after the Ollama servers start and before submitting:
#
#   ./warm_servers.sh
#
# Reads servers.json for where each model lives and Experiment/model_config_local.json for the
# num_ctx its runs request. Ollama reloads a model whose context size changes, so a
# model warmed at the default size would load again on its first real call. Each model
# is loaded with keep_alive -1 (resident until the server stops), and so is the RAG
# embedder on every server. Ends with each server's /api/ps, flagging any model that
# is not fully in GPU memory.
#
set -u
cd "$(dirname "$0")" || exit 1
CONFIG="${CONFIG:-Experiment/model_config_local.json}"
EMBEDDER="${EMBEDDER:-mxbai-embed-large:latest}"

# One line per resident model, from a server's /api/ps on stdin.
PS_TABLE=$(cat <<'PY'
import json, sys
for m in json.load(sys.stdin).get("models", []):
    gb = lambda b: f"{b / 1e9:.1f} GB"
    flag = "" if m["size_vram"] >= m["size"] else "   <- NOT fully on GPU"
    print(f"  {m['name']:28} {gb(m['size']):>9} total, {gb(m['size_vram']):>9} on GPU, "
          f"ctx {m.get('context_length', '?')}{flag}")
PY
)

# One "server model num_ctx" line per copy of each model.
plan=$(python - "$CONFIG" servers.json <<'PY'
import json, sys
models = json.load(open(sys.argv[1]))["models"]
placement = json.load(open(sys.argv[2]))["models"]
for model, servers in placement.items():
    ctx = models[model]["param_space"]["num_ctx"][0]
    for server in servers:
        print(server, model, ctx)
PY
) || exit 1

fail=0
while read -r server model ctx; do
    started=$(date +%s)
    reply=$(curl -sS -m 900 "$server/api/generate" \
        -d "{\"model\":\"$model\",\"keep_alive\":-1,\"options\":{\"num_ctx\":$ctx}}" 2>&1)
    if echo "$reply" | grep -q '"error"\|curl:'; then
        echo "  FAIL  $model on $server: $reply"
        fail=$((fail + 1))
    else
        echo "  OK    $model on $server ($(( $(date +%s) - started )) s)"
    fi
done <<< "$plan"

for server in $(echo "$plan" | awk '{print $1}' | sort -u); do
    curl -sS -m 300 "$server/api/embed" \
        -d "{\"model\":\"$EMBEDDER\",\"input\":\"warm\",\"keep_alive\":-1}" > /dev/null \
        && echo "  OK    $EMBEDDER on $server" \
        || { echo "  FAIL  $EMBEDDER on $server"; fail=$((fail + 1)); }
done

echo
echo "=== resident models (size_vram below size means part of it runs on CPU) ==="
for server in $(echo "$plan" | awk '{print $1}' | sort -u); do
    echo "$server"
    curl -sS -m 10 "$server/api/ps" | python -c "$PS_TABLE"
done

echo
[ "$fail" -eq 0 ] && echo "ALL WARM" || echo "WARM FAILED: $fail load(s)"
exit "$fail"
