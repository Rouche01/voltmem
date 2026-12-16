#!/usr/bin/env bash
# Clone/pin DolphinBench upstream, create venv, link VoltMem harness modules.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$ROOT/../.." && pwd)"
UPSTREAM="$ROOT/upstream"
PIN_FILE="$ROOT/PIN"

REPO="$(awk -F= '/^REPO=/{print $2}' "$PIN_FILE")"
COMMIT="$(awk -F= '/^COMMIT=/{print $2}' "$PIN_FILE")"

if [[ ! -d "$UPSTREAM/.git" ]]; then
  echo "Cloning DolphinBench → $UPSTREAM"
  git clone --depth 1 "$REPO" "$UPSTREAM"
fi

CURRENT="$(git -C "$UPSTREAM" rev-parse HEAD)"
if [[ "$CURRENT" != "$COMMIT" ]]; then
  echo "Warning: upstream HEAD is $CURRENT (PIN expects $COMMIT)."
  echo "Re-clone or checkout the pinned commit if you need an exact match."
fi

echo "Creating venv at $ROOT/.venv"
python3 -m venv "$ROOT/.venv"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
python -m pip install -U pip
python -m pip install -r "$UPSTREAM/requirements.txt"
python -m pip install -e "$REPO_ROOT"

# Importable from upstream cwd for harness.runner adapter loading.
ln -sfn "$ROOT/voltmem_harness.py" "$UPSTREAM/voltmem_harness.py"
ln -sfn "$ROOT/voltmem_memory.py" "$UPSTREAM/voltmem_memory.py"

cat > "$UPSTREAM/run.offline.yaml" <<EOF
release: .
output: ../tmp/offline-smoke
adapter: voltmem_harness:BenchmarkHarness
options:
  mode: offline
  embeddings: false
  top_k: 8
EOF

cat > "$UPSTREAM/run.yaml" <<EOF
release: .
output: ../tmp/voltmem-full
adapter: voltmem_harness:BenchmarkHarness
options:
  mode: openai
  embeddings: true
  top_k: 8
  max_tool_rounds: 8
EOF

echo
echo "Setup complete."
echo "  Offline smoke:  $ROOT/scripts/smoke_local.py"
echo "  Official prep:  cd $UPSTREAM && source $ROOT/.venv/bin/activate && python -m harness.runner prepare --config run.offline.yaml"
echo "  Full paid run:  see README.md (requires --confirm-paid-calls + API keys)"
