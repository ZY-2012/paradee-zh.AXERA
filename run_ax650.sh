#!/usr/bin/env bash
# Paradee-zh 8M on AX650: C++ hybrid by default; Python hybrid with --python.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEXT="${1:-你好。}"
OUT="${2:-out.wav}"
shift 2 2>/dev/null || true

export LD_LIBRARY_PATH="$ROOT/lib:$ROOT/cpp/third_party/onnxruntime/lib:/soc/lib:/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PARADEE_ZH_EN_BACKEND="${PARADEE_ZH_EN_BACKEND:-espeak}"
MODEL_DIR="${MODEL_DIR:-}"
if [ -z "$MODEL_DIR" ] && [ -f /root/paradee_ax_models/head_h512.axmodel ]; then
  MODEL_DIR=/root/paradee_ax_models
fi

use_py=0
warm=0
args=()
for a in "$@"; do
  case "$a" in
    --python) use_py=1 ;;
    --warmup) warm=1 ;;
    *) args+=("$a") ;;
  esac
done

if [ "$use_py" = "1" ] || [ ! -x "$ROOT/bin/paradee_ax650" ]; then
  export PYTHONPATH="$ROOT/python:$ROOT/python/pylib:${PYTHONPATH:-}"
  [ "$warm" = "1" ] && args+=("--warmup")
  exec python3 "$ROOT/python/demo.py" "$TEXT" "$OUT" --model-dir "${MODEL_DIR:-$ROOT/models}" "${args[@]}"
fi

exec "$ROOT/bin/paradee_ax650" --text "$TEXT" --out "$OUT" --models "${MODEL_DIR:-$ROOT/models}" "${args[@]}"
