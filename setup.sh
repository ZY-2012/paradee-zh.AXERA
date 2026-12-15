#!/usr/bin/env bash
# Check the AX650 package and print the expected layout.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ok=1
for f in models/subA.onnx models/subB1.onnx models/decoder_only.onnx \
         models/head_h512.axmodel models/head_h1024.axmodel models/config.json \
         lib/libonnxruntime.so.1; do
  if [ -f "$ROOT/$f" ]; then echo "  ok  $f"; else echo " MISS $f"; ok=0; fi
done
[ -x "$ROOT/bin/paradee_ax650" ] && echo "  ok  bin/paradee_ax650" || echo " MISS bin/paradee_ax650 (run cpp/build_ax650.sh)"
[ -d "$ROOT/python/pylib/misaki" ] && echo "  ok  python/pylib (G2P)" || echo " MISS python/pylib"
[ "$ok" = "1" ] || { echo "package incomplete"; exit 1; }
echo "OK: $ROOT"
