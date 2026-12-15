#!/usr/bin/env bash
# Cross-compile the AX650 C++ runtime (hybrid: ORT CPU + AX NPU head).
set -euo pipefail
CPP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${CPP_DIR}/.." && pwd)"
BUILD_DIR="${CPP_DIR}/build/ax650"
TOOLCHAIN_ROOT="${TOOLCHAIN_ROOT:-/ai_data/AX615/hy/workspace/third_party/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu}"
BSP_DIR="${BSP_DIR:-/ai_data/AX615/hy/workspace/third_party/ax650n_bsp_sdk/msp/out}"
CXX="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-g++"
CC="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-gcc"
STRIP="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-strip"

if [[ ! -f "${BSP_DIR}/include/ax_engine_api.h" ]]; then
  echo "ERROR: AX650 BSP not found: ${BSP_DIR}" >&2
  exit 2
fi
if [[ ! -f "${CPP_DIR}/third_party/onnxruntime/lib/libonnxruntime.so" ]]; then
  echo "ERROR: put libonnxruntime.so (aarch64) in cpp/third_party/onnxruntime/lib" >&2
  exit 2
fi

rm -rf "$BUILD_DIR" && mkdir -p "$BUILD_DIR"
cmake -S "$CPP_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux \
  -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER="${CC}" \
  -DCMAKE_CXX_COMPILER="${CXX}" \
  -DBSP_DIR="${BSP_DIR}" \
  -DORT_DIR="${CPP_DIR}/third_party/onnxruntime" \
  -DTOOLCHAIN_LIB="${TOOLCHAIN_ROOT}/aarch64-none-linux-gnu/lib64"
cmake --build "$BUILD_DIR" -j"$(nproc)"
mkdir -p "${ROOT}/bin"
cp "$BUILD_DIR/paradee_ax650" "${ROOT}/bin/paradee_ax650"
"${STRIP}" --strip-unneeded "${ROOT}/bin/paradee_ax650" || true
echo "Built: ${ROOT}/bin/paradee_ax650"
