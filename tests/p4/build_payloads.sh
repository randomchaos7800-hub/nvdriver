#!/bin/sh
# Build CUDA 11.8 Pascal guest workloads with a host CUDA toolkit and C compiler.
# Usage: sh tests/p4/build_payloads.sh [additional nvcc options]
# CUDA_HOME defaults to /usr/local/cuda. Override individual include/library
# locations for a split toolkit. Outputs default to target/p4-acceptance/bin.
set -eu

repo=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
out=${P4_PAYLOAD_DIR:-$repo/target/p4-acceptance/bin}
cuda=${CUDA_HOME:-/usr/local/cuda}
nvcc=${NVCC:-$cuda/bin/nvcc}
cc=${CC:-cc}
cudart_include=${CUDART_INCLUDE_DIR:-$cuda/include}
cudart_lib=${CUDART_LIB_DIR:-$cuda/lib64}
cublas_include=${CUBLAS_INCLUDE_DIR:-$cuda/include}
curand_include=${CURAND_INCLUDE_DIR:-$cuda/include}
math_lib=${CUDA_MATH_LIB_DIR:-$cuda/lib64}
mkdir -p "$out"

exec 9>"$out/.staging.lock"
flock 9

stage=$(mktemp -d "$out/.stage.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT

"$nvcc" "$@" -O2 -arch=sm_61 --cudart=static -I"$cudart_include" -L"$cudart_lib" \
    "$repo/tests/p4/p4_smoke.cu" -o "$stage/p4_smoke"
"$nvcc" "$@" -O2 -arch=sm_61 --cubin -I"$cudart_include" \
    "$repo/tests/hardware/native_hello.cu" -o "$stage/native_hello.sm61.cubin"
"$nvcc" "$@" -O3 -arch=sm_61 --cudart=static \
    -I"$cudart_include" -I"$cublas_include" -I"$curand_include" \
    -L"$cudart_lib" -L"$math_lib" "$repo/tools/cuda_llm_engine_parity.cu" \
    -lcublas -lcurand -o "$stage/cuda_llm_engine_parity"
"$cc" -O2 -Wall -Wextra "$repo/tools/cuda_parity_suite.c" -ldl \
    -o "$stage/cuda_parity_suite"
(
    cd "$stage"
    sha256sum p4_smoke native_hello.sm61.cubin cuda_llm_engine_parity cuda_parity_suite > SHA256SUMS
)
for item in p4_smoke native_hello.sm61.cubin cuda_llm_engine_parity cuda_parity_suite SHA256SUMS; do
    mv -f "$stage/$item" "$out/$item"
done
