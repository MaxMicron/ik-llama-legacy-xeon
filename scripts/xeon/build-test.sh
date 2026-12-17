#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
build=${1:-$root/build-sandybridge}
cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_SANDYBRIDGE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=ON
cmake --build "$build" --parallel "${JOBS:-3}" --target llama-bench llama-cli llama-server \
    test-sandybridge test-mamba2 test-sampling-history test-ngram-cache test-cpu-affinity
ctest --test-dir "$build" --output-on-failure \
    -R '^(sandybridge|test-(mamba2|sampling-history|ngram-cache|cpu-affinity))$'
"$root/scripts/xeon/check-isa.sh" "$build"/bin/{llama-cli,llama-bench,llama-server,test-sandybridge}
if command -v qemu-x86_64 >/dev/null; then
    qemu-x86_64 -cpu SandyBridge "$build/bin/test-sandybridge"
fi
