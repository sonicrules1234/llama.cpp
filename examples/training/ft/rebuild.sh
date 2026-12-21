#!/bin/sh
# Persistent (non-tmpfs) builds for llama-ft. Safe to re-run after a reboot.
#   ./rebuild.sh cpu|cuda|all
set -e
cd "$(dirname "$0")/../../.."
what="${1:-all}"
if [ "$what" = "cpu" ] || [ "$what" = "all" ]; then
  cmake -S . -B ~/ft-builds/cpu  -DCMAKE_BUILD_TYPE=Release -DGGML_RPC=ON -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF
  cmake --build ~/ft-builds/cpu --target llama-ft -j"$(nproc)"
fi
if [ "$what" = "cuda" ] || [ "$what" = "all" ]; then
  cmake -S . -B ~/ft-builds/cuda -DCMAKE_BUILD_TYPE=Release -DGGML_RPC=ON -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF
  cmake --build ~/ft-builds/cuda --target llama-ft ggml-rpc-server -j"$(nproc)"
fi
