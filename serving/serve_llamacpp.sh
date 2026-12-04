#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/qwen2.5-1.5b-sql-q4_k_m.gguf}"
PORT="${2:-8080}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/.cache/llama.cpp}"

if [ ! -f "$MODEL_PATH" ]; then
  echo "Model not found: $MODEL_PATH"
  echo "See KAGGLE_INSTRUCTIONS.md to train & download the GGUF file."
  exit 1
fi

if [ ! -x "$LLAMA_DIR/build/bin/llama-server" ]; then
  echo "Building llama.cpp server (CPU)..."
  git clone --depth=1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR" || true
  cmake -B "$LLAMA_DIR/build" "$LLAMA_DIR"
  cmake --build "$LLAMA_DIR/build" --target llama-server -j"$(nproc)"
fi

echo "Starting llama-server on http://127.0.0.1:${PORT}/v1 ..."
exec "$LLAMA_DIR/build/bin/llama-server" -m "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" -c 2048 -t "$(nproc)"

