#!/usr/bin/env bash
# Convenience wrapper: runs generate.py for all 8 models in the paper.
# Uses the venv at the default location. Edit PY if different.

set -e
PY="/home/harshit2551/hallucination_exp/bin/python3"
HERE="$(dirname "$(readlink -f "$0")")"
cd "$HERE"

MODELS=(
  "meta-llama/Llama-3.1-8B-Instruct:llama_3.1_8b"
  "mistralai/Mistral-7B-Instruct-v0.3:mistral_7b_v0.3"
  "google/gemma-2-9b-it:gemma_2_9b"
  "microsoft/phi-4:phi_4_14b"
  "mistralai/Mistral-Small-24B-Instruct-2501:mistral_small_24b"
  "Qwen/Qwen2.5-7B-Instruct:qwen2.5_7b"
  "google/gemma-4-E4B-it:gemma_4_e4b"
  "allenai/OLMo-2-1124-7B-Instruct:olmo2_7b"
)

for entry in "${MODELS[@]}"; do
  MODEL="${entry%%:*}"
  SHORT="${entry##*:}"
  echo "=== $SHORT ($MODEL) ==="
  "$PY" generate.py --model "$MODEL" --short_name "$SHORT"
done
echo "All generations complete."
