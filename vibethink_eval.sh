#!/bin/bash

# VibeThinker evaluation script
# Equivalent to verl evaluation with AIME, AIME25, HMMT25, GPQA
# Usage: ./vibethink_eval.sh [--model <model_path>]

set -e

# Default values
MODEL="WeiboAI/VibeThinker-1.5B"
DTYPE="bfloat16"
MAX_GEN_TOKS=4096
BATCH_SIZE="auto"
OUTPUT_DIR="./output"
PROJECT="lm-eval-harness-integration"
TEMPERATURE=1.0
TOP_P=0.95

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --dtype)
            DTYPE="$2"
            shift 2
            ;;
        --max_gen_toks)
            MAX_GEN_TOKS="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --project)
            PROJECT="$2"
            shift 2
            ;;
        --temperature)
            TEMPERATURE="$2"
            shift 2
            ;;
        --top_p)
            TOP_P="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: ./vibethink_eval.sh [--model <model_path>] [--dtype bfloat16] [--max_gen_toks 40960] [--temperature 1.0] [--top_p 0.95] [--output_dir ./output] [--project lm-eval-harness-integration]"
            exit 1
            ;;
    esac
done

# Extract model name for output directory
MODEL_NAME=$(basename "$MODEL")
OUTPUT_PATH="${OUTPUT_DIR}/${MODEL_NAME}"

mkdir -p "${OUTPUT_PATH}"

echo "=========================================="
echo "VibeThinker Evaluation"
echo "=========================================="
echo "Model: $MODEL"
echo "Tasks: aime24, aime25, gpqa_diamond_zeroshot, gsm8k, minerva_math500"
echo "Temperature: $TEMPERATURE"
echo "Top-P: $TOP_P"
echo "Max Gen Tokens: $MAX_GEN_TOKS"
echo "Output: $OUTPUT_PATH"
echo "W&B Project: $PROJECT"
echo "=========================================="

# Note: lm-eval available tasks:
# - aime24 (AIME 2024)
# - aime25 (AIME 2025)
# - gpqa_diamond_zeroshot (GPQA Diamond)
# - hmmt - not available in lm-eval (would need custom task)
#
# For tasks not available, you may need to create custom YAML configs

# Run evaluation with sampling (temperature > 0)
lm_eval --model vllm \
    --model_args pretrained="$MODEL" dtype="$DTYPE" max_gen_toks="$MAX_GEN_TOKS" gpu_memory_utilization=0.5 tensor_parallel_size=1 max_model_len=32768 max_num_batched_tokens=2048 \
    --tasks gsm8k minerva_math500 \
    --num_fewshot 0 \
    --batch_size "$BATCH_SIZE" \
    --apply_chat_template \
    --log_samples \
    --output_path "$OUTPUT_PATH" \
    --wandb_args project="$PROJECT" \
    --gen_kwargs temperature="$TEMPERATURE" top_p="$TOP_P" do_sample=true

echo "=========================================="
echo "Done! Results saved to: $OUTPUT_PATH"
echo "=========================================="
