#!/bin/bash

# Pass@K Thinking/Reasoning evaluation script with custom chat template
# Uses gsm8k_pass{k} and minerva_math500_pass{k} task configs
# Usage: ./eval_think_at_k.sh --model <model_path> [options]

set -e

# Default values
MODEL=""
TP=4
MAX_GEN_TOKS=2048
MAX_MODEL_LEN=$((8192 * 4))
DTYPE="bfloat16"
BATCH_SIZE="auto"
OUTPUT_DIR="results"
PROJECT="lm-eval-harness-integration"
K=8
TEMPERATURE=""
TOP_P=""

# Get script directory for template path
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHAT_TEMPLATE="${SCRIPT_DIR}/templates/gemma3-new-think.jinja"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --tp)
            TP="$2"
            shift 2
            ;;
        --max_gen_toks)
            MAX_GEN_TOKS="$2"
            shift 2
            ;;
        --max_model_len)
            MAX_MODEL_LEN="$2"
            shift 2
            ;;
        --dtype)
            DTYPE="$2"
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
        --chat_template)
            CHAT_TEMPLATE="$2"
            shift 2
            ;;
        --k)
            K="$2"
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
            echo "Usage: ./eval_think_at_k.sh --model <model_path> [--tp 4] [--k 8|16|32|64] [--temperature 0.7] [--top_p 0.95] [--max_gen_toks 2048] [--max_model_len 32768] [--dtype bfloat16] [--batch_size auto] [--output_dir results] [--chat_template path/to/template.jinja]"
            exit 1
            ;;
    esac
done

# Check if model is provided
if [ -z "$MODEL" ]; then
    echo "Error: --model is required"
    echo "Usage: ./eval_think_at_k.sh --model <model_path> [--k 8|16|32|64]"
    exit 1
fi

# Validate K value
if [[ ! "$K" =~ ^(8|16|32|64)$ ]]; then
    echo "Error: --k must be one of: 8, 16, 32, 64"
    exit 1
fi

# Build tasks string based on K
TASKS="gsm8k_pass${K},minerva_math500_pass${K}"

# Build gen_kwargs if temperature or top_p specified
GEN_KWARGS=""
if [ -n "$TEMPERATURE" ] || [ -n "$TOP_P" ]; then
    GEN_KWARGS_PARTS=()
    if [ -n "$TEMPERATURE" ]; then
        GEN_KWARGS_PARTS+=("temperature=$TEMPERATURE")
    fi
    if [ -n "$TOP_P" ]; then
        GEN_KWARGS_PARTS+=("top_p=$TOP_P")
    fi
    GEN_KWARGS=$(IFS=,; echo "${GEN_KWARGS_PARTS[*]}")
fi

# Extract model name for output directory
MODEL_NAME=$(basename "$MODEL")
OUTPUT_PATH="${OUTPUT_DIR}/${MODEL_NAME}-think-pass-at-${K}"

echo "=========================================="
echo "Pass@${K} Thinking/Reasoning Evaluation (maj@${K})"
echo "=========================================="
echo "Model: $MODEL"
echo "Tasks: $TASKS"
echo "K (repeats): $K"
if [ -n "$TEMPERATURE" ]; then
    echo "Temperature: $TEMPERATURE (override)"
else
    echo "Temperature: 0.7 (default)"
fi
if [ -n "$TOP_P" ]; then
    echo "Top-P: $TOP_P (override)"
else
    echo "Top-P: 0.95 (default)"
fi
echo "Tensor Parallel: $TP"
echo "Max Gen Tokens: $MAX_GEN_TOKS"
echo "Max Model Length: $MAX_MODEL_LEN"
echo "Chat Template: $CHAT_TEMPLATE"
echo "Output: $OUTPUT_PATH"
echo "W&B Project: $PROJECT"
echo "=========================================="

# Build command
CMD="lm_eval --model vllm \
    --model_args pretrained=\"$MODEL\",dtype=\"$DTYPE\",max_gen_toks=\"$MAX_GEN_TOKS\",tensor_parallel_size=\"$TP\",max_model_len=\"$MAX_MODEL_LEN\",chat_template=\"$CHAT_TEMPLATE\" \
    --tasks \"$TASKS\" \
    --num_fewshot 0 \
    --batch_size \"$BATCH_SIZE\" \
    --apply_chat_template \
    --log_samples \
    --output_path \"$OUTPUT_PATH\" \
    --wandb_args project=\"$PROJECT\""

if [ -n "$GEN_KWARGS" ]; then
    CMD="$CMD --gen_kwargs $GEN_KWARGS"
fi

eval $CMD

echo "=========================================="
echo "Done! Results saved to: $OUTPUT_PATH"
echo "=========================================="
