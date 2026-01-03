#!/bin/bash

# Extended Thinking/Reasoning evaluation script with custom chat template
# Evaluates on commonsense, reasoning, and knowledge benchmarks
# Usage: ./eval_think_more.sh --model <model_path> [options]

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
TASKS="arc_challenge,arc_easy,hellaswag,truthfulqa_mc2,openbookqa,winogrande,piqa,boolq"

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
        --tasks)
            TASKS="$2"
            shift 2
            ;;
        --chat_template)
            CHAT_TEMPLATE="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: ./eval_think_more.sh --model <model_path> [--tp 4] [--max_gen_toks 2048] [--max_model_len 32768] [--dtype bfloat16] [--batch_size auto] [--output_dir results] [--project lm-eval-harness-integration] [--tasks arc_challenge,arc_easy,...] [--chat_template path/to/template.jinja]"
            exit 1
            ;;
    esac
done

# Check if model is provided
if [ -z "$MODEL" ]; then
    echo "Error: --model is required"
    echo "Usage: ./eval_think_more.sh --model <model_path> [--tp 4] [--max_gen_toks 2048] [--max_model_len 32768]"
    exit 1
fi

# Extract model name for output directory
MODEL_NAME=$(basename "$MODEL")
OUTPUT_PATH="${OUTPUT_DIR}/${MODEL_NAME}-think-more"

echo "=========================================="
echo "Extended Thinking/Reasoning Evaluation"
echo "=========================================="
echo "Model: $MODEL"
echo "Tasks: $TASKS"
echo "Tensor Parallel: $TP"
echo "Max Gen Tokens: $MAX_GEN_TOKS"
echo "Max Model Length: $MAX_MODEL_LEN"
echo "Chat Template: $CHAT_TEMPLATE"
echo "Output: $OUTPUT_PATH"
echo "W&B Project: $PROJECT"
echo "=========================================="

lm_eval --model vllm \
    --model_args pretrained="$MODEL",dtype="$DTYPE",max_gen_toks="$MAX_GEN_TOKS",tensor_parallel_size="$TP",max_model_len="$MAX_MODEL_LEN",chat_template="$CHAT_TEMPLATE" \
    --tasks "$TASKS" \
    --num_fewshot 0 \
    --batch_size "$BATCH_SIZE" \
    --apply_chat_template \
    --log_samples \
    --output_path "$OUTPUT_PATH" \
    --wandb_args project="$PROJECT"

echo "=========================================="
echo "Done! Results saved to: $OUTPUT_PATH"
echo "=========================================="
