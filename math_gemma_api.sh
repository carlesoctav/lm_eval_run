#!/bin/bash

# Math evaluation script for Gemma API (zero-shot CoT)
# Usage: ./math_gemma_api.sh --api_key <your_api_key>

set -e

# Default values
API_KEY=""
MODEL="gemini-1.5-flash"
BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
MAX_GEN_TOKS=2048
BATCH_SIZE=1
NUM_CONCURRENT=1
OUTPUT_DIR="results"
PROJECT="lm-eval-harness-integration"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --api_key)
            API_KEY="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --base_url)
            BASE_URL="$2"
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
        --num_concurrent)
            NUM_CONCURRENT="$2"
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
        *)
            echo "Unknown option: $1"
            echo "Usage: ./math_gemma_api.sh --api_key <key> [--model gemini-1.5-flash] [--max_gen_toks 2048] [--num_concurrent 4] [--project lm-eval-harness-integration]"
            exit 1
            ;;
    esac
done

# Check if API key is provided
if [ -z "$API_KEY" ]; then
    # Check environment variable
    if [ -z "$OPENAI_API_KEY" ]; then
        echo "Error: --api_key is required or set OPENAI_API_KEY environment variable"
        echo "Usage: ./math_gemma_api.sh --api_key <your_google_ai_api_key>"
        exit 1
    fi
else
    export OPENAI_API_KEY="$API_KEY"
fi

# Extract model name for output directory
MODEL_NAME=$(echo "$MODEL" | tr '/' '_')
OUTPUT_PATH="${OUTPUT_DIR}/${MODEL_NAME}-api"

echo "=========================================="
echo "Math Evaluation (Zero-shot CoT) - Gemma API"
echo "=========================================="
echo "Model: $MODEL"
echo "Base URL: $BASE_URL"
echo "Tasks: gsm8k_cot_zeroshot, minerva_math500_cot_zeroshot"
echo "Output: $OUTPUT_PATH"
echo "W&B Project: $PROJECT"
echo "=========================================="

lm_eval --model gemini-chat-completions \
    --model_args model="$MODEL",base_url="$BASE_URL",tokenizer_backend=None,tokenized_requests=False,max_gen_toks="$MAX_GEN_TOKS",num_concurrent="$NUM_CONCURRENT" \
    --tasks gsm8k_cot_zeroshot minerva_math500_cot_zeroshot \
    --num_fewshot 0 \
    --batch_size "$BATCH_SIZE" \
    --apply_chat_template \
    --log_samples \
    --output_path "$OUTPUT_PATH" \
    --wandb_args project="$PROJECT"

echo "=========================================="
echo "Done! Results saved to: $OUTPUT_PATH"
echo "=========================================="
