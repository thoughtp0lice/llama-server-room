#!/bin/bash
#
# Create GGUF model files from either HuggingFace Hub, local raw HF checkpoints,
# or LoRA fine-tuned checkpoints (produces a LoRA adapter GGUF for use with llama.cpp
# --lora flag alongside the base model GGUF).
# Supports both LLM and embedding models (use --embedding flag for embedding models).
#
# Usage:
#   ./create_gguf.sh <model_name> [--gguf_dir=...] [--raw_dir=...] [--embedding]
#   ./create_gguf.sh --lora=<checkpoint_dir> [--lora_quant=...]
#
# Examples:
#   ./create_gguf.sh qwen3:32b-q8_0
#   ./create_gguf.sh qwen3:14b-q4_k_m_pre_final --raw_dir=/root/raw_models
#   ./create_gguf.sh qwen3-embedding:0.6b-q8_0 --embedding
#   ./create_gguf.sh --lora=/workspce/_model_real/my-run/checkpoint-60
#   ./create_gguf.sh --lora=/workspce/_model_real/my-run/checkpoint-60 --lora_quant=f16

set -e

# Default paths
GGUF_DIR="${GGUF_DIR:-/root/gguf_models}"
RAW_DIR="${RAW_DIR:-/root/raw_models}"
LLAMA_CPP_PATH="${LLAMA_CPP_PATH:-/root/llama.cpp}"
KEEP_F16="${KEEP_F16:-false}"
EMBEDDING="${EMBEDDING:-false}"
LORA_PATH=""
LORA_QUANT="${LORA_QUANT:-q8_0}"
RUN_TEST="false"
TEST_BATCH_SIZE=3
TEST_NUM_SAMPLES=2
TEST_CTX_PER_SLOT=8192
TEST_GPU_LAYERS="None"
TEST_REASONING_BUDGET="None"

# Parse arguments
MODEL_NAME=""
for arg in "$@"; do
    case $arg in
        --gguf_dir=*)
            GGUF_DIR="${arg#*=}"
            ;;
        --raw_dir=*)
            RAW_DIR="${arg#*=}"
            ;;
        --llama_cpp_path=*)
            LLAMA_CPP_PATH="${arg#*=}"
            ;;
        --keep_f16)
            KEEP_F16="true"
            ;;
        --embedding)
            EMBEDDING="true"
            ;;
        --lora=*)
            LORA_PATH="${arg#*=}"
            ;;
        --lora_quant=*)
            LORA_QUANT="${arg#*=}"
            ;;
        --test)
            RUN_TEST="true"
            ;;
        --test_batch_size=*)
            TEST_BATCH_SIZE="${arg#*=}"
            ;;
        --test_num_samples=*)
            TEST_NUM_SAMPLES="${arg#*=}"
            ;;
        --test_ctx_per_slot=*)
            TEST_CTX_PER_SLOT="${arg#*=}"
            ;;
        --test_gpu_layers=*)
            TEST_GPU_LAYERS="${arg#*=}"
            ;;
        --test_reasoning_budget=*)
            TEST_REASONING_BUDGET="${arg#*=}"
            ;;
        -h|--help)
            echo "Usage: $0 <model_name> [options]"
            echo "       $0 --lora=<checkpoint_dir> [options]"
            echo ""
            echo "Options:"
            echo "  --gguf_dir=PATH            Directory to store GGUF files (default: $GGUF_DIR)"
            echo "  --raw_dir=PATH             Directory containing raw HF checkpoints (default: $RAW_DIR)"
            echo "  --llama_cpp_path=PATH      Path to llama.cpp repository (default: $LLAMA_CPP_PATH)"
            echo "  --keep_f16                 Keep intermediate F16 GGUF file after quantization"
            echo "  --embedding                Use embedding model registry instead of LLM registry"
            echo ""
            echo "LoRA options:"
            echo "  --lora=PATH                Path to LoRA checkpoint directory (creates LoRA adapter GGUF)"
            echo "                             Output is saved inside the checkpoint directory."
            echo "                             The adapter GGUF is used at runtime with the base model GGUF:"
            echo "                             llama-cli --model <base.gguf> --lora <lora-adapter.gguf>"
            echo "  --lora_quant=TYPE          Quantization for LoRA adapter (default: q8_0)"
            echo "                             Valid: f32, f16, bf16, q8_0, auto"
            echo ""
            echo "Batch test options (run after GGUF is ready):"
            echo "  --test                     Run a dummy_run benchmark after creating/confirming the GGUF"
            echo "  --test_batch_size=N        Number of prompts per batch (default: $TEST_BATCH_SIZE)"
            echo "  --test_num_samples=N       Samples per prompt (default: $TEST_NUM_SAMPLES)"
            echo "  --test_ctx_per_slot=N      Context tokens per slot (default: $TEST_CTX_PER_SLOT)"
            echo "  --test_gpu_layers=N        GPU layers for test server (default: $TEST_GPU_LAYERS)"
            echo "  --test_reasoning_budget=N  Reasoning budget tokens, or None (default: $TEST_REASONING_BUDGET)"
            exit 0
            ;;
        *)
            if [[ -z "$MODEL_NAME" && ! "$arg" =~ ^-- ]]; then
                MODEL_NAME="$arg"
            fi
            ;;
    esac
done

if [[ -z "$MODEL_NAME" && -z "$LORA_PATH" ]]; then
    echo "Error: model_name or --lora is required"
    echo "Usage: $0 <model_name> [--gguf_dir=...] [--raw_dir=...]"
    echo "       $0 --lora=<checkpoint_dir> [--lora_quant=...]"
    exit 1
fi

# Activate virtual environment if available
if [[ -n "$REPO_DIR" && -f "$REPO_DIR/.venv/bin/activate" ]]; then
    source "$REPO_DIR/.venv/bin/activate"
elif [[ -f "$HOME/gengxin/.venv/bin/activate" ]]; then
    source "$HOME/gengxin/.venv/bin/activate"
fi

# ============================================================
# LoRA mode: create a LoRA adapter GGUF from a PEFT checkpoint
# ============================================================
if [[ -n "$LORA_PATH" ]]; then
    ADAPTER_CONFIG="$LORA_PATH/adapter_config.json"
    if [[ ! -f "$ADAPTER_CONFIG" ]]; then
        echo "Error: adapter_config.json not found in: $LORA_PATH"
        exit 1
    fi

    OUTPUT_PATH="$LORA_PATH/lora-adapter-${LORA_QUANT}.gguf"

    echo "================================================"
    echo "Create LoRA Adapter GGUF"
    echo "================================================"
    echo "LoRA Path:         $LORA_PATH"
    echo "LoRA Quant:        $LORA_QUANT"
    echo "Output:            $OUTPUT_PATH"
    echo "llama.cpp Path:    $LLAMA_CPP_PATH"
    echo "================================================"

    if [[ -f "$OUTPUT_PATH" ]]; then
        echo "LoRA GGUF already exists: $OUTPUT_PATH"
        exit 0
    fi

    CONVERT_SCRIPT="$LLAMA_CPP_PATH/convert_lora_to_gguf.py"
    if [[ ! -f "$CONVERT_SCRIPT" ]]; then
        echo "Error: convert_lora_to_gguf.py not found at: $CONVERT_SCRIPT"
        exit 1
    fi

    # Validate lora_quant is a supported outtype for convert_lora_to_gguf.py
    case "${LORA_QUANT,,}" in
        f32|f16|bf16|q8_0|auto) ;;
        q4_k_m|q5_k_m|q6_k|q4_0|q5_0)
            echo "Warning: $LORA_QUANT is not supported for LoRA adapter GGUFs."
            echo "         LoRA adapters are small; using f16 instead."
            echo "         The base model GGUF handles the main quantization."
            LORA_QUANT="f16"
            OUTPUT_PATH="$LORA_PATH/lora-adapter-${LORA_QUANT}.gguf"
            echo "         Updated output: $OUTPUT_PATH"
            ;;
        *)
            echo "Error: Unknown lora_quant type: $LORA_QUANT"
            echo "       Valid: f32, f16, bf16, q8_0, auto"
            exit 1
            ;;
    esac

    source "$LLAMA_CPP_PATH/.venv/bin/activate"

    echo "[Convert] Converting LoRA checkpoint to GGUF..."
    python3 "$CONVERT_SCRIPT" \
        --outtype "$LORA_QUANT" \
        --outfile "$OUTPUT_PATH" \
        "$LORA_PATH"

    SIZE=$(du -h "$OUTPUT_PATH" | cut -f1)
    echo ""
    echo "Successfully created LoRA adapter GGUF: $OUTPUT_PATH ($SIZE)"
    echo ""
    echo "To use at inference time:"
    BASE_MODEL_ID=$(ADAPTER_CONFIG_PATH="$ADAPTER_CONFIG" python3 -c "import json,os; print(json.load(open(os.environ['ADAPTER_CONFIG_PATH']))['base_model_name_or_path'])" 2>/dev/null || echo "<base-model>")
    echo "  llama-cli --model <base-model.gguf> --lora \"$OUTPUT_PATH\""
    echo "  (Base model: $BASE_MODEL_ID)"
    echo ""
    echo "Done!"
    exit 0
fi

echo "================================================"
echo "Create GGUF Model"
echo "================================================"
echo "Model Name: $MODEL_NAME"
echo "GGUF Dir: $GGUF_DIR"
echo "Raw Dir: $RAW_DIR"
echo "llama.cpp Path: $LLAMA_CPP_PATH"
echo "Embedding: $EMBEDDING"
echo "================================================"

# Auto-detect model type if --embedding not explicitly set
if [[ "$EMBEDDING" == "false" ]]; then
    EMB_HAVE=$(python3 -c "from embedding.embedder.llama_cpp_embedder import LlamaCppEmbedder; print(LlamaCppEmbedder.have_model('$MODEL_NAME'))")
    LLM_HAVE=$(python3 -c "from llm_inference.llm.llama_cpp_llm import LlamaCppLLM; print(LlamaCppLLM.have_model('$MODEL_NAME'))")
    if [[ "$EMB_HAVE" == "True" && "$LLM_HAVE" != "True" ]]; then
        EMBEDDING="true"
        echo "Auto-detected embedding model: $MODEL_NAME"
    fi
fi

# Select Python class based on model type
if [[ "$EMBEDDING" == "true" ]]; then
    PY_CLASS="from embedding.embedder.llama_cpp_embedder import LlamaCppEmbedder as _Cls"
else
    PY_CLASS="from llm_inference.llm.llama_cpp_llm import LlamaCppLLM as _Cls"
fi

# Get model info from Python
MODEL_TYPE=$(python3 -c "$PY_CLASS; print(_Cls.get_gguf_info('$MODEL_NAME', '$GGUF_DIR', 'model_type'))")
MODEL_TAG=$(python3 -c "$PY_CLASS; print(_Cls.get_gguf_info('$MODEL_NAME', '$GGUF_DIR', 'model_tag'))")
QUANT_TYPE=$(python3 -c "$PY_CLASS; print(_Cls.get_gguf_info('$MODEL_NAME', '$GGUF_DIR', 'quant_type'))")
OUTPUT_PATH=$(python3 -c "$PY_CLASS; print(_Cls.get_gguf_info('$MODEL_NAME', '$GGUF_DIR', 'output_path'))")
HAS_REPO=$(python3 -c "$PY_CLASS; print(_Cls.get_gguf_info('$MODEL_NAME', '$GGUF_DIR', 'has_repo'))")

echo "Model Type: $MODEL_TYPE"
echo "Model Tag: $MODEL_TAG"
echo "Quant Type: $QUANT_TYPE"
echo "Output Path: $OUTPUT_PATH"
echo "Has Repo: $HAS_REPO"
echo ""

# Check if already exists
if [[ -f "$OUTPUT_PATH" ]]; then
    echo "GGUF file already exists: $OUTPUT_PATH"
    exit 0
fi

# Create output directory
mkdir -p "$(dirname "$OUTPUT_PATH")"

if [[ "$HAS_REPO" == "true" ]]; then
    # Download from HuggingFace Hub using existing method
    echo "[Download] Downloading from HuggingFace Hub..."
    python3 -c "$PY_CLASS; _Cls.download_model_gguf('$MODEL_NAME', '$GGUF_DIR')"
    echo "Successfully downloaded to: $OUTPUT_PATH"
else
    # Convert from local raw HF checkpoint
    echo "[Convert] Converting from local raw HF checkpoint..."

    RAW_MODEL_PATH="$RAW_DIR/$MODEL_TYPE/$MODEL_TAG"

    if [[ ! -d "$RAW_MODEL_PATH" ]]; then
        echo "Error: Raw model directory not found: $RAW_MODEL_PATH"
        exit 1
    fi

    if [[ ! -f "$RAW_MODEL_PATH/config.json" ]]; then
        echo "Error: No config.json found in $RAW_MODEL_PATH"
        exit 1
    fi

    echo "Found raw model at: $RAW_MODEL_PATH"

    # Step 1: Convert to F16 GGUF
    F16_PATH="$(dirname "$OUTPUT_PATH")/$(basename "$OUTPUT_PATH" .gguf)-f16.gguf"
    source "$LLAMA_CPP_PATH/.venv/bin/activate"
    CONVERT_SCRIPT="$LLAMA_CPP_PATH/convert_hf_to_gguf.py"

    if [[ ! -f "$CONVERT_SCRIPT" ]]; then
        echo "Error: convert_hf_to_gguf.py not found at: $CONVERT_SCRIPT"
        exit 1
    fi

    echo "[Step 1/2] Converting to F16 GGUF: $F16_PATH"
    python3 "$CONVERT_SCRIPT" "$RAW_MODEL_PATH" \
        --outfile "$F16_PATH" \
        --outtype f16

    # Step 2: Quantize to target format
    # Extract base quant type (remove _pre_*, _ckpt* suffixes)
    BASE_QUANT=$(echo "$QUANT_TYPE" | sed -E 's/_pre_.*//; s/_ckpt.*//')

    case "${BASE_QUANT,,}" in
        q8_0)   LLAMA_QUANT="Q8_0" ;;
        q4_k_m) LLAMA_QUANT="Q4_K_M" ;;
        q5_k_m) LLAMA_QUANT="Q5_K_M" ;;
        q4_0)   LLAMA_QUANT="Q4_0" ;;
        q5_0)   LLAMA_QUANT="Q5_0" ;;
        q6_k)   LLAMA_QUANT="Q6_K" ;;
        f16)    LLAMA_QUANT="F16" ;;
        *)
            echo "Error: Unknown quantization type: $BASE_QUANT"
            exit 1
            ;;
    esac

    if [[ "$LLAMA_QUANT" == "F16" ]]; then
        mv "$F16_PATH" "$OUTPUT_PATH"
    else
        echo "[Step 2/2] Quantizing to $LLAMA_QUANT: $OUTPUT_PATH"
        llama-quantize "$F16_PATH" "$OUTPUT_PATH" "$LLAMA_QUANT"

        if [[ "$KEEP_F16" != "true" && -f "$F16_PATH" ]]; then
            rm "$F16_PATH"
        fi
    fi

    SIZE=$(du -h "$OUTPUT_PATH" | cut -f1)
    echo "Successfully created $LLAMA_QUANT GGUF: $OUTPUT_PATH ($SIZE)"
fi

echo ""
echo "Done!"

# ============================================================
# Optional batch test: start the server and run dummy_run
# ============================================================
if [[ "$RUN_TEST" == "true" && "$EMBEDDING" != "true" && -z "$LORA_PATH" ]]; then
    echo "================================================"
    echo "Batch Test"
    echo "  Model:             $MODEL_NAME"
    echo "  batch_size:        $TEST_BATCH_SIZE"
    echo "  num_samples:       $TEST_NUM_SAMPLES"
    echo "  ctx_per_slot:      $TEST_CTX_PER_SLOT"
    echo "  gpu_layers:        $TEST_GPU_LAYERS"
    echo "  reasoning_budget:  $TEST_REASONING_BUDGET"
    echo "================================================"
    python -m llm_inference.llm.llama_cpp_llm \
        --model="$MODEL_NAME" \
        --gguf_dir="$GGUF_DIR" \
        --gpu_layers="$TEST_GPU_LAYERS" \
        --ctx_per_slot="$TEST_CTX_PER_SLOT" \
        --batch_size="$TEST_BATCH_SIZE" \
        --num_samples="$TEST_NUM_SAMPLES" \
        --reasoning_budget="$TEST_REASONING_BUDGET" \
        dummy_run
    echo ""
    echo "Batch test complete."
fi
