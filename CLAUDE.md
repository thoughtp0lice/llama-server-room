# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A toolkit for running llama.cpp models locally. It provides:
- Shell wrappers (`bin/`) for `llama-server` and `llama-cli` with auto-pull from HuggingFace
- A Python helper (`llama_model.py`) for resolving model paths and downloading GGUFs
- A GGUF creation script (`create_gguf.sh`) that converts HF checkpoints or downloads pre-built GGUFs
- `llama_cpp_llm.py` — a Python class (`LlamaCppLLM`) that manages a `llama-server` subprocess and queries it via HTTP

## Environment setup

```bash
uv sync          # install dependencies into .venv
source .venv/bin/activate
```

Requires Python ≥ 3.13. `llama-server`, `llama-cli`, `llama-gguf-split`, and `llama-quantize` must be on `PATH` (from a llama.cpp build).

## Common commands

```bash
# List all known models
python llama_model.py list

# Resolve a model's local GGUF path
python llama_model.py path qwen3:14b-q8_0 ~/gguf_models

# Download a model from HuggingFace
python llama_model.py pull qwen3:14b-q8_0 ~/gguf_models
# or via the wrapper:
bin/my-llama-pull qwen3:14b-q8_0

# Start llama-server for a model (auto-pulls if missing)
bin/my-llama-server qwen3:14b-q8_0
bin/my-llama-server qwen3:14b-q8_0 --port=8081 -np 4

# Interactive CLI chat
bin/my-llama-cli qwen3:14b-q8_0

# Create a GGUF from HF Hub or local raw checkpoint
./create_gguf.sh qwen3:32b-q8_0
./create_gguf.sh qwen3:14b-q4_k_m --raw_dir=/root/raw_models
./create_gguf.sh --lora=/path/to/checkpoint-60
```

Key env vars for the `bin/` scripts: `GGUF_DIR` (default `~/gguf_models`), `GPU_LAYERS` (default `-1`/full GPU for server, `99` for CLI), `CONTEXT`, `PORT`.

`my-llama-server` also starts the [Brave Search MCP server](https://github.com/brave/brave-search-mcp-server) automatically when `BRAVE_API_KEY` is set. It runs in HTTP mode on port 9278 (`BRAVE_MCP_PORT`) and enables `--webui-mcp-proxy` on llama-server. Add `http://localhost:9278/mcp` in the web UI under Settings → MCP Servers. Disable with `--no-brave-mcp` or `NO_BRAVE_MCP=1`.

## Model string format

```
model_type:model_tag-quant_type[@extra_tag]
```

Examples: `qwen3:14b-q8_0`, `qwen3-thinking:32b-q4_k_m`, `qwen3:14b-q8_0@mytag`

Appending `-thinking` to the model type sets `thinking=True`, which is passed to `apply_chat_template(enable_thinking=True)`.

## Architecture

### Model registry (`config/models/*.json`)

Each file defines one model family. Structure:
```json
{
  "model_tag": {
    "quant_type": {
      "repo": "hf-org/repo-name",
      "tokenizer": "hf-org/tokenizer-name",
      "file": ["filename.gguf"],
      "end_thinking_token": "</think>",   // optional
      "extra_server_args": "--no-jinja"   // optional, forwarded to llama-server/cli
    }
  }
}
```

`llama_model.py` loads these JSON files at runtime. **This is the authoritative registry** — `llama_cpp_llm.py` contains a duplicate hardcoded `MODEL_MAP` dict that is now superseded by the JSON-based approach in `llama_model.py`.

### `llama_model.py`

Standalone script (no project imports needed). Implements `get_model_info`, `get_model_path`, `download_model`, `list_models`, and a CLI (`path`/`info`/`pull`/`list` subcommands). Used directly by `bin/` scripts.

### `llama_cpp_llm.py` (`LlamaCppLLM`)

A Python class that:
1. Starts `llama-server` as a subprocess on an auto-selected port
2. Polls `/health` until the server is ready
3. Sends generation requests to `/completion`
4. Supports a two-phase "reasoning budget" generation: runs phase 1 with `n_predict=reasoning_budget`, injects `end_thinking_token` if the model was cut off, then runs phase 2 unconstrained
5. Retries on `ConnectionError` (up to 3 times), restarting the server between attempts
6. Cleans up the server process via `atexit` and SIGTERM/SIGKILL

`query()` takes a chat list, sample size, and options dict; returns `(completions, {"perplexity": [...]})`.

Note: `llama_cpp_llm.py` still imports from `config.macros`, `custom_logging`, and `.base_llm` — these appear to be from a larger parent project not present in this repo.

### GGUF path layout

```
$GGUF_DIR/<model_type>/<model_tag>/<model_type>-<model_tag>-<quant_type>.gguf
```

Example: `~/gguf_models/qwen3/14b/qwen3-14b-q8_0.gguf`

## Adding a new model

1. Create or update `config/models/<model_type>.json` following the schema above.
2. If the model needs a non-standard chat template, add `"extra_server_args": "--no-jinja --chat-template chatml"`.
3. Set `"repo": "n/a"` and `"file": ["n/a"]` for models without a public HF GGUF (local-only; use `create_gguf.sh` to build).
