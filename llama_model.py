#!/usr/bin/env python3
"""
Standalone helper for llama.cpp model path resolution and downloading.
Used by bin/my-llama-* scripts.

Model configs live in config/models/<model_type>.json
Model string format:  model_type:model_tag-quant_type
  e.g.  qwen3:14b-q8_0
        qwen3-thinking:32b-q4_k_m
        qwen3:14b-q8_0@mytag
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Directory containing this file
_REPO_DIR = Path(__file__).parent
_MODELS_DIR = _REPO_DIR / "config" / "models"


def _load_model_map() -> dict:
    """Load all model configs from config/models/*.json."""
    model_map = {}
    for json_file in sorted(_MODELS_DIR.glob("*.json")):
        model_type = json_file.stem
        with open(json_file) as f:
            model_map[model_type] = json.load(f)
    return model_map


def get_model_info(model_name: str) -> dict:
    model_map = _load_model_map()

    model_name = model_name.split("$")[0]
    model_type = model_name.split(":")[0]

    thinking = False
    if model_type.endswith("-thinking"):
        thinking = True
        model_type = model_type[: -len("-thinking")]

    parts = model_name.split(":")
    if len(parts) != 2:
        sys.exit(f"Invalid model string {model_name!r}  expected format: model_type:tag-quant  e.g. qwen3:14b-q8_0")
    raw_tag_quant = parts[1]

    # Handle extra_tag: e.g. "14b-q8_0@mytag"
    if "@" in raw_tag_quant:
        quant_part = raw_tag_quant.split("-")[-1]
        quant_type, extra_tag = quant_part.split("@", 1)
        model_tag = raw_tag_quant[: -len(quant_part) - 1]
    else:
        quant_type = raw_tag_quant.split("-")[-1]
        extra_tag = None
        model_tag = raw_tag_quant[: -len(quant_type) - 1]

    if model_type not in model_map:
        sys.exit(f"Unknown model type: {model_type!r}  (add config/models/{model_type}.json)")
    if model_tag not in model_map[model_type]:
        sys.exit(f"Unknown tag {model_tag!r} for {model_type}  (check config/models/{model_type}.json)")
    if quant_type not in model_map[model_type][model_tag]:
        available = list(model_map[model_type][model_tag].keys())
        sys.exit(f"Unknown quant {quant_type!r} for {model_type}:{model_tag}  available: {available}")

    info = dict(model_map[model_type][model_tag][quant_type])
    info.update({"model_type": model_type, "model_tag": model_tag, "quant_type": quant_type, "thinking": thinking})
    if extra_tag:
        info["extra_tag"] = extra_tag
    return info


def get_model_path(model_name: str, gguf_dir: str) -> Path:
    info = get_model_info(model_name)
    file_name = f"{info['model_type']}-{info['model_tag']}-{info['quant_type']}"
    if "extra_tag" in info:
        file_name += f"@{info['extra_tag']}"
    return Path(gguf_dir) / info["model_type"] / info["model_tag"] / f"{file_name}.gguf"


def get_gguf_info(model_name: str, gguf_dir: str, field: str) -> str:
    info = get_model_info(model_name)
    if field == "output_path":
        return str(get_model_path(model_name, gguf_dir))
    elif field == "has_repo":
        has_repo = info.get("repo", "n/a") not in ("n/a", "")
        has_file = bool(info.get("file")) and info["file"][0] not in ("n/a", "")
        return "true" if (has_repo and has_file) else "false"
    elif field in info:
        return str(info[field])
    else:
        raise ValueError(f"Unknown field: {field!r}")


def download_model(model_name: str, gguf_dir: str) -> None:
    try:
        import huggingface_hub
    except ImportError:
        sys.exit("huggingface_hub is required: pip install huggingface-hub")

    if get_gguf_info(model_name, gguf_dir, "has_repo") != "true":
        sys.exit(f"No HuggingFace repo configured for {model_name}")

    info = get_model_info(model_name)
    save_path = get_model_path(model_name, gguf_dir)

    if save_path.exists():
        print(f"Already exists: {save_path}")
        return

    save_path.parent.mkdir(parents=True, exist_ok=True)
    files = info["file"]

    if len(files) == 1:
        downloaded = huggingface_hub.hf_hub_download(
            repo_id=info["repo"],
            filename=files[0],
            local_dir=save_path.parent,
        )
        shutil.move(downloaded, save_path)
    else:
        for fname in files:
            huggingface_hub.hf_hub_download(
                repo_id=info["repo"],
                filename=fname,
                local_dir=save_path.parent,
            )
        first_shard = save_path.parent / Path(files[0]).name
        subprocess.run(
            ["llama-gguf-split", "--merge", str(first_shard), str(save_path)],
            check=True,
        )

    print(f"Downloaded: {save_path}")


def list_models() -> None:
    model_map = _load_model_map()
    for model_type, tags in sorted(model_map.items()):
        for tag, quants in sorted(tags.items()):
            for quant, info in sorted(quants.items()):
                has_repo = info.get("repo", "n/a") not in ("n/a", "") and info.get("file", ["n/a"])[0] not in ("n/a", "")
                suffix = "" if has_repo else "  [no repo]"
                print(f"  {model_type}:{tag}-{quant}{suffix}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="llama.cpp model helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("path", help="Print resolved GGUF path")
    p.add_argument("model")
    p.add_argument("gguf_dir")

    p = sub.add_parser("info", help="Print a model info field")
    p.add_argument("model")
    p.add_argument("gguf_dir")
    p.add_argument("field")

    p = sub.add_parser("pull", help="Download model from HuggingFace")
    p.add_argument("model")
    p.add_argument("gguf_dir")

    sub.add_parser("list", help="List all known models")

    args = parser.parse_args()

    if args.cmd == "path":
        print(get_model_path(args.model, args.gguf_dir))
    elif args.cmd == "info":
        print(get_gguf_info(args.model, args.gguf_dir, args.field))
    elif args.cmd == "pull":
        download_model(args.model, args.gguf_dir)
    elif args.cmd == "list":
        list_models()


if __name__ == "__main__":
    main()
