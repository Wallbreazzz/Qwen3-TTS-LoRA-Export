"""Offline export for Qwen3-TTS Base and standard PEFT q/v LoRA."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def merge(base, adapter, output):
    base = base.resolve(strict=True)
    adapter = adapter.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output.is_relative_to(base) or output.is_relative_to(adapter):
        raise ValueError("Use a new output directory outside both inputs")
    cfg = read(adapter / "adapter_config.json")
    if (cfg["peft_type"] != "LORA" or cfg["bias"] != "none"
            or set(cfg["target_modules"]) != {"q_proj", "v_proj"}
            or any(cfg.get(k) for k in ("use_dora", "use_rslora", "fan_in_fan_out",
                    "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias", "alora_invocation_tokens"))):
        raise ValueError("Expected standard q_proj/v_proj LoRA")
    rank = cfg["r"]
    scale = cfg["lora_alpha"] / rank
    config = read(base / "config.json")
    if config["model_type"] != "qwen3_tts" or config.get("tts_model_type") != "base":
        raise ValueError("Expected Qwen3-TTS Base")
    for name in ("speech_tokenizer/config.json", "generation_config.json", "tokenizer_config.json"):
        if not (base / name).is_file():
            raise FileNotFoundError(name)
    if not list((base / "speech_tokenizer").glob("*.safetensors")):
        raise ValueError("Missing speech tokenizer weights")
    weights = load_file(str(adapter / "adapter_model.safetensors"))
    index = base / "model.safetensors.index.json"
    mapping = read(index)["weight_map"] if index.exists() else None
    files = set(mapping.values()) if mapping else {"model.safetensors"}
    if files != {p.name for p in base.glob("*.safetensors")} or not files:
        raise ValueError("Missing or ambiguous model shards")
    if list(base.glob("*.bin")) or (base / "adapter_config.json").exists():
        raise ValueError("Use a clean safetensors base directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    changed = 0
    count = 0
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        for src in base.iterdir():
            if src.name in files or src.name.startswith("."):
                continue
            if src.is_dir():
                if src.name == "speech_tokenizer":
                    shutil.copytree(src, stage / src.name)
            elif src.suffix in {".json", ".txt", ".model", ".tiktoken", ".jinja", ".py"}:
                shutil.copy2(src, stage / src.name)
        for name in sorted(files):
            with safe_open(str(base / name), framework="pt") as source:
                tensors = {key: source.get_tensor(key) for key in source.keys()}
                metadata = source.metadata()
            if mapping and set(tensors) != {k for k, v in mapping.items() if v == name}:
                raise ValueError("Shard index mismatch")
            for key, w in tensors.items():
                if not key.endswith((".q_proj.weight", ".v_proj.weight")):
                    continue
                prefix = "base_model.model." + key.removesuffix(".weight")
                a = weights.pop(prefix + ".lora_A.weight")
                b = weights.pop(prefix + ".lora_B.weight")
                if a.shape != (rank, w.size(1)) or b.shape != (w.size(0), rank):
                    raise ValueError(key)
                merged = (w.float() + scale * (b.float() @ a.float())).to(w.dtype)
                if not torch.isfinite(merged).all():
                    raise ValueError(key)
                changed += int(not torch.equal(merged, w))
                count += 1
                tensors[key] = merged
            save_file(tensors, str(stage / name), metadata=metadata or {"format": "pt"})
            with safe_open(str(stage / name), framework="pt") as saved:
                if set(saved.keys()) != set(tensors) or any(
                        not torch.equal(saved.get_tensor(k), v) for k, v in tensors.items()):
                    raise ValueError("Export readback failed")
            del tensors
        if weights or not changed:
            raise ValueError(f"Unmatched keys: {list(weights)[:3]}, changed layers: {changed}")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(f"合并完成 / Exported {count} projections, {changed} changed: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base-model", "adapter", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    merge(args.base_model, args.adapter, args.output)
