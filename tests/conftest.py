from __future__ import annotations

import json
from pathlib import Path


def write_checkpoint(
    directory: Path,
    *,
    model_type: str = "llama",
    architecture: str = "LlamaForCausalLM",
    weights: str = "model.safetensors",
    extra_files: dict[str, bytes] | None = None,
    config_extra: dict | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": model_type,
        "architectures": [architecture],
    }
    if config_extra:
        config.update(config_extra)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / weights).write_bytes(b"weights")
    (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
    if extra_files:
        for name, content in extra_files.items():
            (directory / name).write_bytes(content)
    return directory


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
