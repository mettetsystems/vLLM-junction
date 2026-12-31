from __future__ import annotations

import json
from pathlib import Path

from junctions.catalog import Catalog, refresh_catalog, scan_catalog
from junctions.config import load_config
from tests.conftest import write_checkpoint, write_json


def _config(tmp_path: Path, ssd: Path | None, hdd: Path | None = None):
    return load_config(
        Path(__file__).resolve().parents[1] / "config" / "junctions.yaml",
        ssd_root=ssd if ssd is not None else "",
        hdd_root=hdd if hdd is not None else "",
        database=tmp_path / "junctions.sqlite",
        extra_roots=[],
    )


def test_registers_vllm_checkpoint_and_skips_non_llm(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2", model_type="phi", architecture="PhiForCausalLM")

    diffusion = ssd / "sdxl-pipeline"
    diffusion.mkdir(parents=True)
    write_json(
        diffusion / "model_index.json",
        {"_class_name": "StableDiffusionXLPipeline"},
    )
    (diffusion / "unet").mkdir()
    (diffusion / "vae").mkdir()

    write_checkpoint(
        ssd / "whisper-small",
        model_type="whisper",
        architecture="WhisperForConditionalGeneration",
    )

    gguf = ssd / "llama-gguf"
    gguf.mkdir()
    (gguf / "model.gguf").write_bytes(b"gguf")

    incomplete = ssd / "incomplete-llm"
    incomplete.mkdir()
    write_json(
        incomplete / "config.json",
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
    )

    scan = scan_catalog(_config(tmp_path, ssd))
    names = {model.name for model in scan.models}
    reasons = {item.reason for item in scan.skipped}
    formats = {model.name: model.weight_format for model in scan.models}

    assert names == {"Phi-2", "llama-gguf", "sdxl-pipeline"}
    assert formats["llama-gguf"] == "gguf"
    assert formats["sdxl-pipeline"] == "diffusers"
    assert reasons == {"asr", "incomplete"}


def test_scans_huggingface_cache_layout(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    cache = ssd / "models--Qwen--Qwen3-32B"
    snapshot = cache / "snapshots" / "abc123"
    write_checkpoint(snapshot, model_type="qwen3", architecture="Qwen3ForCausalLM")
    (cache / "refs").mkdir(parents=True)
    (cache / "refs" / "main").write_text("abc123", encoding="utf-8")
    older = cache / "snapshots" / "old999"
    write_checkpoint(older, model_type="qwen3", architecture="Qwen3ForCausalLM")

    scan = scan_catalog(_config(tmp_path, ssd))
    assert len(scan.models) == 1
    assert scan.models[0].name == "Qwen/Qwen3-32B"
    assert scan.models[0].path == snapshot.resolve()


def test_missing_roots_do_not_fail(tmp_path: Path) -> None:
    missing_ssd = tmp_path / "no-ssd"
    config = _config(tmp_path, missing_ssd, hdd=None)
    scan = scan_catalog(config)
    statuses = {root.storage: root.status for root in scan.roots}
    assert statuses["ssd"] == "missing"
    assert statuses["hdd"] == "unset"
    assert scan.models == []

    refresh_catalog(config)
    with Catalog(config.catalog.database) as catalog:
        assert catalog.list_models() == []
        roots = {row["storage"]: row["status"] for row in catalog.root_status()}
        assert roots == {"hdd": "unset", "ssd": "missing"}


def test_persists_ssd_and_hdd_and_marks_missing(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(hdd / "Qwen3-32B", model_type="qwen3", architecture="Qwen3ForCausalLM")

    config = _config(tmp_path, ssd, hdd)
    refresh_catalog(config)

    with Catalog(config.catalog.database) as catalog:
        entries = catalog.list_models()
        assert {(entry.name, entry.storage) for entry in entries} == {
            ("Phi-2", "ssd"),
            ("Qwen3-32B", "hdd"),
        }

    # Unmount-style removal of the SSD checkpoint, HDD left in place.
    for child in (ssd / "Phi-2").iterdir():
        child.unlink()
    (ssd / "Phi-2").rmdir()

    refresh_catalog(config)
    with Catalog(config.catalog.database) as catalog:
        present = catalog.list_models()
        all_entries = catalog.list_models(present_only=False)
        assert [entry.name for entry in present] == ["Qwen3-32B"]
        missing = [entry for entry in all_entries if not entry.present]
        assert [entry.name for entry in missing] == ["Phi-2"]


def test_absent_hdd_does_not_mark_hdd_models_missing(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(hdd / "cold-model")
    config = _config(tmp_path, ssd, hdd)
    refresh_catalog(config)

    unplugged = _config(tmp_path, ssd, hdd=tmp_path / "hdd-unmounted")
    refresh_catalog(unplugged)
    with Catalog(unplugged.catalog.database) as catalog:
        names = {entry.name for entry in catalog.list_models()}
        assert names == {"Phi-2", "cold-model"}
        statuses = {row["storage"]: row["status"] for row in catalog.root_status()}
        assert statuses["hdd"] == "missing"


def test_nested_model_directory(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "publishers" / "local" / "tiny-llm")
    scan = scan_catalog(_config(tmp_path, ssd))
    assert [model.name for model in scan.models] == ["tiny-llm"]


def test_registers_huggingface_gguf_cache_snapshot(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    cache = ssd / "models--Qwen--Qwen3-32B-GGUF"
    snapshot = cache / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "Qwen3-32B-Q4_K_M.gguf").write_bytes(b"gguf-bytes")
    (cache / "refs").mkdir(parents=True)
    (cache / "refs" / "main").write_text("abc123", encoding="utf-8")

    scan = scan_catalog(_config(tmp_path, ssd))
    assert len(scan.models) == 1
    assert scan.models[0].name == "Qwen/Qwen3-32B-GGUF"
    assert scan.models[0].weight_format == "gguf"
    assert scan.models[0].path == snapshot.resolve()


def test_mixed_gguf_and_safetensors_registers_hf_checkpoint(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(
        ssd / "dual-format",
        extra_files={"model.gguf": b"gguf"},
    )
    scan = scan_catalog(_config(tmp_path, ssd))
    assert [model.name for model in scan.models] == ["dual-format"]
    assert scan.skipped == []


def test_unreadable_lost_found_does_not_fail_scan(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2", model_type="phi", architecture="PhiForCausalLM")
    lost = ssd / "lost+found"
    lost.mkdir()
    (lost / "config.json").write_text("{}", encoding="utf-8")
    lost.chmod(0)
    try:
        scan = scan_catalog(_config(tmp_path, ssd))
    finally:
        lost.chmod(0o755)
    assert [model.name for model in scan.models] == ["Phi-2"]
    assert all(model.path.name != "lost+found" for model in scan.models)
