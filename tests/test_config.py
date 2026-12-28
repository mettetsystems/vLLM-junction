from __future__ import annotations

from pathlib import Path

from junctions.config import DEFAULT_CONFIG_PATH, load_config


def test_default_config_matches_plan() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.ssd_root == Path("/run/media/ojoseph/model-repo")
    assert config.hdd_root == Path("/run/media/ojoseph/hdd/junction-models")
    assert Path("/home/ojoseph/.cache/huggingface/hub") in config.catalog.extra_roots
    assert config.api.port == 8088
    assert config.idle.in_use_minutes == 5
    assert config.idle.high_traffic_hours == 1
    assert config.idle.high_traffic_days == 1
    assert config.idle.low_traffic_days == 1
    assert config.idle.cold_days == 3
    assert [gpu.match for gpu in config.gpu.preference] == ["5090", "2070"]
    assert config.gpu.preference[1].max_model_fit_gb == 8
    assert config.catalog.database.name == "junctions.sqlite"
    assert config.runtime.cuda_reserve_gb == 1.0
    assert config.runtime.sleep_level == 1
    assert config.runtime.worker_port_start == 8100
    assert config.runtime.enable_tool_calling is True
    assert config.runtime.image_backend == "auto"
    assert config.router.management_url == "http://127.0.0.1:8080"
    assert config.router.inference_url == "http://127.0.0.1:8899"
    assert config.router.entrypoint == "vllm-sr/auto"
    assert config.router.default_model == "Qwen3-32B-AWQ"
    assert config.router.timeout_s == 5.0


def test_cli_and_env_override_roots(tmp_path: Path, monkeypatch) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    db = tmp_path / "catalog.sqlite"
    monkeypatch.setenv("JUNCTIONS_SSD_ROOT", str(tmp_path / "ignored-ssd"))
    monkeypatch.setenv("JUNCTIONS_HDD_ROOT", str(hdd))
    monkeypatch.setenv("JUNCTIONS_CATALOG_DB", str(db))
    monkeypatch.setenv("JUNCTIONS_ROUTER_MANAGEMENT_URL", "http://127.0.0.1:18080")
    monkeypatch.setenv("JUNCTIONS_DEFAULT_MODEL", "Qwen3-32B")

    config = load_config(DEFAULT_CONFIG_PATH, ssd_root=ssd)
    assert config.ssd_root == ssd
    assert config.hdd_root == hdd
    assert config.catalog.database == db
    assert config.router.management_url == "http://127.0.0.1:18080"
    assert config.router.default_model == "Qwen3-32B"
