from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from junctions.api import create_app
from junctions.catalog import Catalog, refresh_catalog
from junctions.config import load_config
from junctions.placement import (
    PIN_HDD,
    PIN_SSD,
    RESIDENCY_AWAKE,
    RESIDENCY_DISK,
    FakeClock,
    FakeRamProbe,
    PlacementController,
)
from junctions.workers import FakeGpuInventory, WorkerManager, gb_to_bytes
from tests.conftest import write_checkpoint
from tests.fakes import (
    CountingMover,
    FakeLauncher,
    FakeSemanticRouter,
    FakeUpstream,
    FakeWorkerClient,
    gpu,
    sequential_ports,
)


def _config(tmp_path: Path, ssd: Path, hdd: Path | None = None):
    return load_config(
        Path(__file__).resolve().parents[1] / "config" / "junctions.yaml",
        ssd_root=ssd,
        hdd_root=hdd if hdd is not None else "",
        database=tmp_path / "junctions.sqlite",
        extra_roots=[],
    )


def _set_size(database: Path, name: str, size_bytes: int) -> None:
    conn = sqlite3.connect(database)
    conn.execute("UPDATE models SET size_bytes = ? WHERE name = ?", (size_bytes, name))
    conn.commit()
    conn.close()


def _stack(
    tmp_path: Path,
    *,
    ssd: Path,
    hdd: Path | None = None,
    ram_gb: float = 48,
    gpus: list | None = None,
    mover: CountingMover | None = None,
    clock: FakeClock | None = None,
    launcher: FakeLauncher | None = None,
    upstream: FakeUpstream | None = None,
    router: FakeSemanticRouter | None = None,
):
    config = _config(tmp_path, ssd, hdd)
    refresh_catalog(config)
    catalog = Catalog(config.catalog.database)
    inventory = FakeGpuInventory(
        gpus
        or [
            gpu(0, "NVIDIA GeForce RTX 5090", 32),
            gpu(1, "NVIDIA GeForce RTX 2070", 8),
        ]
    )
    chosen_launcher = launcher or FakeLauncher()
    workers = WorkerManager(
        config,
        inventory=inventory,
        launcher=chosen_launcher,
        client=FakeWorkerClient(),
        port_allocator=sequential_ports,
    )
    controller = PlacementController(
        config,
        catalog,
        workers,
        clock=clock or FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)),
        ram=FakeRamProbe(gb_to_bytes(ram_gb)),
        mover=mover or CountingMover(),
    )
    fake_upstream = upstream if upstream is not None else FakeUpstream()
    fake_router = router if router is not None else FakeSemanticRouter()
    app = create_app(
        config,
        catalog=catalog,
        workers=workers,
        placement=controller,
        upstream=fake_upstream,
        router=fake_router,
        refresh=False,
    )
    return config, catalog, workers, controller, chosen_launcher, fake_upstream, app


def _close(catalog, workers, controller) -> None:
    workers.stop_all()
    controller.close()
    catalog.close()


def test_ui_pages_and_assets_are_served(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _cfg, catalog, workers, controller, _launcher, _upstream, app = _stack(tmp_path, ssd=ssd)
    try:
        with TestClient(app) as client:
            root = client.get("/", follow_redirects=False)
            assert root.status_code == 307
            assert root.headers["location"] == "/ui/"
            page = client.get("/ui/")
            assert page.status_code == 200
            assert "vLLM Junction" in page.text
            assert "vLLM Junctions" not in page.text
            assert "Catalog models" in page.text
            assert "junctions/auto" in page.text
            assert 'src="/ui/logo.svg"' in page.text
            assert "Railroad junction" in page.text
            assert "Auto-route" in page.text
            css = client.get("/ui/styles.css")
            js = client.get("/ui/app.js")
            logo = client.get("/ui/logo.svg")
            assert css.status_code == 200
            assert "text/css" in css.headers["content-type"]
            assert js.status_code == 200
            assert logo.status_code == 200
            assert "svg" in logo.headers["content-type"]
            assert "Railroad junction" in logo.text
            assert "/admin/models" in js.text
            assert "/admin/pin" in js.text
            assert "/v1/chat/completions" in js.text
            assert "junctions/auto" in js.text
            assert "Auto-routed to" in js.text
            assert "Replied from ${model}" in js.text
            assert "is not available" not in js.text
    finally:
        _close(catalog, workers, controller)


def test_admin_models_lists_tier_residency_and_storage(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(hdd / "Qwen3-32B")
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(
        tmp_path, ssd=ssd, hdd=hdd
    )
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    _set_size(controller.config.catalog.database, "Qwen3-32B", gb_to_bytes(10))
    try:
        with TestClient(app) as client:
            listed = client.get("/admin/models")
            openai_list = client.get("/v1/models")
        assert listed.status_code == 200
        payload = listed.json()
        by_name = {item["name"]: item for item in payload["data"]}
        assert set(by_name) == {"Phi-2", "Qwen3-32B"}
        phi = by_name["Phi-2"]
        qwen = by_name["Qwen3-32B"]
        assert phi["storage"] == "ssd"
        assert phi["residency"] == RESIDENCY_DISK
        assert phi["pin"] is None
        assert phi["tier"] in {"low_traffic", "cold", "high_traffic", "in_use"}
        assert qwen["storage"] == "hdd"
        assert payload["storage"]["ssd_mounted"] is True
        assert payload["storage"]["hdd_mounted"] is True
        assert {item["id"] for item in openai_list.json()["data"]} == {
            "junctions/auto",
            "Phi-2",
            "Qwen3-32B",
        }
        assert launcher.started == []
        assert workers.list_workers() == []
    finally:
        _close(catalog, workers, controller)


def test_admin_load_and_unload_use_fake_workers(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(tmp_path, ssd=ssd)
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        with TestClient(app) as client:
            loaded = client.post("/admin/load", json={"model": "Phi-2"})
            assert loaded.status_code == 200
            body = loaded.json()["data"]
            assert body["residency"] == RESIDENCY_AWAKE
            assert body["awake"] is True
            assert body["gpu_index"] == 0
            assert len(launcher.started) == 1
            unloaded = client.post("/admin/unload", json={"model": "Phi-2"})
            assert unloaded.status_code == 200
            down = unloaded.json()["data"]
            assert down["residency"] == RESIDENCY_DISK
            assert down["awake"] is False
            listed = client.get("/admin/models").json()["data"][0]
            assert listed["residency"] == RESIDENCY_DISK
        assert workers.list_workers() == []
    finally:
        _close(catalog, workers, controller)


def test_admin_pin_ssd_and_hdd_move(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    hdd.mkdir()
    write_checkpoint(ssd / "Phi-2")
    mover = CountingMover()
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(
        tmp_path, ssd=ssd, hdd=hdd, mover=mover
    )
    try:
        with TestClient(app) as client:
            pinned = client.post("/admin/pin", json={"model": "Phi-2", "pin": "ssd"})
            assert pinned.status_code == 200
            assert pinned.json()["data"]["pin"] == PIN_SSD
            moved = client.post("/admin/pin", json={"model": "Phi-2", "pin": "hdd"})
            assert moved.status_code == 200
            body = moved.json()["data"]
            assert body["pin"] == PIN_HDD
            assert body["storage"] == "hdd"
            cleared = client.post("/admin/pin", json={"model": "Phi-2", "pin": None})
            assert cleared.status_code == 200
            assert cleared.json()["data"]["pin"] is None
        assert (hdd / "Phi-2").is_dir()
        assert not (ssd / "Phi-2").exists()
        assert len(mover.copies) == 1
        assert launcher.started == []
    finally:
        _close(catalog, workers, controller)


def test_admin_hdd_pin_waits_when_hdd_absent(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _cfg, catalog, workers, controller, _launcher, _upstream, app = _stack(tmp_path, ssd=ssd)
    try:
        with TestClient(app) as client:
            pinned = client.post("/admin/pin", json={"model": "Phi-2", "pin": "hdd"})
            listed = client.get("/admin/models").json()
        assert pinned.status_code == 200
        assert pinned.json()["data"]["pin"] == PIN_HDD
        assert pinned.json()["data"]["storage"] == "ssd"
        assert listed["storage"]["hdd_mounted"] is False
        assert (ssd / "Phi-2").is_dir()
    finally:
        _close(catalog, workers, controller)


def test_admin_unknown_model_and_bad_pin(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(tmp_path, ssd=ssd)
    try:
        with TestClient(app) as client:
            missing = client.post("/admin/load", json={})
            unknown = client.post("/admin/unload", json={"model": "no-such-model"})
            bad_pin = client.post("/admin/pin", json={"model": "Phi-2", "pin": "nvme"})
            no_pin = client.post("/admin/pin", json={"model": "Phi-2"})
        assert missing.status_code == 400
        assert missing.json()["error"]["code"] == "missing_model"
        assert unknown.status_code == 404
        assert unknown.json()["error"]["code"] == "model_not_found"
        assert bad_pin.status_code == 400
        assert bad_pin.json()["error"]["code"] == "unsupported_pin"
        assert no_pin.status_code == 400
        assert no_pin.json()["error"]["code"] == "missing_pin"
        assert launcher.started == []
    finally:
        _close(catalog, workers, controller)


def test_chat_from_ui_payload_uses_explicit_or_auto_model(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(ssd / "Qwen3-32B")
    upstream = FakeUpstream(
        body=b'{"id":"cmpl-ui","choices":[{"message":{"role":"assistant","content":"pong"}}]}'
    )
    router = FakeSemanticRouter(selected="Qwen3-32B")
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(
        tmp_path, ssd=ssd, upstream=upstream, router=router
    )
    try:
        with TestClient(app) as client:
            auto = client.post(
                "/v1/chat/completions",
                json={
                    "model": "junctions/auto",
                    "messages": [{"role": "user", "content": "write a python function"}],
                },
            )
            chat = client.post(
                "/v1/chat/completions",
                json={
                    "model": "Phi-2",
                    "messages": [{"role": "user", "content": "hello from ui"}],
                },
            )
        assert auto.status_code == 200
        assert auto.headers["x-junctions-selected-model"] == "Qwen3-32B"
        assert auto.json()["choices"][0]["message"]["content"] == "pong"
        assert chat.status_code == 200
        assert chat.json()["choices"][0]["message"]["content"] == "pong"
        assert launcher.started
        assert len(router.calls) == 1
        assert controller.view("Qwen3-32B").state.active_requests == 0
        assert controller.view("Phi-2").state.active_requests == 0
    finally:
        _close(catalog, workers, controller)


def test_unload_refuses_in_use_model(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(tmp_path, ssd=ssd)
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        controller.begin_request("Phi-2")
        with TestClient(app) as client:
            refused = client.post("/admin/unload", json={"model": "Phi-2"})
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "model_in_use"
        assert workers.get("Phi-2") is not None
        assert len(launcher.started) == 1
        controller.end_request("Phi-2")
    finally:
        _close(catalog, workers, controller)
