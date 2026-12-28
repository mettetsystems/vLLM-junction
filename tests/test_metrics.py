from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from junctions.api import create_app
from junctions.catalog import Catalog, refresh_catalog
from junctions.config import load_config
from junctions.metrics import LOCATION_GPU, LOCATION_HDD, LOCATION_RAM, LOCATION_SSD, location_for
from junctions.placement import (
    PIN_HDD,
    RESIDENCY_SLEEPING,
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
    clock: FakeClock | None = None,
    mover: CountingMover | None = None,
    upstream: FakeUpstream | None = None,
    router: FakeSemanticRouter | None = None,
):
    config = _config(tmp_path, ssd, hdd)
    refresh_catalog(config)
    catalog = Catalog(config.catalog.database)
    workers = WorkerManager(
        config,
        inventory=FakeGpuInventory(
            [
                gpu(0, "NVIDIA GeForce RTX 5090", 32),
                gpu(1, "NVIDIA GeForce RTX 2070", 8),
            ]
        ),
        launcher=FakeLauncher(),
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
    app = create_app(
        config,
        catalog=catalog,
        workers=workers,
        placement=controller,
        upstream=upstream if upstream is not None else FakeUpstream(),
        router=router if router is not None else FakeSemanticRouter(),
        refresh=False,
    )
    return catalog, workers, controller, app


def _close(catalog, workers, controller) -> None:
    workers.stop_all()
    controller.close()
    catalog.close()


def _metric_line(body: str, prefix: str) -> str | None:
    for line in body.splitlines():
        if line.startswith(prefix):
            return line
    return None


def _has_sample(body: str, name: str, labels: dict[str, str], value: str | None = None) -> bool:
    needed = [f'{key}="{val}"' for key, val in labels.items()]
    for line in body.splitlines():
        if not line.startswith(name + "{"):
            continue
        if all(item in line for item in needed):
            if value is None:
                return True
            return line.endswith(" " + value) or line.endswith(" " + value + ".0")
    return False


def test_metrics_export_tier_last_used_and_storage_location(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(hdd / "Qwen3-32B")
    catalog, workers, controller, app = _stack(tmp_path, ssd=ssd, hdd=hdd)
    try:
        with TestClient(app) as client:
            response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        body = response.text
        assert "junctions_models 2.0" in body or "junctions_models 2" in body
        assert _has_sample(body, "junctions_model_tier", {"model": "Phi-2"})
        assert _has_sample(body, "junctions_model_location", {"model": "Phi-2", "location": LOCATION_SSD}, "1")
        assert _has_sample(body, "junctions_model_location", {"model": "Qwen3-32B", "location": LOCATION_HDD}, "1")
        last_used = _metric_line(body, 'junctions_model_last_used_timestamp_seconds{model="Phi-2"}')
        assert last_used is not None
        assert last_used.endswith(" 0.0") or last_used.endswith(" 0")
        assert location_for(controller.view("Phi-2")) == LOCATION_SSD
        assert workers.list_workers() == []
    finally:
        _close(catalog, workers, controller)


def test_load_and_sleep_update_gpu_and_ram_location(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    clock = FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc))
    catalog, workers, controller, app = _stack(tmp_path, ssd=ssd, clock=clock)
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        with TestClient(app) as client:
            loaded = client.post("/admin/load", json={"model": "Phi-2"})
            assert loaded.status_code == 200
            gpu_metrics = client.get("/metrics").text
            assert _has_sample(
                gpu_metrics,
                "junctions_model_location",
                {"model": "Phi-2", "location": LOCATION_GPU},
                "1",
            )
            assert "junctions_model_load_latency_seconds_count{model=\"Phi-2\"}" in gpu_metrics
            clock.advance(minutes=30)
            controller.apply_idle_policy()
            assert controller.view("Phi-2").state.residency == RESIDENCY_SLEEPING
            ram_metrics = client.get("/metrics").text
        assert _has_sample(
            ram_metrics,
            "junctions_model_location",
            {"model": "Phi-2", "location": LOCATION_RAM},
            "1",
        )
        assert workers.get("Phi-2") is not None
        assert workers.get("Phi-2").sleeping
    finally:
        _close(catalog, workers, controller)


def test_request_rate_and_last_used_after_chat(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    catalog, workers, controller, app = _stack(tmp_path, ssd=ssd)
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        with TestClient(app) as client:
            chat = client.post(
                "/v1/chat/completions",
                json={"model": "Phi-2", "messages": [{"role": "user", "content": "hello"}]},
            )
            completions = client.post(
                "/v1/completions",
                json={"model": "Phi-2", "prompt": "hello"},
            )
            body = client.get("/metrics").text
        assert chat.status_code == 200
        assert completions.status_code == 200
        assert _has_sample(
            body,
            "junctions_model_requests_total",
            {"model": "Phi-2", "route": "/v1/chat/completions"},
            "1",
        )
        assert _has_sample(
            body,
            "junctions_model_requests_total",
            {"model": "Phi-2", "route": "/v1/completions"},
            "1",
        )
        last_used = _metric_line(body, 'junctions_model_last_used_timestamp_seconds{model="Phi-2"}')
        assert last_used is not None
        stamp = float(last_used.rsplit(" ", 1)[1])
        expected = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc).timestamp()
        assert stamp == expected
        assert "junctions_model_load_latency_seconds_bucket{" in body
        assert 'model="Phi-2"' in body
        assert "junctions_model_load_latency_seconds_count{model=\"Phi-2\"}" in body
        assert location_for(controller.view("Phi-2")) == LOCATION_GPU
    finally:
        _close(catalog, workers, controller)


def test_hdd_pin_moves_location_metric(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    hdd.mkdir()
    write_checkpoint(ssd / "Phi-2")
    mover = CountingMover()
    catalog, workers, controller, app = _stack(tmp_path, ssd=ssd, hdd=hdd, mover=mover)
    try:
        with TestClient(app) as client:
            pinned = client.post("/admin/pin", json={"model": "Phi-2", "pin": "hdd"})
            body = client.get("/metrics").text
        assert pinned.status_code == 200
        assert pinned.json()["data"]["pin"] == PIN_HDD
        assert pinned.json()["data"]["storage"] == "hdd"
        assert _has_sample(
            body,
            "junctions_model_location",
            {"model": "Phi-2", "location": LOCATION_HDD},
            "1",
        )
        assert (hdd / "Phi-2").is_dir()
        assert len(mover.copies) == 1
        assert workers.list_workers() == []
    finally:
        _close(catalog, workers, controller)


def test_metrics_count_auto_route_against_selected_model(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    router = FakeSemanticRouter(selected="Phi-2")
    catalog, workers, controller, app = _stack(tmp_path, ssd=ssd, router=router)
    try:
        with TestClient(app) as client:
            auto = client.post(
                "/v1/chat/completions",
                json={
                    "model": "junctions/auto",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            metrics = client.get("/metrics")
        assert auto.status_code == 200
        assert auto.headers["x-junctions-selected-model"] == "Phi-2"
        assert metrics.status_code == 200
        assert "junctions/auto" not in metrics.text
        assert 'junctions_model_requests_total{model="Phi-2"' in metrics.text
        assert workers.list_workers()
        assert router.calls
    finally:
        _close(catalog, workers, controller)


def test_grafana_origin_can_post_admin_pin(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    catalog, workers, controller, app = _stack(tmp_path, ssd=ssd)
    try:
        with TestClient(app) as client:
            preflight = client.options(
                "/admin/pin",
                headers={
                    "Origin": "http://127.0.0.1:3000",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            pinned = client.post(
                "/admin/pin",
                json={"model": "Phi-2", "pin": "ssd"},
                headers={"Origin": "http://127.0.0.1:3000"},
            )
        assert preflight.status_code in {200, 204}
        assert preflight.headers.get("access-control-allow-origin") == "http://127.0.0.1:3000"
        assert pinned.status_code == 200
        assert pinned.json()["data"]["pin"] == "ssd"
        assert pinned.headers.get("access-control-allow-origin") == "http://127.0.0.1:3000"
        assert workers.list_workers() == []
    finally:
        _close(catalog, workers, controller)
