from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from junctions.catalog import Catalog, refresh_catalog
from junctions.config import load_config
from junctions.placement import (
    PIN_HDD,
    PIN_SSD,
    RESIDENCY_DISK,
    RESIDENCY_SLEEPING,
    TIER_COLD,
    TIER_HIGH_TRAFFIC,
    TIER_IN_USE,
    TIER_LOW_TRAFFIC,
    FakeClock,
    FakeRamProbe,
    PlacementController,
    classify_tier,
)
from junctions.workers import FakeGpuInventory, WorkerManager, gb_to_bytes
from tests.conftest import write_checkpoint
from tests.fakes import (
    CountingMover,
    FakeLauncher,
    FakeWorkerClient,
    gpu,
    sequential_ports,
)


def _config(tmp_path: Path, ssd: Path, hdd: Path | None):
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
    launcher = FakeLauncher()
    client = FakeWorkerClient()
    workers = WorkerManager(
        config,
        inventory=inventory,
        launcher=launcher,
        client=client,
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
    return config, catalog, workers, controller, client, launcher


def test_classify_tier_windows() -> None:
    from junctions.config import IdleWindows

    windows = IdleWindows()
    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    first_seen = "2026-12-20T12:00:00+00:00"
    assert (
        classify_tier(
            last_used_at="2026-12-27T11:58:00+00:00",
            first_seen_at=first_seen,
            now=now,
            windows=windows,
            serving=False,
        )
        == TIER_IN_USE
    )
    assert (
        classify_tier(
            last_used_at="2026-12-27T10:00:00+00:00",
            first_seen_at=first_seen,
            now=now,
            windows=windows,
            serving=False,
        )
        == TIER_HIGH_TRAFFIC
    )
    assert (
        classify_tier(
            last_used_at="2026-12-25T12:00:00+00:00",
            first_seen_at=first_seen,
            now=now,
            windows=windows,
            serving=False,
        )
        == TIER_LOW_TRAFFIC
    )
    assert (
        classify_tier(
            last_used_at="2026-12-23T12:00:00+00:00",
            first_seen_at=first_seen,
            now=now,
            windows=windows,
            serving=False,
        )
        == TIER_COLD
    )


def test_promote_starts_worker_and_marks_in_use(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _config_obj, catalog, workers, controller, _client, launcher = _stack(tmp_path, ssd=ssd)
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        worker = controller.promote("Phi-2")
        view = controller.view("Phi-2")
        assert worker.awake
        assert view.tier == TIER_IN_USE
        assert view.state.residency == "awake"
        assert "--enable-sleep-mode" in launcher.started[0].argv
        controller.apply_idle_policy()
        assert controller.view("Phi-2").worker is not None
        assert controller.view("Phi-2").worker.awake
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_high_traffic_sleeps_level_1_when_ram_allows(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    clock = FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc))
    _cfg, catalog, workers, controller, client, _launcher = _stack(
        tmp_path, ssd=ssd, clock=clock, ram_gb=48
    )
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        controller.promote("Phi-2")
        clock.advance(minutes=30)
        controller.apply_idle_policy()
        view = controller.view("Phi-2")
        assert view.tier == TIER_HIGH_TRAFFIC
        assert view.state.residency == RESIDENCY_SLEEPING
        assert view.worker is not None and view.worker.sleeping
        assert client.sleep_calls[-1][2] == 1
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_high_traffic_stops_process_when_ram_is_tight(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    clock = FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc))
    _cfg, catalog, workers, controller, _client, _launcher = _stack(
        tmp_path, ssd=ssd, clock=clock, ram_gb=4
    )
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        controller.promote("Phi-2")
        clock.advance(hours=2)
        controller.apply_idle_policy()
        view = controller.view("Phi-2")
        assert view.tier == TIER_HIGH_TRAFFIC
        assert view.state.residency == RESIDENCY_DISK
        assert view.worker is None
        assert (ssd / "Phi-2").is_dir()
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_low_traffic_stops_and_keeps_ssd(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    hdd.mkdir()
    write_checkpoint(ssd / "Phi-2")
    clock = FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc))
    _cfg, catalog, workers, controller, _client, _launcher = _stack(
        tmp_path, ssd=ssd, hdd=hdd, clock=clock
    )
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        controller.promote("Phi-2")
        clock.advance(days=2)
        controller.apply_idle_policy()
        view = controller.view("Phi-2")
        assert view.tier == TIER_LOW_TRAFFIC
        assert view.entry.storage == "ssd"
        assert view.worker is None
        assert (ssd / "Phi-2").is_dir()
        assert not (hdd / "Phi-2").exists()
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_cold_moves_to_hdd_only_when_mounted(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    clock = FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc))
    _cfg, catalog, workers, controller, _client, _launcher = _stack(
        tmp_path, ssd=ssd, hdd=None, clock=clock
    )
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        controller.promote("Phi-2")
        clock.advance(days=4)
        controller.apply_idle_policy()
        view = controller.view("Phi-2")
        assert view.tier == TIER_COLD
        assert view.entry.storage == "ssd"
        assert (ssd / "Phi-2").is_dir()
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()

    hdd = tmp_path / "hdd"
    hdd.mkdir()
    config = _config(tmp_path, ssd, hdd)
    catalog = Catalog(config.catalog.database)
    workers = WorkerManager(
        config,
        inventory=FakeGpuInventory([gpu(0, "NVIDIA GeForce RTX 5090", 32)]),
        launcher=FakeLauncher(),
        client=FakeWorkerClient(),
        port_allocator=sequential_ports,
    )
    controller = PlacementController(
        config,
        catalog,
        workers,
        clock=clock,
        ram=FakeRamProbe(gb_to_bytes(48)),
        mover=CountingMover(),
    )
    try:
        controller.apply_idle_policy()
        view = controller.view("Phi-2")
        assert view.entry.storage == "hdd"
        assert (hdd / "Phi-2").is_dir()
        assert not (ssd / "Phi-2").exists()
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_unload_stops_worker_and_refuses_in_use(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _cfg, catalog, workers, controller, _client, launcher = _stack(tmp_path, ssd=ssd, hdd=None)
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        controller.promote("Phi-2")
        assert workers.get("Phi-2") is not None
        state = controller.unload("Phi-2")
        assert state.residency == RESIDENCY_DISK
        assert workers.get("Phi-2") is None
        controller.begin_request("Phi-2")
        try:
            controller.unload("Phi-2")
            raised = False
        except Exception as exc:
            raised = True
            assert "in-use" in str(exc)
        assert raised
        assert workers.get("Phi-2") is not None
        controller.end_request("Phi-2")
        assert launcher.started
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_ssd_pin_never_moves_to_hdd(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    hdd.mkdir()
    write_checkpoint(ssd / "Phi-2")
    clock = FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc))
    _cfg, catalog, workers, controller, _client, _launcher = _stack(
        tmp_path, ssd=ssd, hdd=hdd, clock=clock
    )
    try:
        controller.set_pin("Phi-2", PIN_SSD)
        clock.advance(days=5)
        controller.apply_idle_policy()
        view = controller.view("Phi-2")
        assert view.entry.storage == "ssd"
        assert (ssd / "Phi-2").is_dir()
        assert not (hdd / "Phi-2").exists()
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_hdd_pin_moves_as_soon_as_hdd_is_mounted(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    clock = FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc))
    _cfg, catalog, workers, controller, _client, _launcher = _stack(
        tmp_path, ssd=ssd, hdd=None, clock=clock
    )
    try:
        controller.set_pin("Phi-2", PIN_HDD)
        assert controller.view("Phi-2").entry.storage == "ssd"
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()

    hdd = tmp_path / "hdd"
    hdd.mkdir()
    config = _config(tmp_path, ssd, hdd)
    catalog = Catalog(config.catalog.database)
    workers = WorkerManager(
        config,
        inventory=FakeGpuInventory([gpu(0, "NVIDIA GeForce RTX 5090", 32)]),
        launcher=FakeLauncher(),
        client=FakeWorkerClient(),
        port_allocator=sequential_ports,
    )
    controller = PlacementController(
        config,
        catalog,
        workers,
        clock=clock,
        ram=FakeRamProbe(gb_to_bytes(48)),
        mover=CountingMover(),
    )
    try:
        controller.apply_idle_policy()
        view = controller.view("Phi-2")
        assert view.entry.storage == "hdd"
        assert (hdd / "Phi-2").is_dir()
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_promote_copies_hdd_model_back_to_ssd(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    ssd.mkdir()
    write_checkpoint(hdd / "Qwen3-32B")
    mover = CountingMover()
    _cfg, catalog, workers, controller, _client, launcher = _stack(
        tmp_path, ssd=ssd, hdd=hdd, mover=mover
    )
    _set_size(controller.config.catalog.database, "Qwen3-32B", gb_to_bytes(10))
    try:
        worker = controller.promote("Qwen3-32B")
        view = controller.view("Qwen3-32B")
        assert view.entry.storage == "ssd"
        assert (ssd / "Qwen3-32B").is_dir()
        assert not (hdd / "Qwen3-32B").exists()
        assert len(mover.copies) == 1
        assert worker.awake
        assert launcher.started
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_concurrent_promotion_waits_on_one_copy(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    ssd.mkdir()
    write_checkpoint(hdd / "Qwen3-32B")
    mover = CountingMover(delay_s=0.15)
    _cfg, catalog, workers, controller, _client, launcher = _stack(
        tmp_path, ssd=ssd, hdd=hdd, mover=mover
    )
    _set_size(controller.config.catalog.database, "Qwen3-32B", gb_to_bytes(10))
    results: list[int] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            worker = controller.promote("Qwen3-32B")
            results.append(worker.port)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(3)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        assert len(mover.copies) == 1
        assert len(set(results)) == 1
        assert len(launcher.started) == 1
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_evicts_lru_awake_model_when_vram_is_full(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "old-model")
    write_checkpoint(ssd / "new-model")
    clock = FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc))
    _cfg, catalog, workers, controller, client, _launcher = _stack(
        tmp_path,
        ssd=ssd,
        clock=clock,
        gpus=[gpu(0, "NVIDIA GeForce RTX 5090", 32)],
        ram_gb=48,
    )
    _set_size(controller.config.catalog.database, "old-model", gb_to_bytes(20))
    _set_size(controller.config.catalog.database, "new-model", gb_to_bytes(20))
    try:
        controller.promote("old-model")
        clock.advance(minutes=10)
        controller.promote("new-model")
        old = workers.get("old-model")
        new = workers.get("new-model")
        assert new is not None and new.awake
        assert old is not None and old.sleeping
        assert client.sleep_calls
    finally:
        workers.stop_all()
        controller.close()
        catalog.close()


def test_does_not_evict_model_with_active_request(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "busy-model")
    write_checkpoint(ssd / "new-model")
    _cfg, catalog, workers, controller, _client, _launcher = _stack(
        tmp_path,
        ssd=ssd,
        gpus=[gpu(0, "NVIDIA GeForce RTX 5090", 32)],
    )
    _set_size(controller.config.catalog.database, "busy-model", gb_to_bytes(20))
    _set_size(controller.config.catalog.database, "new-model", gb_to_bytes(20))
    try:
        controller.begin_request("busy-model")
        try:
            controller.promote("new-model")
            raised = False
        except Exception:
            raised = True
        busy = workers.get("busy-model")
        assert busy is not None and busy.awake
        assert raised
    finally:
        controller.end_request("busy-model")
        workers.stop_all()
        controller.close()
        catalog.close()
