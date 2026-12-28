from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from junctions.api import bind_address, create_app
from junctions.catalog import Catalog, refresh_catalog
from junctions.config import load_config
from junctions.placement import FakeClock, FakeRamProbe, PlacementController
from junctions.workers import FakeGpuInventory, WorkerManager, gb_to_bytes
from tests.conftest import write_checkpoint
from tests.fakes import (
    CountingMover,
    FakeLauncher,
    FakeSemanticRouter,
    FakeUpstream,
    FakeWorkerClient,
    ServingLauncher,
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
    launcher: FakeLauncher | ServingLauncher | None = None,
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
    client = FakeWorkerClient()
    workers = WorkerManager(
        config,
        inventory=inventory,
        launcher=chosen_launcher,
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


def _close(catalog, workers, controller, launcher=None) -> None:
    workers.stop_all()
    if isinstance(launcher, ServingLauncher):
        launcher.stop_all()
    controller.close()
    catalog.close()


def test_bind_address_uses_config_port_8088(tmp_path: Path) -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "config" / "junctions.yaml")
    assert bind_address(config) == ("127.0.0.1", 8088)
    assert config.api.port == 8088


def test_health_and_models_list_catalog_without_promotion(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(tmp_path, ssd=ssd)
    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            body = health.json()
            assert body["status"] == "ok"
            assert body["port"] == 8088
            assert body["models"] == 1
            listed = client.get("/v1/models")
            assert listed.status_code == 200
            payload = listed.json()
            assert payload["object"] == "list"
            assert [item["id"] for item in payload["data"]] == ["junctions/auto", "Phi-2"]
            one = client.get("/v1/models/Phi-2")
            assert one.status_code == 200
            assert one.json()["id"] == "Phi-2"
            auto = client.get("/v1/models/junctions/auto")
            assert auto.status_code == 200
            assert auto.json()["id"] == "junctions/auto"
        assert launcher.started == []
        assert workers.list_workers() == []
    finally:
        _close(catalog, workers, controller)


def test_chat_completions_promotes_then_proxies(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _cfg, catalog, workers, controller, launcher, upstream, app = _stack(tmp_path, ssd=ssd)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "Phi-2",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
        assert response.status_code == 200
        assert response.json()["id"] == "cmpl-test"
        assert len(launcher.started) == 1
        worker = workers.get("Phi-2")
        assert worker is not None and worker.awake
        assert len(upstream.calls) == 1
        assert upstream.calls[0]["url"] == f"{worker.endpoint}/v1/chat/completions"
        assert json.loads(upstream.calls[0]["body"])["model"] == "Phi-2"
        assert controller.view("Phi-2").state.active_requests == 0
    finally:
        _close(catalog, workers, controller)


def test_image_generations_promotes_then_proxies(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    flux = ssd / "FLUX.1-schnell"
    flux.mkdir(parents=True)
    (flux / "model_index.json").write_text('{"_class_name":"FluxPipeline"}', encoding="utf-8")
    (flux / "transformer").mkdir()
    (flux / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"weights")
    upstream = FakeUpstream(body=b'{"created":0,"data":[{"b64_json":"abc"}]}')
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(
        tmp_path, ssd=ssd, upstream=upstream
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/images/generations",
                json={"model": "FLUX.1-schnell", "prompt": "a small owl figurine"},
            )
        assert response.status_code == 200
        assert response.json()["data"][0]["b64_json"] == "abc"
        assert len(launcher.started) == 1
        worker = workers.get("FLUX.1-schnell")
        assert worker is not None
        assert upstream.calls[0]["url"] == f"{worker.endpoint}/v1/images/generations"
    finally:
        _close(catalog, workers, controller)


def test_completions_promotes_then_proxies(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    upstream = FakeUpstream(body=b'{"id":"cmpl-legacy","object":"text_completion"}')
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(
        tmp_path, ssd=ssd, upstream=upstream
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/completions",
                json={"model": "Phi-2", "prompt": "hello"},
            )
        assert response.status_code == 200
        assert response.json()["id"] == "cmpl-legacy"
        assert launcher.started
        assert upstream.calls[0]["url"].endswith("/v1/completions")
    finally:
        _close(catalog, workers, controller)


def test_streaming_chat_proxies_sse_chunks(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    chunks = [
        b'data: {"choices":[{"delta":{"content":"he"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    upstream = FakeUpstream(stream_chunks=chunks)
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(
        tmp_path, ssd=ssd, upstream=upstream
    )
    try:
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "Phi-2",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            ) as response:
                assert response.status_code == 200
                assert "text/event-stream" in response.headers["content-type"]
                body = b"".join(response.iter_bytes())
        assert body == b"".join(chunks)
        assert upstream.calls[0]["stream"] is True
        assert launcher.started
        assert controller.view("Phi-2").state.active_requests == 0
    finally:
        _close(catalog, workers, controller)


def test_http_streaming_proxy_forwards_worker_bytes(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    launcher = ServingLauncher()
    config = _config(tmp_path, ssd)
    refresh_catalog(config)
    catalog = Catalog(config.catalog.database)
    workers = WorkerManager(
        config,
        inventory=FakeGpuInventory([gpu(0, "NVIDIA GeForce RTX 5090", 32)]),
        launcher=launcher,
        client=FakeWorkerClient(),
        port_allocator=sequential_ports,
    )
    controller = PlacementController(
        config,
        catalog,
        workers,
        clock=FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)),
        ram=FakeRamProbe(gb_to_bytes(48)),
        mover=CountingMover(),
    )
    app = create_app(
        config,
        catalog=catalog,
        workers=workers,
        placement=controller,
        refresh=False,
    )
    try:
        with TestClient(app) as client:
            unary = client.post(
                "/v1/chat/completions",
                json={
                    "model": "Phi-2",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert unary.status_code == 200
            assert unary.json()["choices"][0]["message"]["content"] == "pong"
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "Phi-2",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            ) as streamed:
                assert streamed.status_code == 200
                body = b"".join(streamed.iter_bytes())
        assert b"data: [DONE]" in body
        assert b"pong" in body
        assert len(launcher.started) == 1
        server = next(iter(launcher.servers.values()))
        assert [item["path"] for item in server.requests] == [
            "/v1/chat/completions",
            "/v1/chat/completions",
        ]
    finally:
        _close(catalog, workers, controller, launcher)


def test_second_request_reuses_awake_worker(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    _cfg, catalog, workers, controller, launcher, upstream, app = _stack(tmp_path, ssd=ssd)
    try:
        with TestClient(app) as client:
            first = client.post(
                "/v1/chat/completions",
                json={"model": "Phi-2", "messages": [{"role": "user", "content": "a"}]},
            )
            second = client.post(
                "/v1/chat/completions",
                json={"model": "Phi-2", "messages": [{"role": "user", "content": "b"}]},
            )
        assert first.status_code == 200
        assert second.status_code == 200
        assert len(launcher.started) == 1
        assert len(upstream.calls) == 2
    finally:
        _close(catalog, workers, controller)


def test_sleeping_model_is_woken_then_proxied(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    clock = FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc))
    _cfg, catalog, workers, controller, launcher, upstream, app = _stack(
        tmp_path, ssd=ssd, clock=clock
    )
    _set_size(controller.config.catalog.database, "Phi-2", gb_to_bytes(4))
    try:
        controller.promote("Phi-2")
        clock.advance(minutes=30)
        controller.apply_idle_policy()
        assert workers.get("Phi-2") is not None
        assert workers.get("Phi-2").sleeping
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "Phi-2", "messages": [{"role": "user", "content": "wake"}]},
            )
        assert response.status_code == 200
        worker = workers.get("Phi-2")
        assert worker is not None and worker.awake
        assert len(launcher.started) == 1
        assert upstream.calls
    finally:
        _close(catalog, workers, controller)


def test_hdd_model_is_copied_to_ssd_before_proxy(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    ssd.mkdir()
    write_checkpoint(hdd / "Qwen3-32B")
    mover = CountingMover()
    _cfg, catalog, workers, controller, launcher, upstream, app = _stack(
        tmp_path, ssd=ssd, hdd=hdd, mover=mover
    )
    _set_size(controller.config.catalog.database, "Qwen3-32B", gb_to_bytes(10))
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "Qwen3-32B",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert response.status_code == 200
        assert (ssd / "Qwen3-32B").is_dir()
        assert not (hdd / "Qwen3-32B").exists()
        assert len(mover.copies) == 1
        assert launcher.started
        assert upstream.calls[0]["url"].endswith("/v1/chat/completions")
    finally:
        _close(catalog, workers, controller)


def test_concurrent_requests_wait_on_one_cold_promotion(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    ssd.mkdir()
    write_checkpoint(hdd / "Qwen3-32B")
    mover = CountingMover(delay_s=0.2)
    upstream = FakeUpstream(delay_s=0.05)
    _cfg, catalog, workers, controller, launcher, _upstream, app = _stack(
        tmp_path, ssd=ssd, hdd=hdd, mover=mover, upstream=upstream
    )
    _set_size(controller.config.catalog.database, "Qwen3-32B", gb_to_bytes(10))

    async def run() -> list[httpx.Response]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {
                "model": "Qwen3-32B",
                "messages": [{"role": "user", "content": "hi"}],
            }
            return list(
                await asyncio.gather(
                    *[client.post("/v1/chat/completions", json=payload) for _ in range(3)]
                )
            )

    try:
        responses = asyncio.run(run())
        assert [response.status_code for response in responses] == [200, 200, 200]
        assert len(mover.copies) == 1
        assert len(launcher.started) == 1
        assert len(upstream.calls) == 3
        ports = {call["url"] for call in upstream.calls}
        assert len(ports) == 1
        assert controller.view("Qwen3-32B").state.active_requests == 0
    finally:
        _close(catalog, workers, controller)


def test_unknown_model_is_rejected_and_explicit_name_skips_router(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    router = FakeSemanticRouter(selected="Qwen3-32B")
    _cfg, catalog, workers, controller, launcher, upstream, app = _stack(
        tmp_path, ssd=ssd, router=router
    )
    try:
        with TestClient(app) as client:
            missing = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            unknown = client.post(
                "/v1/chat/completions",
                json={
                    "model": "no-such-model",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            explicit = client.post(
                "/v1/chat/completions",
                json={
                    "model": "Phi-2",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            listed = client.get("/v1/models")
        assert missing.status_code == 400
        assert missing.json()["error"]["code"] == "missing_model"
        assert unknown.status_code == 404
        assert unknown.json()["error"]["code"] == "model_not_found"
        assert explicit.status_code == 200
        assert router.calls == []
        assert [item["id"] for item in listed.json()["data"]] == ["junctions/auto", "Phi-2"]
        assert launcher.started
        assert json.loads(upstream.calls[0]["body"])["model"] == "Phi-2"
    finally:
        _close(catalog, workers, controller)
