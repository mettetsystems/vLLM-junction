from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from junctions.api import create_app
from junctions.catalog import Catalog, refresh_catalog
from junctions.config import load_config
from junctions.placement import FakeClock, FakeRamProbe, PlacementController
from junctions.router import (
    HttpSemanticRouter,
    extract_prompt,
    fallback_chat_model,
    selected_model_from_preview,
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
    router=None,
    upstream: FakeUpstream | None = None,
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
        clock=FakeClock(datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)),
        ram=FakeRamProbe(gb_to_bytes(48)),
        mover=CountingMover(),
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
    return config, catalog, workers, controller, fake_upstream, fake_router, app


def _close(catalog, workers, controller) -> None:
    workers.stop_all()
    controller.close()
    catalog.close()


class _PreviewHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw.decode("utf-8") or "{}")
        requests = getattr(self.server, "preview_requests")
        requests.append(payload)
        selected = "Qwen3-32B" if "python" in str(payload.get("text", "")).lower() else "Phi-2"
        body = json.dumps(
            {
                "selected_model": selected,
                "selection_status": "selected",
                "routing_decision": "code-route" if selected == "Qwen3-32B" else "default-route",
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class FakePreviewServer:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _PreviewHandler)
        self._httpd.preview_requests = self.requests  # type: ignore[attr-defined]
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


def test_extract_prompt_reads_chat_and_completions() -> None:
    assert extract_prompt({"messages": [{"role": "user", "content": "hello"}]}) == "hello"
    assert extract_prompt({"prompt": "legacy"}) == "legacy"
    nested = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "write python"}]}
        ]
    }
    assert extract_prompt(nested) == "write python"


def test_preview_parser_reads_selected_model() -> None:
    assert selected_model_from_preview({"selected_model": "Phi-2"}) == "Phi-2"
    assert selected_model_from_preview({"recommended_models": ["Qwen3-32B"]}) == "Qwen3-32B"


def test_http_router_client_uses_preview_api() -> None:
    server = FakePreviewServer()
    server.start()
    try:
        router = HttpSemanticRouter(server.url, timeout_s=2.0)

        async def run() -> str:
            return await router.select_model(
                {
                    "model": "junctions/auto",
                    "messages": [{"role": "user", "content": "write a python function"}],
                }
            )

        import asyncio

        selected = asyncio.run(run())
        assert selected == "Qwen3-32B"
        assert server.requests[0]["model"] == "vllm-sr/auto"
        assert "python" in server.requests[0]["text"]
    finally:
        server.stop()


def test_auto_route_promotes_selected_model(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(ssd / "Qwen3-32B")
    router = FakeSemanticRouter(selected="Qwen3-32B")
    _cfg, catalog, workers, controller, upstream, _router, app = _stack(
        tmp_path, ssd=ssd, router=router
    )
    _set_size(controller.config.catalog.database, "Qwen3-32B", gb_to_bytes(10))
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "junctions/auto",
                    "messages": [{"role": "user", "content": "write a python function"}],
                },
            )
        assert response.status_code == 200
        assert response.headers["x-junctions-selected-model"] == "Qwen3-32B"
        assert len(router.calls) == 1
        worker = workers.get("Qwen3-32B")
        assert worker is not None and worker.awake
        assert workers.get("Phi-2") is None
        assert json.loads(upstream.calls[0]["body"])["model"] == "Qwen3-32B"
        assert upstream.calls[0]["url"] == f"{worker.endpoint}/v1/chat/completions"
    finally:
        _close(catalog, workers, controller)


def test_explicit_catalog_name_skips_router(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(ssd / "Qwen3-32B")
    router = FakeSemanticRouter(selected="Qwen3-32B")
    _cfg, catalog, workers, controller, upstream, _router, app = _stack(
        tmp_path, ssd=ssd, router=router
    )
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
        assert router.calls == []
        assert "x-junctions-selected-model" not in response.headers
        assert workers.get("Phi-2") is not None
        assert workers.get("Qwen3-32B") is None
        assert json.loads(upstream.calls[0]["body"])["model"] == "Phi-2"
    finally:
        _close(catalog, workers, controller)


def test_auto_falls_back_when_fake_router_is_down(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(ssd / "Qwen3-32B")
    router = FakeSemanticRouter(unavailable=True)
    _cfg, catalog, workers, controller, upstream, _router, app = _stack(
        tmp_path, ssd=ssd, router=router
    )
    try:
        with TestClient(app) as client:
            first = client.post(
                "/v1/chat/completions",
                json={
                    "model": "Qwen3-32B",
                    "messages": [{"role": "user", "content": "warm last-used"}],
                },
            )
            auto = client.post(
                "/v1/chat/completions",
                json={
                    "model": "junctions/auto",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
        assert first.status_code == 200
        assert auto.status_code == 200
        assert auto.headers["x-junctions-selected-model"] == "Qwen3-32B"
        assert json.loads(upstream.calls[-1]["body"])["model"] == "Qwen3-32B"
        assert workers.get("Qwen3-32B") is not None
    finally:
        _close(catalog, workers, controller)


def test_auto_falls_back_to_default_when_router_http_is_down(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(ssd / "Qwen3-32B")
    router = HttpSemanticRouter("http://127.0.0.1:1", timeout_s=0.2)
    _cfg, catalog, workers, controller, upstream, _router, app = _stack(
        tmp_path, ssd=ssd, router=router
    )
    try:
        with TestClient(app) as client:
            auto = client.post(
                "/v1/chat/completions",
                json={
                    "model": "junctions/auto",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
        assert auto.status_code == 200
        assert auto.headers["x-junctions-selected-model"] == "Phi-2"
        assert json.loads(upstream.calls[0]["body"])["model"] == "Phi-2"
        assert workers.get("Phi-2") is not None
        views = controller.list_views()
        assert fallback_chat_model(views, default_model="Phi-2") == "Phi-2"
    finally:
        _close(catalog, workers, controller)


def test_auto_streaming_uses_selected_worker(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    write_checkpoint(ssd / "Qwen3-32B")
    chunks = [
        b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    upstream = FakeUpstream(stream_chunks=chunks)
    router = FakeSemanticRouter(selected="Phi-2")
    _cfg, catalog, workers, controller, _upstream, _router, app = _stack(
        tmp_path, ssd=ssd, router=router, upstream=upstream
    )
    try:
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "junctions/auto",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            ) as response:
                assert response.status_code == 200
                assert response.headers["x-junctions-selected-model"] == "Phi-2"
                body = b"".join(response.iter_bytes())
        assert body == b"".join(chunks)
        assert workers.get("Phi-2") is not None
        assert json.loads(upstream.calls[0]["body"])["model"] == "Phi-2"
    finally:
        _close(catalog, workers, controller)


def test_auto_completions_routes_then_proxies(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    upstream = FakeUpstream(body=b'{"id":"cmpl-legacy","object":"text_completion"}')
    router = FakeSemanticRouter(selected="Phi-2")
    _cfg, catalog, workers, controller, _upstream, _router, app = _stack(
        tmp_path, ssd=ssd, router=router, upstream=upstream
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/completions",
                json={"model": "junctions/auto", "prompt": "hello"},
            )
        assert response.status_code == 200
        assert response.headers["x-junctions-selected-model"] == "Phi-2"
        assert router.calls
        assert upstream.calls[0]["url"].endswith("/v1/completions")
        assert workers.get("Phi-2") is not None
    finally:
        _close(catalog, workers, controller)


def test_unknown_router_selection_falls_back_to_default(tmp_path: Path) -> None:
    ssd = tmp_path / "ssd"
    write_checkpoint(ssd / "Phi-2")
    router = FakeSemanticRouter(selected="not-in-catalog")
    _cfg, catalog, workers, controller, upstream, _router, app = _stack(
        tmp_path, ssd=ssd, router=router
    )
    try:
        with TestClient(app) as client:
            auto = client.post(
                "/v1/chat/completions",
                json={
                    "model": "junctions/auto",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
        assert auto.status_code == 200
        assert auto.headers["x-junctions-selected-model"] == "Phi-2"
        assert json.loads(upstream.calls[0]["body"])["model"] == "Phi-2"
        assert workers.get("Phi-2") is not None
    finally:
        _close(catalog, workers, controller)
