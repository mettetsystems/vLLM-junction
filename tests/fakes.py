"""Fake GPU, process, HTTP, RAM, copy, and upstream backends for tests."""

from __future__ import annotations

import json
import shutil
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, AsyncIterator

from junctions.api import UpstreamResult
from junctions.workers import GpuInfo, gb_to_bytes


def gpu(index: int, name: str, total_gb: float, free_gb: float | None = None) -> GpuInfo:
    total = gb_to_bytes(total_gb)
    free = gb_to_bytes(total_gb if free_gb is None else free_gb)
    return GpuInfo(
        index=index,
        name=name,
        total_bytes=total,
        free_bytes=free,
        used_bytes=total - free,
    )


@dataclass
class FakeProcess:
    pid: int
    argv: list[str]
    env: dict[str, str]
    returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


@dataclass
class FakeLauncher:
    started: list[FakeProcess] = field(default_factory=list)
    _next_pid: int = 4000

    def start(self, argv: list[str], env: dict[str, str]) -> FakeProcess:
        process = FakeProcess(pid=self._next_pid, argv=list(argv), env=dict(env))
        self._next_pid += 1
        self.started.append(process)
        return process


@dataclass
class FakeWorkerClient:
    ready: set[tuple[str, int]] = field(default_factory=set)
    sleeping: dict[tuple[str, int], int] = field(default_factory=dict)
    sleep_calls: list[tuple[str, int, int]] = field(default_factory=list)
    wake_calls: list[tuple[str, int]] = field(default_factory=list)

    def wait_ready(self, host: str, port: int, timeout_s: float) -> None:
        self.ready.add((host, port))

    def sleep(self, host: str, port: int, level: int) -> None:
        self.sleep_calls.append((host, port, level))
        self.sleeping[(host, port)] = level

    def wake(self, host: str, port: int) -> None:
        self.wake_calls.append((host, port))
        self.sleeping.pop((host, port), None)

    def is_sleeping(self, host: str, port: int) -> bool:
        return (host, port) in self.sleeping


def sequential_ports(start: int, used: set[int], host: str) -> int:
    port = start
    while port in used:
        port += 1
    return port


@dataclass
class CountingMover:
    copies: list[tuple[Path, Path]] = field(default_factory=list)
    delay_s: float = 0.0

    def copy_tree(self, source: Path, destination: Path) -> None:
        self.copies.append((source, destination))
        if self.delay_s:
            time.sleep(self.delay_s)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination, symlinks=True)

    def remove_tree(self, path: Path) -> None:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


@dataclass
class FakeSemanticRouter:
    """In-process Semantic Router stand-in for junctions/auto tests."""

    selected: str = "Phi-2"
    unavailable: bool = False
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def select_model(self, payload: dict[str, Any]) -> str:
        from junctions.router import RouterUnavailable

        self.calls.append(dict(payload))
        if self.error is not None:
            raise self.error
        if self.unavailable:
            raise RouterUnavailable("semantic router is down")
        return self.selected


@dataclass
class FakeUpstream:
    """In-process stand-in for a vLLM worker HTTP API."""

    status: int = 200
    body: bytes = b'{"id":"cmpl-test","object":"chat.completion","choices":[]}'
    stream_chunks: list[bytes] | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    fail: Exception | None = None
    delay_s: float = 0.0

    async def send(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        stream: bool,
    ) -> UpstreamResult:
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers),
                "body": body,
                "stream": stream,
            }
        )
        if self.delay_s:
            await _async_sleep(self.delay_s)
        if self.fail is not None:
            raise self.fail
        if stream:
            chunks = self.stream_chunks or [
                b'data: {"id":"chatcmpl-test","choices":[{"delta":{"content":"hi"}}]}\n\n',
                b"data: [DONE]\n\n",
            ]

            async def gen() -> AsyncIterator[bytes]:
                for chunk in chunks:
                    yield chunk

            return UpstreamResult(
                status_code=self.status,
                headers={"content-type": "text/event-stream"},
                body=b"",
                stream=gen(),
            )
        return UpstreamResult(
            status_code=self.status,
            headers={"content-type": "application/json"},
            body=self.body,
        )


async def _async_sleep(delay_s: float) -> None:
    import asyncio

    await asyncio.sleep(delay_s)


class _FakeVllmHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/health", "/v1/models"}:
            payload = b'{"object":"list","data":[]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            payload = {}
        requests = getattr(self.server, "junctions_requests")
        requests.append({"path": self.path, "body": payload})
        if payload.get("stream"):
            body = (
                b'data: {"id":"chatcmpl-local","choices":[{"delta":{"content":"pong"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return
        response = {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "model": payload.get("model"),
            "choices": [{"message": {"role": "assistant", "content": "pong"}}],
        }
        encoded = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


@dataclass
class FakeVllmServer:
    host: str
    port: int
    requests: list[dict[str, Any]] = field(default_factory=list)
    _httpd: ThreadingHTTPServer | None = None
    _thread: threading.Thread | None = None

    def start(self) -> None:
        httpd = ThreadingHTTPServer((self.host, self.port), _FakeVllmHandler)
        httpd.junctions_requests = self.requests  # type: ignore[attr-defined]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self._httpd = httpd
        self._thread = thread

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None


@dataclass
class ServingLauncher:
    """Start a fake vLLM HTTP server on the port chosen by WorkerManager."""

    host: str = "127.0.0.1"
    started: list[FakeProcess] = field(default_factory=list)
    servers: dict[int, FakeVllmServer] = field(default_factory=dict)
    _next_pid: int = 5000

    def start(self, argv: list[str], env: dict[str, str]) -> FakeProcess:
        port = int(argv[argv.index("--port") + 1])
        host = argv[argv.index("--host") + 1] if "--host" in argv else self.host
        server = FakeVllmServer(host=host, port=port)
        server.start()
        self.servers[port] = server
        process = FakeProcess(pid=self._next_pid, argv=list(argv), env=dict(env))
        self._next_pid += 1
        self.started.append(process)
        original_terminate = process.terminate

        def terminate() -> None:
            server.stop()
            original_terminate()

        process.terminate = terminate  # type: ignore[method-assign]
        return process

    def stop_all(self) -> None:
        for server in list(self.servers.values()):
            server.stop()
        self.servers.clear()
