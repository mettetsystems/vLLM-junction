"""OpenAI-compatible API: route junctions/auto, promote a catalog model, then proxy."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Protocol

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from junctions.catalog import Catalog, refresh_catalog
from junctions.config import JunctionsConfig, load_config
from junctions.metrics import JunctionsMetrics
from junctions.placement import (
    PIN_HDD,
    PIN_SSD,
    ModelView,
    PlacementController,
    PlacementError,
    hdd_is_mounted,
    ssd_is_mounted,
)
from junctions.router import (
    AUTO_MODEL_ID,
    SELECTED_MODEL_HEADER,
    HttpSemanticRouter,
    RouterError,
    SemanticRouter,
    is_auto_model,
    resolve_auto_model,
)
from junctions.workers import (
    GpuStartError,
    PlacementCapacityError,
    WorkerError,
    WorkerManager,
    WorkerRecord,
)

CHAT_PATH = "/v1/chat/completions"
COMPLETIONS_PATH = "/v1/completions"
IMAGES_PATH = "/v1/images/generations"
UI_DIR = Path(__file__).resolve().parent / "ui"
GRAFANA_ORIGINS = [
    "http://127.0.0.1:3000",
    "http://localhost:3000",
]
HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


class ApiError(Exception):
    """Client-facing API failure with an HTTP status and OpenAI error type."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param


@dataclass
class UpstreamResult:
    status_code: int
    headers: dict[str, str]
    body: bytes
    stream: AsyncIterator[bytes] | None = None
    closer: Any = None

    async def aclose(self) -> None:
        closer = self.closer
        self.closer = None
        if closer is None:
            return
        result = closer()
        if asyncio.iscoroutine(result):
            await result


class Upstream(Protocol):
    async def send(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        stream: bool,
    ) -> UpstreamResult:
        ...


class HttpUpstream:
    """Forward requests to a local vLLM worker, including SSE streams."""

    def __init__(self, timeout_s: float = 600.0) -> None:
        self.timeout = httpx.Timeout(connect=10.0, read=timeout_s, write=60.0, pool=10.0)

    async def send(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        stream: bool,
    ) -> UpstreamResult:
        client = httpx.AsyncClient(timeout=self.timeout)
        try:
            request = client.build_request(method, url, headers=headers, content=body)
            response = await client.send(request, stream=stream)
        except Exception:
            await client.aclose()
            raise

        forwarded = _filter_headers(response.headers)
        if not stream:
            try:
                payload = await response.aread()
            finally:
                await response.aclose()
                await client.aclose()
            return UpstreamResult(
                status_code=response.status_code,
                headers=forwarded,
                body=payload,
            )

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in response.aiter_bytes():
                    yield chunk
            finally:
                await response.aclose()
                await client.aclose()

        async def close() -> None:
            await response.aclose()
            await client.aclose()

        return UpstreamResult(
            status_code=response.status_code,
            headers=forwarded,
            body=b"",
            stream=chunks(),
            closer=close,
        )


@dataclass
class ApiRuntime:
    config: JunctionsConfig
    catalog: Catalog
    workers: WorkerManager
    placement: PlacementController
    upstream: Upstream
    metrics: JunctionsMetrics
    router: SemanticRouter
    owns_runtime: bool


def bind_address(
    config: JunctionsConfig,
    *,
    host: str | None = None,
    port: int | None = None,
) -> tuple[str, int]:
    return (host or config.api.host, int(port if port is not None else config.api.port))


def openai_error(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"message": message, "type": error_type}
    if code is not None:
        payload["code"] = code
    if param is not None:
        payload["param"] = param
    return {"error": payload}


def _filter_headers(headers: Any) -> dict[str, str]:
    filtered: dict[str, str] = {}
    items = headers.items() if hasattr(headers, "items") else headers
    for key, value in items:
        if str(key).lower() in HOP_BY_HOP_HEADERS:
            continue
        filtered[str(key)] = str(value)
    return filtered


def _unix_created(stamp: str | None) -> int:
    if not stamp:
        return int(datetime.now(timezone.utc).timestamp())
    text = stamp.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return int(datetime.now(timezone.utc).timestamp())
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp())


def _model_card(view: ModelView) -> dict[str, Any]:
    return {
        "id": view.entry.name,
        "object": "model",
        "created": _unix_created(view.entry.first_seen_at),
        "owned_by": "junctions",
    }


def _auto_model_card() -> dict[str, Any]:
    return {
        "id": AUTO_MODEL_ID,
        "object": "model",
        "created": int(datetime.now(timezone.utc).timestamp()),
        "owned_by": "junctions",
    }


def _admin_model(view: ModelView) -> dict[str, Any]:
    worker = view.worker
    return {
        "name": view.entry.name,
        "tier": view.tier,
        "residency": view.state.residency,
        "storage": view.entry.storage,
        "pin": view.state.pin,
        "path": view.entry.path,
        "size_bytes": view.entry.size_bytes,
        "architecture": view.entry.architecture,
        "model_type": view.entry.model_type,
        "weight_format": view.entry.weight_format,
        "last_used_at": view.state.last_used_at,
        "gpu_index": view.state.gpu_index,
        "port": view.state.port,
        "active_requests": view.state.active_requests,
        "awake": bool(worker is not None and worker.awake),
        "sleeping": bool(worker is not None and worker.sleeping),
    }


def _require_admin_model(payload: dict[str, Any]) -> str:
    raw = payload.get("model")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise ApiError(
            400,
            "model is required; specify a catalog model name",
            param="model",
            code="missing_model",
        )
    if not isinstance(raw, str):
        raise ApiError(400, "model must be a string", param="model")
    return raw.strip()


def _optional_pin(payload: dict[str, Any]) -> str | None:
    if "pin" not in payload:
        raise ApiError(400, "pin is required", param="pin", code="missing_pin")
    pin = payload.get("pin")
    if pin is None:
        return None
    if not isinstance(pin, str):
        raise ApiError(400, "pin must be a string or null", param="pin")
    value = pin.strip().lower()
    if value in {"", "none", "null"}:
        return None
    if value not in {PIN_SSD, PIN_HDD}:
        raise ApiError(400, f"unsupported pin: {pin}", param="pin", code="unsupported_pin")
    return value


def _wants_stream(payload: dict[str, Any]) -> bool:
    value = payload.get("stream", False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _parse_json_body(raw: bytes) -> dict[str, Any]:
    if not raw:
        raise ApiError(400, "request body is required", param="body")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApiError(400, "request body must be JSON", param="body") from exc
    if not isinstance(payload, dict):
        raise ApiError(400, "request body must be a JSON object", param="body")
    return payload


def _require_model_name(payload: dict[str, Any]) -> str:
    raw = payload.get("model")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise ApiError(
            400,
            "model is required; specify a catalog model name",
            param="model",
            code="missing_model",
        )
    if not isinstance(raw, str):
        raise ApiError(400, "model must be a string", param="model")
    return raw.strip()


def _error_response(exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=openai_error(
            exc.message,
            error_type=exc.error_type,
            code=exc.code,
            param=exc.param,
        ),
    )


def _map_runtime_error(exc: BaseException) -> ApiError:
    if isinstance(exc, ApiError):
        return exc
    if isinstance(exc, PlacementError):
        message = str(exc)
        if message.startswith("unknown model:"):
            return ApiError(
                404,
                message,
                error_type="invalid_request_error",
                code="model_not_found",
                param="model",
            )
        if message.startswith("cannot unload in-use model:"):
            return ApiError(
                409,
                message,
                error_type="invalid_request_error",
                code="model_in_use",
                param="model",
            )
        if message.startswith("unsupported pin:"):
            return ApiError(
                400,
                message,
                error_type="invalid_request_error",
                code="unsupported_pin",
                param="pin",
            )
        return ApiError(503, message, error_type="server_error", code="placement_error")
    if isinstance(exc, PlacementCapacityError):
        return ApiError(503, str(exc), error_type="server_error", code="capacity_error")
    if isinstance(exc, GpuStartError):
        return ApiError(503, str(exc), error_type="server_error", code="gpu_in_use")
    if isinstance(exc, RouterError):
        return ApiError(503, str(exc), error_type="server_error", code="router_error")
    if isinstance(exc, WorkerError):
        return ApiError(502, str(exc), error_type="server_error", code="worker_error")
    if isinstance(exc, httpx.HTTPError):
        return ApiError(
            502,
            f"worker proxy failed: {exc}",
            error_type="server_error",
            code="proxy_error",
        )
    return ApiError(500, str(exc), error_type="server_error", code="internal_error")


def create_app(
    config: JunctionsConfig | None = None,
    *,
    catalog: Catalog | None = None,
    workers: WorkerManager | None = None,
    placement: PlacementController | None = None,
    upstream: Upstream | None = None,
    metrics: JunctionsMetrics | None = None,
    router: SemanticRouter | None = None,
    refresh: bool | None = None,
) -> FastAPI:
    """Build the Junctions ASGI app. Tests inject catalog, workers, and a fake upstream."""

    resolved = config or load_config()
    owns_runtime = catalog is None and workers is None and placement is None
    should_refresh = owns_runtime if refresh is None else refresh

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime: ApiRuntime = app.state.runtime
        try:
            yield
        finally:
            if runtime.owns_runtime:
                runtime.workers.stop_all()
                runtime.placement.close()
                runtime.catalog.close()

    app = FastAPI(title="vLLM Junction", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=GRAFANA_ORIGINS,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    if should_refresh:
        refresh_catalog(resolved)

    owned_catalog = catalog or Catalog(resolved.catalog.database)
    owned_workers = workers or WorkerManager(resolved)
    owned_placement = placement or PlacementController(resolved, owned_catalog, owned_workers)
    app.state.runtime = ApiRuntime(
        config=resolved,
        catalog=owned_catalog,
        workers=owned_workers,
        placement=owned_placement,
        upstream=upstream or HttpUpstream(),
        metrics=metrics or JunctionsMetrics(),
        router=router
        or HttpSemanticRouter(
            resolved.router.management_url,
            entrypoint=resolved.router.entrypoint,
            timeout_s=resolved.router.timeout_s,
        ),
        owns_runtime=owns_runtime,
    )

    @app.get("/health")
    @app.get("/healthz")
    async def health(request: Request) -> dict[str, Any]:
        runtime: ApiRuntime = request.app.state.runtime
        models = runtime.catalog.list_models()
        workers_now = runtime.workers.list_workers()
        return {
            "status": "ok",
            "service": "vllm-junctions",
            "models": len(models),
            "workers": len(workers_now),
            "port": runtime.config.api.port,
            "auto_model": AUTO_MODEL_ID,
        }

    @app.get("/metrics")
    async def metrics_endpoint(request: Request) -> Response:
        runtime: ApiRuntime = request.app.state.runtime
        runtime.metrics.refresh(runtime.placement.list_views())
        return Response(
            content=runtime.metrics.render(),
            media_type=runtime.metrics.content_type,
        )

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:
        runtime: ApiRuntime = request.app.state.runtime
        cards = [_auto_model_card(), *[_model_card(view) for view in runtime.placement.list_views()]]
        return {"object": "list", "data": cards}

    @app.get("/v1/models/{model_id:path}")
    async def get_model(model_id: str, request: Request) -> JSONResponse:
        runtime: ApiRuntime = request.app.state.runtime
        name = model_id.strip()
        if is_auto_model(name):
            return JSONResponse(_auto_model_card())
        try:
            view = runtime.placement.view(name)
        except PlacementError as exc:
            return _error_response(_map_runtime_error(exc))
        return JSONResponse(_model_card(view))

    @app.post(CHAT_PATH)
    async def chat_completions(request: Request) -> Response:
        return await _proxy_completion(request, CHAT_PATH)

    @app.post(COMPLETIONS_PATH)
    async def completions(request: Request) -> Response:
        return await _proxy_completion(request, COMPLETIONS_PATH)

    @app.post(IMAGES_PATH)
    async def image_generations(request: Request) -> Response:
        return await _proxy_completion(request, IMAGES_PATH)

    @app.get("/admin/models")
    async def admin_models(request: Request) -> dict[str, Any]:
        runtime: ApiRuntime = request.app.state.runtime
        return {
            "object": "list",
            "data": [_admin_model(view) for view in runtime.placement.list_views()],
            "storage": {
                "ssd_mounted": ssd_is_mounted(runtime.config),
                "hdd_mounted": hdd_is_mounted(runtime.config),
            },
        }

    @app.post("/admin/load")
    async def admin_load(request: Request) -> JSONResponse:
        return await _admin_action(request, "load")

    @app.post("/admin/unload")
    async def admin_unload(request: Request) -> JSONResponse:
        return await _admin_action(request, "unload")

    @app.post("/admin/pin")
    async def admin_pin(request: Request) -> JSONResponse:
        return await _admin_action(request, "pin")

    @app.get("/")
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/ui/", status_code=307)

    @app.get("/ui")
    async def ui_redirect() -> RedirectResponse:
        return RedirectResponse(url="/ui/", status_code=307)

    @app.get("/ui/")
    async def ui_index() -> FileResponse:
        return FileResponse(UI_DIR / "index.html")

    if UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")

    return app


async def _admin_action(request: Request, action: str) -> JSONResponse:
    runtime: ApiRuntime = request.app.state.runtime
    raw = await request.body()
    try:
        payload = _parse_json_body(raw)
        model_name = _require_admin_model(payload)
        pin = _optional_pin(payload) if action == "pin" else None
    except ApiError as exc:
        return _error_response(exc)

    started = time.perf_counter()
    try:
        if action == "load":
            await asyncio.to_thread(runtime.placement.promote, model_name)
            runtime.metrics.observe_load(model_name, time.perf_counter() - started)
        elif action == "unload":
            await asyncio.to_thread(runtime.placement.unload, model_name)
        elif action == "pin":
            await asyncio.to_thread(runtime.placement.set_pin, model_name, pin)
        else:
            raise ApiError(500, f"unknown admin action: {action}", error_type="server_error")
        view = runtime.placement.view(model_name)
        return JSONResponse({"object": "model", "data": _admin_model(view)})
    except Exception as exc:
        if action == "load":
            runtime.metrics.observe_load(model_name, time.perf_counter() - started)
        return _error_response(_map_runtime_error(exc))


async def _proxy_completion(request: Request, path: str) -> Response:
    runtime: ApiRuntime = request.app.state.runtime
    raw = await request.body()
    try:
        payload = _parse_json_body(raw)
        model_name = _require_model_name(payload)
    except ApiError as exc:
        return _error_response(exc)

    stream = _wants_stream(payload)
    began = False
    handed_off = False
    started = time.perf_counter()
    selected_header: str | None = None
    try:
        if is_auto_model(model_name):
            decision = await resolve_auto_model(
                payload,
                router=runtime.router,
                views=runtime.placement.list_views(),
                default_model=runtime.config.router.default_model,
            )
            model_name = decision.model_name
            selected_header = model_name
            payload = dict(payload)
            payload["model"] = model_name
            raw = json.dumps(payload).encode("utf-8")
        runtime.metrics.inc_request(model_name, path)
        worker = await asyncio.to_thread(runtime.placement.begin_request, model_name)
        began = True
        runtime.metrics.observe_load(model_name, time.perf_counter() - started)
        response = await _forward(
            runtime, worker, path, request, raw, stream, selected_model=selected_header
        )
        if isinstance(response, StreamingResponse):
            handed_off = True
        return response
    except Exception as exc:
        if not began:
            runtime.metrics.observe_load(model_name, time.perf_counter() - started)
        return _error_response(_map_runtime_error(exc))
    finally:
        if began and not handed_off:
            await asyncio.to_thread(runtime.placement.end_request, model_name)


async def _forward(
    runtime: ApiRuntime,
    worker: WorkerRecord,
    path: str,
    request: Request,
    body: bytes,
    stream: bool,
    selected_model: str | None = None,
) -> Response:
    headers = {
        "content-type": request.headers.get("content-type", "application/json"),
        "accept": request.headers.get(
            "accept", "text/event-stream" if stream else "application/json"
        ),
    }
    authorization = request.headers.get("authorization")
    if authorization:
        headers["authorization"] = authorization

    url = f"{worker.endpoint}{path}"
    result = await runtime.upstream.send(
        method="POST",
        url=url,
        headers=headers,
        body=body,
        stream=stream,
    )

    media_type = result.headers.get("content-type") or result.headers.get("Content-Type")
    extra_headers = {
        key: value
        for key, value in result.headers.items()
        if key.lower() not in {"content-type", "content-length"}
    }
    if selected_model:
        extra_headers[SELECTED_MODEL_HEADER] = selected_model
    if stream and result.stream is not None:
        model_name = worker.model_name

        async def relay() -> AsyncIterator[bytes]:
            try:
                async for chunk in result.stream:
                    yield chunk
            finally:
                await result.aclose()
                await asyncio.to_thread(runtime.placement.end_request, model_name)

        return StreamingResponse(
            relay(),
            status_code=result.status_code,
            media_type=media_type or "text/event-stream",
            headers=extra_headers,
        )

    try:
        payload = result.body
        if result.stream is not None:
            collected = bytearray()
            async for chunk in result.stream:
                collected.extend(chunk)
            payload = bytes(collected)
        return Response(
            content=payload,
            status_code=result.status_code,
            media_type=media_type or "application/json",
            headers=extra_headers,
        )
    finally:
        await result.aclose()


def run_server(
    config: JunctionsConfig | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
) -> None:
    import uvicorn

    resolved = config or load_config()
    bind_host, bind_port = bind_address(resolved, host=host, port=port)
    uvicorn.run(create_app(resolved), host=bind_host, port=bind_port)
