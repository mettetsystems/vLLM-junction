"""Minimal OpenAI-compatible FLUX image worker with sleep and wake."""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse


class ImageEngine:
    def __init__(self, model_path: str, served_model_name: str) -> None:
        self.model_path = model_path
        self.served_model_name = served_model_name
        self.pipe: Any = None
        self.sleeping = True

    def load(self) -> None:
        if self.pipe is not None:
            self.sleeping = False
            return
        import torch
        from diffusers import FluxPipeline

        pipe = FluxPipeline.from_pretrained(self.model_path, torch_dtype=torch.bfloat16)
        if torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        self.pipe = pipe
        self.sleeping = False

    def unload(self) -> None:
        pipe = self.pipe
        self.pipe = None
        self.sleeping = True
        if pipe is not None:
            del pipe
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.load()
        import torch

        prompt = str(payload.get("prompt") or "")
        size = str(payload.get("size") or "896x896")
        width, height = _parse_size(size)
        seed = int(payload.get("seed") or 42)
        steps = int(payload.get("num_inference_steps") or 4)
        image = self.pipe(
            prompt,
            width=width,
            height=height,
            guidance_scale=float(payload.get("guidance_scale") or 0.0),
            num_inference_steps=steps,
            max_sequence_length=int(payload.get("max_sequence_length") or 256),
            generator=torch.Generator("cpu").manual_seed(seed),
        ).images[0]
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return {
            "created": 0,
            "data": [{"b64_json": encoded}],
        }


def _parse_size(size: str) -> tuple[int, int]:
    try:
        width_s, height_s = size.lower().split("x", 1)
        return max(64, int(width_s)), max(64, int(height_s))
    except ValueError:
        return 896, 896


def make_handler(engine: ImageEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload: Any, status: int = 200, content_type: str = "application/json") -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in {"/health", "/healthz"}:
                self._send({"status": "ok", "sleeping": engine.sleeping})
                return
            if path == "/v1/models":
                self._send(
                    {
                        "object": "list",
                        "data": [{"id": engine.served_model_name, "object": "model"}],
                    }
                )
                return
            if path == "/is_sleeping":
                self._send({"is_sleeping": engine.sleeping})
                return
            self._send({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                payload = {}
            if path.startswith("/sleep"):
                engine.unload()
                self._send({"ok": True, "sleeping": True})
                return
            if path in {"/wake_up", "/wake"}:
                engine.load()
                self._send({"ok": True, "sleeping": False})
                return
            if path == "/v1/images/generations":
                try:
                    self._send(engine.generate(payload if isinstance(payload, dict) else {}))
                except Exception as exc:
                    self._send({"error": {"message": str(exc), "type": "server_error"}}, 500)
                return
            query = parse_qs(parsed.query)
            self._send({"error": f"unsupported path {path}", "query": query}, 404)

        def log_message(self, *_args: object) -> None:
            return

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve a local FLUX pipeline")
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--served-model-name", required=True)
    args = parser.parse_args(argv)
    engine = ImageEngine(args.model, args.served_model_name)
    engine.load()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"image worker {args.served_model_name} http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
