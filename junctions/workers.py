"""Start, sleep, wake, and stop one vLLM serve process per resident model."""

from __future__ import annotations

import math
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from junctions.catalog import is_gguf_model, is_image_model, resolve_gguf_file
from junctions.config import GpuPreference, JunctionsConfig, RuntimeConfig
from junctions.occupancy import (
    GpuInUseError,
    GpuOccupancyError,
    GpuOccupancyProbe,
    GpuProbeError,
    assert_gpu_available,
    occupancy_for_inventory,
)

BYTES_PER_GB = 1024 ** 3
MIN_GPU_UTILIZATION = 0.05


class WorkerError(RuntimeError):
    """Raised when a vLLM worker cannot be started or controlled."""


class PlacementCapacityError(WorkerError):
    """Raised when no GPU can accept another awake model."""


class GpuStartError(WorkerError):
    """Raised when a GPU worker cannot start because the GPU is busy or unreadable."""


def gb_to_bytes(value: float) -> int:
    return int(value * BYTES_PER_GB)


def bytes_to_gb(value: int) -> float:
    return value / BYTES_PER_GB


def ceil_gb(nbytes: int, *, digits: int = 1) -> float:
    if nbytes <= 0:
        return 0.0
    scale = 10 ** digits
    return math.ceil((nbytes / BYTES_PER_GB) * scale) / scale


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    total_bytes: int
    free_bytes: int
    used_bytes: int

    @property
    def total_gb(self) -> float:
        return bytes_to_gb(self.total_bytes)

    @property
    def free_gb(self) -> float:
        return bytes_to_gb(self.free_bytes)


class GpuInventory(Protocol):
    def devices(self) -> list[GpuInfo]:
        ...

    def reserve(self, index: int, nbytes: int) -> None:
        ...

    def release(self, index: int, nbytes: int) -> None:
        ...


class NvmlGpuInventory:
    """Read live GPU memory from NVML. Missing NVML or GPUs yields an empty list."""

    def __init__(self) -> None:
        self._nvml: Any | None = None
        self._ready = False
        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml  # type: ignore[import-not-found]
        except ImportError:
            return
        try:
            pynvml.nvmlInit()
        except Exception:
            return
        self._nvml = pynvml
        self._ready = True

    def devices(self) -> list[GpuInfo]:
        if not self._ready or self._nvml is None:
            return []
        nvml = self._nvml
        found: list[GpuInfo] = []
        try:
            count = int(nvml.nvmlDeviceGetCount())
        except Exception:
            return []
        for index in range(count):
            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
                raw_name = nvml.nvmlDeviceGetName(handle)
                name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
                memory = nvml.nvmlDeviceGetMemoryInfo(handle)
                found.append(
                    GpuInfo(
                        index=index,
                        name=name,
                        total_bytes=int(memory.total),
                        free_bytes=int(memory.free),
                        used_bytes=int(memory.used),
                    )
                )
            except Exception:
                continue
        return found

    def reserve(self, index: int, nbytes: int) -> None:
        return None

    def release(self, index: int, nbytes: int) -> None:
        return None


@dataclass
class FakeGpuInventory:
    """In-memory GPU list for tests and machines without NVIDIA devices."""

    gpus: list[GpuInfo]

    def devices(self) -> list[GpuInfo]:
        return list(self.gpus)

    def _replace(self, index: int, **changes: int | str) -> None:
        updated: list[GpuInfo] = []
        for gpu in self.gpus:
            if gpu.index != index:
                updated.append(gpu)
                continue
            payload = {
                "index": gpu.index,
                "name": gpu.name,
                "total_bytes": gpu.total_bytes,
                "free_bytes": gpu.free_bytes,
                "used_bytes": gpu.used_bytes,
            }
            payload.update(changes)
            updated.append(GpuInfo(**payload))  # type: ignore[arg-type]
        self.gpus = updated

    def reserve(self, index: int, nbytes: int) -> None:
        for gpu in self.gpus:
            if gpu.index == index:
                free = max(0, gpu.free_bytes - nbytes)
                used = min(gpu.total_bytes, gpu.used_bytes + nbytes)
                self._replace(index, free_bytes=free, used_bytes=used)
                return

    def release(self, index: int, nbytes: int) -> None:
        for gpu in self.gpus:
            if gpu.index == index:
                free = min(gpu.total_bytes, gpu.free_bytes + nbytes)
                used = max(0, gpu.used_bytes - nbytes)
                self._replace(index, free_bytes=free, used_bytes=used)
                return


def default_gpu_inventory() -> GpuInventory:
    inventory = NvmlGpuInventory()
    if inventory.devices():
        return inventory
    return inventory


@dataclass(frozen=True)
class GpuAssignment:
    gpu_index: int
    gpu_name: str
    slice_bytes: int
    gpu_memory_utilization: float
    cpu_offload_gb: float
    fits: bool
    reason: str


@dataclass
class PackingState:
    """Awake slices already committed on each GPU."""

    awake_bytes: dict[int, int] = field(default_factory=dict)

    def used(self, gpu_index: int) -> int:
        return self.awake_bytes.get(gpu_index, 0)

    def add(self, gpu_index: int, nbytes: int) -> None:
        self.awake_bytes[gpu_index] = self.used(gpu_index) + nbytes

    def remove(self, gpu_index: int, nbytes: int) -> None:
        self.awake_bytes[gpu_index] = max(0, self.used(gpu_index) - nbytes)


def match_preference(gpu: GpuInfo, preferences: tuple[GpuPreference, ...]) -> GpuPreference | None:
    lowered = gpu.name.lower()
    for preference in preferences:
        if preference.match.lower() in lowered:
            return preference
    return None


def ordered_gpus(
    devices: list[GpuInfo],
    preferences: tuple[GpuPreference, ...],
    weight_bytes: int,
) -> list[GpuInfo]:
    ranked: list[tuple[int, int, GpuInfo]] = []
    unmatched: list[GpuInfo] = []
    for gpu in devices:
        preference = match_preference(gpu, preferences)
        if preference is None:
            unmatched.append(gpu)
            continue
        if (
            preference.max_model_fit_gb is not None
            and weight_bytes > gb_to_bytes(preference.max_model_fit_gb)
        ):
            continue
        role_rank = 0 if preference.role == "primary" else 1
        pref_index = next(
            i for i, item in enumerate(preferences) if item.match == preference.match
        )
        ranked.append((role_rank, pref_index, gpu))
    ranked.sort(key=lambda item: (item[0], item[1], item[2].index))
    unmatched.sort(key=lambda gpu: gpu.total_bytes, reverse=True)
    return [item[2] for item in ranked] + unmatched


def utilization_for_slice(slice_bytes: int, total_bytes: int, reserve_bytes: int) -> float:
    if total_bytes <= 0:
        return MIN_GPU_UTILIZATION
    max_util = max(MIN_GPU_UTILIZATION, (total_bytes - reserve_bytes) / total_bytes)
    raw = slice_bytes / total_bytes
    return round(min(max(raw, MIN_GPU_UTILIZATION), max_util), 4)


def plan_gpu_assignment(
    *,
    weight_bytes: int,
    devices: list[GpuInfo],
    preferences: tuple[GpuPreference, ...],
    packing: PackingState,
    cuda_reserve_bytes: int,
    kv_overhead_bytes: int,
    allow_offload: bool = True,
) -> GpuAssignment | None:
    """Pick a GPU slice. Prefer packing on a GPU that currently has room."""

    candidates = ordered_gpus(devices, preferences, weight_bytes)
    if not candidates:
        return None

    fitting: list[GpuAssignment] = []
    offload_plans: list[GpuAssignment] = []

    for gpu in candidates:
        reserve = cuda_reserve_bytes
        usable_total = max(0, gpu.total_bytes - reserve)
        nvml_free = max(0, gpu.free_bytes - reserve)
        committed = packing.used(gpu.index)
        remaining = max(0, min(nvml_free, usable_total - committed))
        kv = kv_overhead_bytes
        weights_need = weight_bytes
        gpu_weights = min(weights_need, max(0, remaining - kv) if remaining > kv else 0)
        can_hold_all = weights_need + kv <= remaining and weights_need <= usable_total
        if can_hold_all:
            slice_bytes = weights_need + kv
            fitting.append(
                GpuAssignment(
                    gpu_index=gpu.index,
                    gpu_name=gpu.name,
                    slice_bytes=slice_bytes,
                    gpu_memory_utilization=utilization_for_slice(
                        slice_bytes, gpu.total_bytes, reserve
                    ),
                    cpu_offload_gb=0.0,
                    fits=True,
                    reason="packed",
                )
            )
            continue

        alone_capacity = usable_total
        # Offload only when this GPU cannot hold the weights even as the sole resident,
        # or when untracked consumers (display, foreign processes) leave too little free VRAM
        # and nothing of ours remains to evict on this GPU.
        foreign_pressure = committed == 0 and weights_need > nvml_free
        oversized = weights_need > alone_capacity or foreign_pressure
        if allow_offload and oversized and remaining > kv:
            gpu_budget = max(0, min(remaining, alone_capacity) - kv)
            if gpu_budget <= 0:
                continue
            offload_bytes = max(0, weights_need - gpu_budget)
            if offload_bytes <= 0:
                continue
            slice_bytes = gpu_budget + kv
            offload_plans.append(
                GpuAssignment(
                    gpu_index=gpu.index,
                    gpu_name=gpu.name,
                    slice_bytes=slice_bytes,
                    gpu_memory_utilization=utilization_for_slice(
                        slice_bytes, gpu.total_bytes, reserve
                    ),
                    cpu_offload_gb=ceil_gb(offload_bytes),
                    fits=True,
                    reason="cpu-offload",
                )
            )

    if fitting:
        return fitting[0]
    if offload_plans:
        return offload_plans[0]
    gpu = candidates[0]
    return GpuAssignment(
        gpu_index=gpu.index,
        gpu_name=gpu.name,
        slice_bytes=0,
        gpu_memory_utilization=0.0,
        cpu_offload_gb=0.0,
        fits=False,
        reason="insufficient-vram",
    )


def _looks_like_qwen3(*values: str | None) -> bool:
    blob = " ".join(value or "" for value in values).lower()
    return "qwen3" in blob


def resolve_serve_model_path(model_path: Path | str, weight_format: str | None = None) -> Path:
    path = Path(model_path)
    if is_gguf_model(weight_format=weight_format) or (
        path.is_dir() and any(path.glob("*.gguf"))
    ):
        return resolve_gguf_file(path)
    return path


def build_serve_command(
    *,
    model_path: Path | str,
    host: str,
    port: int,
    gpu_memory_utilization: float,
    served_model_name: str,
    cpu_offload_gb: float = 0.0,
    vllm_bin: str = "vllm",
    weight_format: str | None = None,
    model_type: str | None = None,
    architecture: str | None = None,
    gguf_tokenizer: str | None = None,
    enable_tool_calling: bool = True,
    image_backend: str = "auto",
    image_python: str | None = None,
) -> list[str]:
    serve_path = resolve_serve_model_path(model_path, weight_format)
    if is_image_model(weight_format=weight_format, model_type=model_type):
        backend = image_backend
        if backend == "auto":
            backend = "diffusers"
        if backend == "omni":
            return [
                vllm_bin,
                "serve",
                str(model_path),
                "--omni",
                "--host",
                host,
                "--port",
                str(port),
                "--enable-sleep-mode",
                "--enable-cpu-offload",
                "--served-model-name",
                served_model_name,
            ]
        python = image_python or "python3"
        return [
            python,
            "-m",
            "junctions.image_worker",
            "--model",
            str(model_path),
            "--host",
            host,
            "--port",
            str(port),
            "--served-model-name",
            served_model_name,
        ]

    command = [
        vllm_bin,
        "serve",
        str(serve_path),
        "--host",
        host,
        "--port",
        str(port),
        "--enable-sleep-mode",
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:.4f}",
        "--served-model-name",
        served_model_name,
    ]
    if is_gguf_model(weight_format=weight_format) or serve_path.suffix.lower() == ".gguf":
        tokenizer = gguf_tokenizer
        if tokenizer:
            command.extend(["--tokenizer", tokenizer, "--hf-config-path", tokenizer])
    if enable_tool_calling and _looks_like_qwen3(served_model_name, model_type, architecture):
        command.extend(
            [
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "hermes",
                "--reasoning-parser",
                "qwen3",
            ]
        )
    if cpu_offload_gb > 0:
        command.extend(["--cpu-offload-gb", f"{cpu_offload_gb:g}"])
    return command


class ProcessHandle(Protocol):
    pid: int

    def poll(self) -> int | None:
        ...

    def terminate(self) -> None:
        ...

    def kill(self) -> None:
        ...

    def wait(self, timeout: float | None = None) -> int:
        ...


class ProcessLauncher(Protocol):
    def start(self, argv: list[str], env: dict[str, str]) -> ProcessHandle:
        ...


class SubprocessLauncher:
    def start(self, argv: list[str], env: dict[str, str]) -> ProcessHandle:
        binary = argv[0]
        if shutil.which(binary) is None and not Path(binary).is_file():
            raise WorkerError(f"vLLM binary not found: {binary}")
        return subprocess.Popen(  # noqa: S603
            argv,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )


class WorkerClient(Protocol):
    def wait_ready(self, host: str, port: int, timeout_s: float) -> None:
        ...

    def sleep(self, host: str, port: int, level: int) -> None:
        ...

    def wake(self, host: str, port: int) -> None:
        ...

    def is_sleeping(self, host: str, port: int) -> bool:
        ...


def _http_request(url: str, method: str = "GET", timeout: float = 5.0) -> tuple[int, bytes]:
    request = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() if exc.fp is not None else b""
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise WorkerError(f"worker request failed: {url}: {exc}") from exc


class HttpWorkerClient:
    def wait_ready(self, host: str, port: int, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        last_error = "not ready"
        while time.monotonic() < deadline:
            for path in ("/health", "/v1/models"):
                try:
                    status, _ = _http_request(f"http://{host}:{port}{path}", timeout=2.0)
                    if 200 <= status < 300:
                        return
                    last_error = f"{path} returned {status}"
                except WorkerError as exc:
                    last_error = str(exc)
            time.sleep(0.2)
        raise WorkerError(f"vLLM worker on {host}:{port} did not become ready: {last_error}")

    def sleep(self, host: str, port: int, level: int) -> None:
        status, body = _http_request(
            f"http://{host}:{port}/sleep?level={int(level)}",
            method="POST",
            timeout=60.0,
        )
        if status >= 300:
            raise WorkerError(f"sleep failed on {host}:{port}: {status} {body!r}")

    def wake(self, host: str, port: int) -> None:
        status, body = _http_request(
            f"http://{host}:{port}/wake_up",
            method="POST",
            timeout=60.0,
        )
        if status >= 300:
            raise WorkerError(f"wake failed on {host}:{port}: {status} {body!r}")

    def is_sleeping(self, host: str, port: int) -> bool:
        try:
            status, body = _http_request(f"http://{host}:{port}/is_sleeping", timeout=5.0)
        except WorkerError:
            return False
        if status >= 300:
            return False
        text = body.decode("utf-8", errors="replace").strip().lower()
        return text in {"true", "1", "yes"} or '"is_sleeping": true' in text or '"sleeping": true' in text


@dataclass
class WorkerRecord:
    model_name: str
    model_path: Path
    host: str
    port: int
    gpu_index: int
    gpu_name: str
    slice_bytes: int
    gpu_memory_utilization: float
    cpu_offload_gb: float
    command: list[str]
    process: ProcessHandle
    sleeping: bool = False
    sleep_level: int | None = None

    @property
    def endpoint(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def awake(self) -> bool:
        return not self.sleeping and self.process.poll() is None


def allocate_port(start: int, used: set[int], host: str = "127.0.0.1") -> int:
    port = start
    while port < start + 1000:
        if port not in used and _port_free(host, port):
            return port
        port += 1
    raise WorkerError(f"no free worker port starting at {start}")


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


class WorkerManager:
    """Own one vLLM process per resident model."""

    def __init__(
        self,
        config: JunctionsConfig,
        *,
        inventory: GpuInventory | None = None,
        launcher: ProcessLauncher | None = None,
        client: WorkerClient | None = None,
        packing: PackingState | None = None,
        port_allocator: Callable[[int, set[int], str], int] | None = None,
        occupancy: GpuOccupancyProbe | None = None,
    ) -> None:
        self.config = config
        self.runtime: RuntimeConfig = config.runtime
        self.inventory = inventory or default_gpu_inventory()
        self.launcher = launcher or SubprocessLauncher()
        self.client = client or HttpWorkerClient()
        self.packing = packing or PackingState()
        self.port_allocator = port_allocator or allocate_port
        self.occupancy = occupancy or occupancy_for_inventory(
            inventory_injected=inventory is not None
        )
        self._workers: dict[str, WorkerRecord] = {}

    def _own_gpu_pids(self) -> set[int]:
        pids: set[int] = set()
        for worker in self._workers.values():
            if worker.process.poll() is None:
                pids.add(int(worker.process.pid))
        return pids

    def _ensure_gpu_idle(self, gpu_index: int) -> None:
        try:
            assert_gpu_available(
                self.occupancy,
                gpu_index=gpu_index,
                own_pids=self._own_gpu_pids(),
            )
        except GpuInUseError as exc:
            raise GpuStartError(exc.report) from exc
        except GpuProbeError as exc:
            raise GpuStartError(str(exc)) from exc
        except GpuOccupancyError as exc:
            raise GpuStartError(str(exc)) from exc

    def list_workers(self) -> list[WorkerRecord]:
        return list(self._workers.values())

    def get(self, model_name: str) -> WorkerRecord | None:
        return self._workers.get(model_name)

    def devices(self) -> list[GpuInfo]:
        return self.inventory.devices()

    def plan(
        self,
        weight_bytes: int,
        *,
        allow_offload: bool = True,
    ) -> GpuAssignment | None:
        return plan_gpu_assignment(
            weight_bytes=weight_bytes,
            devices=self.inventory.devices(),
            preferences=self.config.gpu.preference,
            packing=self.packing,
            cuda_reserve_bytes=gb_to_bytes(self.runtime.cuda_reserve_gb),
            kv_overhead_bytes=gb_to_bytes(self.runtime.kv_overhead_gb),
            allow_offload=allow_offload,
        )

    def start(
        self,
        *,
        model_name: str,
        model_path: Path | str,
        weight_bytes: int,
        assignment: GpuAssignment | None = None,
        weight_format: str | None = None,
        model_type: str | None = None,
        architecture: str | None = None,
    ) -> WorkerRecord:
        existing = self._workers.get(model_name)
        if existing is not None and existing.process.poll() is None:
            if existing.sleeping:
                return self.wake(model_name)
            return existing

        plan = assignment or self.plan(weight_bytes)
        if plan is None:
            raise PlacementCapacityError("no GPUs available")
        if not plan.fits:
            raise PlacementCapacityError(
                f"model {model_name} does not fit in free VRAM on {plan.gpu_name}"
            )

        self._ensure_gpu_idle(plan.gpu_index)

        used_ports = {worker.port for worker in self._workers.values()}
        port = self.port_allocator(self.runtime.worker_port_start, used_ports, self.runtime.worker_host)
        command = build_serve_command(
            model_path=model_path,
            host=self.runtime.worker_host,
            port=port,
            gpu_memory_utilization=plan.gpu_memory_utilization,
            served_model_name=model_name,
            cpu_offload_gb=plan.cpu_offload_gb,
            vllm_bin=self.runtime.vllm_bin,
            weight_format=weight_format,
            model_type=model_type,
            architecture=architecture,
            gguf_tokenizer=self.runtime.gguf_tokenizer,
            enable_tool_calling=self.runtime.enable_tool_calling,
            image_backend=self.runtime.image_backend,
            image_python=self.runtime.image_python,
        )
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(plan.gpu_index)
        project_root = str(self.config.project_root)
        env["PYTHONPATH"] = (
            project_root
            if not env.get("PYTHONPATH")
            else project_root + os.pathsep + env["PYTHONPATH"]
        )
        process = self.launcher.start(command, env)
        try:
            self.client.wait_ready(
                self.runtime.worker_host, port, self.runtime.start_timeout_s
            )
        except Exception:
            _stop_process(process)
            raise

        record = WorkerRecord(
            model_name=model_name,
            model_path=Path(model_path),
            host=self.runtime.worker_host,
            port=port,
            gpu_index=plan.gpu_index,
            gpu_name=plan.gpu_name,
            slice_bytes=plan.slice_bytes,
            gpu_memory_utilization=plan.gpu_memory_utilization,
            cpu_offload_gb=plan.cpu_offload_gb,
            command=command,
            process=process,
        )
        self._workers[model_name] = record
        self.packing.add(plan.gpu_index, plan.slice_bytes)
        self.inventory.reserve(plan.gpu_index, plan.slice_bytes)
        return record

    def sleep(self, model_name: str, level: int | None = None) -> WorkerRecord:
        record = self._require(model_name)
        sleep_level = self.runtime.sleep_level if level is None else level
        if record.sleeping and record.sleep_level == sleep_level:
            return record
        self.client.sleep(record.host, record.port, sleep_level)
        if not record.sleeping:
            self.packing.remove(record.gpu_index, record.slice_bytes)
            self.inventory.release(record.gpu_index, record.slice_bytes)
        record.sleeping = True
        record.sleep_level = sleep_level
        return record

    def wake(self, model_name: str, *, weight_bytes: int | None = None) -> WorkerRecord:
        record = self._require(model_name)
        if not record.sleeping:
            return record
        needed = weight_bytes if weight_bytes is not None else _weight_from_record(record, self.runtime)
        plan = self.plan(needed)
        original = next((gpu for gpu in self.inventory.devices() if gpu.index == record.gpu_index), None)
        if original is None:
            raise PlacementCapacityError(f"cannot wake {model_name}: GPU {record.gpu_index} is gone")
        reserve = gb_to_bytes(self.runtime.cuda_reserve_gb)
        remaining = max(0, original.free_bytes - reserve)
        committed = self.packing.used(record.gpu_index)
        remaining = max(0, min(remaining, original.total_bytes - reserve - committed))
        if remaining < record.slice_bytes:
            if plan is None or not plan.fits:
                raise PlacementCapacityError(f"cannot wake {model_name}: no free VRAM")
            # Process is bound to the GPU chosen at start via CUDA_VISIBLE_DEVICES.
            raise PlacementCapacityError(
                f"cannot wake {model_name}: original GPU {record.gpu_index} lacks free VRAM"
            )
        self._ensure_gpu_idle(record.gpu_index)
        self.client.wake(record.host, record.port)
        record.sleeping = False
        record.sleep_level = None
        self.packing.add(record.gpu_index, record.slice_bytes)
        self.inventory.reserve(record.gpu_index, record.slice_bytes)
        return record

    def stop(self, model_name: str) -> None:
        record = self._workers.pop(model_name, None)
        if record is None:
            return
        if not record.sleeping:
            self.packing.remove(record.gpu_index, record.slice_bytes)
            self.inventory.release(record.gpu_index, record.slice_bytes)
        _stop_process(record.process)

    def stop_all(self) -> None:
        for name in list(self._workers):
            self.stop(name)

    def _require(self, model_name: str) -> WorkerRecord:
        record = self._workers.get(model_name)
        if record is None:
            raise WorkerError(f"no worker for {model_name}")
        if record.process.poll() is not None:
            self._workers.pop(model_name, None)
            raise WorkerError(f"worker for {model_name} is not running")
        return record


def _weight_from_record(record: WorkerRecord, runtime: RuntimeConfig) -> int:
    kv = gb_to_bytes(runtime.kv_overhead_gb)
    gpu_weights = max(0, record.slice_bytes - kv)
    offload = gb_to_bytes(record.cpu_offload_gb)
    return gpu_weights + offload


def _stop_process(process: ProcessHandle) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=10)
        return
    except Exception:
        pass
    try:
        if isinstance(process, subprocess.Popen) and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except Exception:
        try:
            process.kill()
        except Exception:
            return
    try:
        process.wait(timeout=5)
    except Exception:
        return
