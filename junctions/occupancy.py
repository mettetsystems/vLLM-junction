"""Detect foreign GPU occupants before a Junction worker loads a model."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

KIND_COMPUTE = "compute"
KIND_GRAPHICS = "graphics"
KIND_UNKNOWN = "unknown"


class GpuOccupancyError(RuntimeError):
    """Raised when GPU occupancy cannot be read or the target GPU is busy."""


class GpuProbeError(GpuOccupancyError):
    """Raised when NVIDIA GPU occupancy cannot be queried."""


class GpuInUseError(GpuOccupancyError):
    """Raised when a foreign compute process already holds the target GPU."""

    def __init__(self, report: str) -> None:
        super().__init__(report)
        self.report = report


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    process_name: str
    gpu_index: int
    gpu_uuid: str | None = None
    used_bytes: int | None = None
    kind: str = KIND_UNKNOWN


@dataclass(frozen=True)
class GpuOccupancy:
    index: int
    name: str | None = None
    uuid: str | None = None
    processes: tuple[GpuProcess, ...] = ()


class GpuOccupancyProbe(Protocol):
    def snapshot(self) -> list[GpuOccupancy]:
        ...


class AllowAllOccupancy:
    """Skip live GPU process checks. Used when tests inject a fake inventory."""

    def snapshot(self) -> list[GpuOccupancy]:
        return []


@dataclass
class FakeGpuOccupancy:
    """In-memory GPU process listing for tests."""

    gpus: list[GpuOccupancy]
    error: Exception | None = None

    def snapshot(self) -> list[GpuOccupancy]:
        if self.error is not None:
            raise self.error
        return list(self.gpus)


def process_name_for_pid(pid: int) -> str:
    cmdline = Path(f"/proc/{pid}/cmdline")
    try:
        raw = cmdline.read_bytes()
    except OSError:
        raw = b""
    if raw:
        text = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        if text:
            return text
    comm = Path(f"/proc/{pid}/comm")
    try:
        text = comm.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        text = ""
    return text or f"pid {pid}"


def descendant_pids(roots: Iterable[int]) -> set[int]:
    """Return root PIDs plus children found under /proc."""

    owned = {int(pid) for pid in roots if int(pid) > 0}
    if not owned:
        return set()
    children: dict[int, list[int]] = {}
    proc = Path("/proc")
    try:
        entries = list(proc.iterdir())
    except OSError:
        return owned
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat = (entry / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        close = stat.rfind(")")
        if close < 0:
            continue
        fields = stat[close + 2 :].split()
        if len(fields) < 2:
            continue
        try:
            ppid = int(fields[1])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
    stack = list(owned)
    while stack:
        current = stack.pop()
        for child in children.get(current, ()):
            if child not in owned:
                owned.add(child)
                stack.append(child)
    return owned


def foreign_compute_processes(
    processes: Iterable[GpuProcess],
    *,
    gpu_index: int,
    own_pids: Iterable[int],
) -> list[GpuProcess]:
    owned = set(own_pids)
    foreign: list[GpuProcess] = []
    for process in processes:
        if process.gpu_index != gpu_index:
            continue
        if process.kind != KIND_COMPUTE:
            continue
        if process.pid in owned:
            continue
        foreign.append(process)
    return foreign


def format_bytes(nbytes: int | None) -> str:
    if nbytes is None:
        return "unknown"
    if nbytes < 0:
        return "unknown"
    mib = nbytes / (1024 * 1024)
    if mib >= 10:
        return f"{mib:.0f} MiB"
    return f"{mib:.1f} MiB"


def format_occupancy_report(
    *,
    gpu_index: int,
    occupancy: list[GpuOccupancy],
    reason: str,
) -> str:
    target = next((gpu for gpu in occupancy if gpu.index == gpu_index), None)
    target_name = target.name if target and target.name else "unknown GPU"
    target_uuid = target.uuid if target and target.uuid else "unknown UUID"
    lines = [
        f"GPU {gpu_index} ({target_name}, {target_uuid}) is already in use.",
        reason,
        "Current GPU processes:",
    ]
    listed = False
    for gpu in occupancy:
        gpu_name = gpu.name or "unknown GPU"
        gpu_uuid = gpu.uuid or "unknown UUID"
        if not gpu.processes:
            lines.append(f"- GPU {gpu.index} ({gpu_name}, {gpu_uuid}): no processes")
            listed = True
            continue
        for process in gpu.processes:
            listed = True
            uuid = process.gpu_uuid or gpu_uuid
            lines.append(
                "- "
                f"GPU {process.gpu_index} ({gpu_name}, {uuid}): "
                f"pid={process.pid} name={process.process_name} "
                f"memory={format_bytes(process.used_bytes)} type={process.kind}"
            )
    if not listed:
        lines.append("- none reported")
    return "\n".join(lines)


def assert_gpu_available(
    probe: GpuOccupancyProbe,
    *,
    gpu_index: int,
    own_pids: Iterable[int],
) -> None:
    try:
        occupancy = probe.snapshot()
    except GpuOccupancyError:
        raise
    except Exception as exc:
        raise GpuProbeError(
            f"NVIDIA GPU occupancy cannot be checked: {exc}"
        ) from exc
    processes = [process for gpu in occupancy for process in gpu.processes]
    owned = descendant_pids(own_pids)
    foreign = foreign_compute_processes(
        processes, gpu_index=gpu_index, own_pids=owned
    )
    if not foreign:
        return
    names = ", ".join(
        f"{item.process_name} (pid {item.pid})" for item in foreign
    )
    report = format_occupancy_report(
        gpu_index=gpu_index,
        occupancy=occupancy,
        reason=f"Foreign compute process holding the GPU: {names}.",
    )
    raise GpuInUseError(report)


def _decode_nvml(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _nvml_used_bytes(raw: Any) -> int | None:
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    if value < 0:
        return None
    # NVML reports an all-ones sentinel when memory is unavailable.
    if value >= 2**63 - 1:
        return None
    return value


def _nvml_processes(nvml: Any, handle: Any, gpu_index: int, gpu_uuid: str | None) -> list[GpuProcess]:
    found: dict[int, GpuProcess] = {}
    getters = (
        (KIND_COMPUTE, ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses")),
        (KIND_GRAPHICS, ("nvmlDeviceGetGraphicsRunningProcesses_v3", "nvmlDeviceGetGraphicsRunningProcesses")),
    )
    for kind, names in getters:
        procs: list[Any] = []
        for name in names:
            getter = getattr(nvml, name, None)
            if getter is None:
                continue
            try:
                procs = list(getter(handle) or [])
                break
            except Exception:
                procs = []
        for proc in procs:
            try:
                pid = int(proc.pid)
            except Exception:
                continue
            try:
                pname = _decode_nvml(nvml.nvmlSystemGetProcessName(pid))
            except Exception:
                pname = process_name_for_pid(pid)
            used = _nvml_used_bytes(getattr(proc, "usedGpuMemory", None))
            existing = found.get(pid)
            if existing is not None and existing.kind == KIND_COMPUTE:
                continue
            found[pid] = GpuProcess(
                pid=pid,
                process_name=pname or (existing.process_name if existing else process_name_for_pid(pid)),
                gpu_index=gpu_index,
                gpu_uuid=gpu_uuid,
                used_bytes=used if used is not None else (existing.used_bytes if existing else None),
                kind=KIND_COMPUTE if kind == KIND_COMPUTE or (existing and existing.kind == KIND_COMPUTE) else kind,
            )
    return list(found.values())


class NvmlGpuOccupancy:
    """Read GPU processes from NVML."""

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

    @property
    def ready(self) -> bool:
        return self._ready and self._nvml is not None

    def snapshot(self) -> list[GpuOccupancy]:
        if not self.ready or self._nvml is None:
            raise GpuProbeError("NVML is unavailable")
        nvml = self._nvml
        try:
            count = int(nvml.nvmlDeviceGetCount())
        except Exception as exc:
            raise GpuProbeError(f"NVML could not list GPUs: {exc}") from exc
        if count <= 0:
            raise GpuProbeError("no NVIDIA GPU is available")
        found: list[GpuOccupancy] = []
        for index in range(count):
            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
                name = _decode_nvml(nvml.nvmlDeviceGetName(handle))
                uuid = _decode_nvml(nvml.nvmlDeviceGetUUID(handle))
            except Exception as exc:
                raise GpuProbeError(f"NVML could not read GPU {index}: {exc}") from exc
            processes = tuple(_nvml_processes(nvml, handle, index, uuid))
            found.append(
                GpuOccupancy(index=index, name=name, uuid=uuid, processes=processes)
            )
        return found


def _run_nvidia_smi(args: list[str]) -> str:
    binary = shutil.which("nvidia-smi")
    if binary is None:
        raise GpuProbeError("nvidia-smi is not available")
    try:
        completed = subprocess.run(  # noqa: S603
            [binary, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GpuProbeError(f"nvidia-smi failed: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise GpuProbeError(
            f"nvidia-smi exited {completed.returncode}"
            + (f": {detail}" if detail else "")
        )
    return completed.stdout


def parse_nvidia_smi_gpu_table(text: str) -> list[GpuOccupancy]:
    gpus: list[GpuOccupancy] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 2:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        uuid = parts[1]
        name = parts[2] if len(parts) > 2 else None
        gpus.append(GpuOccupancy(index=index, name=name, uuid=uuid, processes=()))
    return gpus


def parse_nvidia_smi_compute_apps(text: str, uuid_to_index: dict[str, int]) -> list[GpuProcess]:
    processes: list[GpuProcess] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 3:
            continue
        uuid, pid_s, name = parts[0], parts[1], parts[2]
        memory_s = parts[3] if len(parts) > 3 else ""
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        gpu_index = uuid_to_index.get(uuid)
        if gpu_index is None:
            continue
        used_bytes = None
        if memory_s and memory_s.upper() not in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
            try:
                used_bytes = int(float(memory_s)) * 1024 * 1024
            except ValueError:
                used_bytes = None
        processes.append(
            GpuProcess(
                pid=pid,
                process_name=name or process_name_for_pid(pid),
                gpu_index=gpu_index,
                gpu_uuid=uuid,
                used_bytes=used_bytes,
                kind=KIND_COMPUTE,
            )
        )
    return processes


def parse_nvidia_smi_pids(text: str, bus_to_index: dict[str, int], uuid_by_index: dict[int, str]) -> list[GpuProcess]:
    """Parse `nvidia-smi -q -d PIDS` process blocks."""

    processes: list[GpuProcess] = []
    current_bus: str | None = None
    current: dict[str, str] = {}

    def flush() -> None:
        if current_bus is None or "pid" not in current:
            return
        gpu_index = bus_to_index.get(current_bus)
        if gpu_index is None:
            gpu_index = bus_to_index.get(current_bus.replace("00000000:", ""))
        if gpu_index is None:
            return
        try:
            pid = int(current["pid"])
        except ValueError:
            return
        kind_raw = current.get("type", "").upper()
        if kind_raw.startswith("C"):
            kind = KIND_COMPUTE
        elif kind_raw.startswith("G"):
            kind = KIND_GRAPHICS
        else:
            kind = KIND_UNKNOWN
        used_bytes = None
        memory = current.get("memory", "")
        digits = "".join(ch for ch in memory if ch.isdigit() or ch == ".")
        if digits:
            try:
                used_bytes = int(float(digits)) * 1024 * 1024
            except ValueError:
                used_bytes = None
        processes.append(
            GpuProcess(
                pid=pid,
                process_name=current.get("name") or process_name_for_pid(pid),
                gpu_index=gpu_index,
                gpu_uuid=uuid_by_index.get(gpu_index),
                used_bytes=used_bytes,
                kind=kind,
            )
        )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("GPU "):
            flush()
            current = {}
            current_bus = line.split("GPU ", 1)[1].strip()
            continue
        if line.startswith("Process ID"):
            flush()
            current = {"pid": line.split(":", 1)[1].strip()}
            continue
        if ":" not in line:
            continue
        key, value = [part.strip() for part in line.split(":", 1)]
        lowered = key.lower()
        if lowered == "type":
            current["type"] = value
        elif lowered == "name":
            current["name"] = value
        elif lowered == "used gpu memory":
            current["memory"] = value
    flush()
    return processes


class NvidiaSmiGpuOccupancy:
    """Read GPU processes from nvidia-smi when NVML is unavailable."""

    def snapshot(self) -> list[GpuOccupancy]:
        gpu_text = _run_nvidia_smi(
            ["--query-gpu=index,uuid,name", "--format=csv,noheader"]
        )
        gpus = parse_nvidia_smi_gpu_table(gpu_text)
        if not gpus:
            raise GpuProbeError("nvidia-smi reported no NVIDIA GPU")
        uuid_to_index = {gpu.uuid: gpu.index for gpu in gpus if gpu.uuid}
        uuid_by_index = {gpu.index: gpu.uuid for gpu in gpus if gpu.uuid}
        processes: list[GpuProcess] = []
        try:
            pids_text = _run_nvidia_smi(["-q", "-d", "PIDS"])
            bus_text = _run_nvidia_smi(
                ["--query-gpu=index,pci.bus_id,uuid", "--format=csv,noheader"]
            )
            bus_to_index: dict[str, int] = {}
            for line in bus_text.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) < 2:
                    continue
                try:
                    index = int(parts[0])
                except ValueError:
                    continue
                bus = parts[1]
                bus_to_index[bus] = index
                if bus.startswith("00000000:"):
                    bus_to_index[bus[len("00000000:") :]] = index
            processes = parse_nvidia_smi_pids(pids_text, bus_to_index, uuid_by_index)
        except GpuProbeError:
            processes = []
        if not processes:
            compute_text = _run_nvidia_smi(
                [
                    "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ]
            )
            processes = parse_nvidia_smi_compute_apps(compute_text, uuid_to_index)
        by_gpu: dict[int, list[GpuProcess]] = {gpu.index: [] for gpu in gpus}
        for process in processes:
            by_gpu.setdefault(process.gpu_index, []).append(process)
        return [
            GpuOccupancy(
                index=gpu.index,
                name=gpu.name,
                uuid=gpu.uuid,
                processes=tuple(by_gpu.get(gpu.index, ())),
            )
            for gpu in gpus
        ]


class LiveGpuOccupancy:
    """Prefer NVML, then nvidia-smi. Fail if neither can list GPUs."""

    def __init__(
        self,
        *,
        nvml: NvmlGpuOccupancy | None = None,
        smi: NvidiaSmiGpuOccupancy | None = None,
    ) -> None:
        self.nvml = nvml if nvml is not None else NvmlGpuOccupancy()
        self.smi = smi if smi is not None else NvidiaSmiGpuOccupancy()

    def snapshot(self) -> list[GpuOccupancy]:
        errors: list[str] = []
        if self.nvml.ready:
            try:
                return self.nvml.snapshot()
            except GpuProbeError as exc:
                errors.append(str(exc))
        else:
            errors.append("NVML is unavailable")
        try:
            return self.smi.snapshot()
        except GpuProbeError as exc:
            errors.append(str(exc))
        joined = "; ".join(errors) if errors else "no NVIDIA probe succeeded"
        raise GpuProbeError(
            "NVIDIA GPU occupancy cannot be checked: "
            f"{joined}. Install the NVIDIA driver and nvidia-smi, or the "
            "optional nvidia-ml-py package."
        )


def default_gpu_occupancy() -> GpuOccupancyProbe:
    return LiveGpuOccupancy()


def occupancy_for_inventory(*, inventory_injected: bool) -> GpuOccupancyProbe:
    if inventory_injected:
        return AllowAllOccupancy()
    return default_gpu_occupancy()
