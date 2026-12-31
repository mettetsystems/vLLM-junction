from __future__ import annotations

from pathlib import Path

import pytest

from junctions.config import load_config
from junctions.occupancy import (
    KIND_COMPUTE,
    KIND_GRAPHICS,
    FakeGpuOccupancy,
    GpuOccupancy,
    GpuProbeError,
    GpuProcess,
    format_occupancy_report,
    parse_nvidia_smi_compute_apps,
    parse_nvidia_smi_gpu_table,
    parse_nvidia_smi_pids,
)
from junctions.workers import FakeGpuInventory, GpuStartError, WorkerManager, gb_to_bytes
from tests.fakes import FakeLauncher, FakeWorkerClient, gpu, sequential_ports


def _config(tmp_path: Path):
    return load_config(
        Path(__file__).resolve().parents[1] / "config" / "junctions.yaml",
        ssd_root=tmp_path / "ssd",
        hdd_root="",
        database=tmp_path / "junctions.sqlite",
        extra_roots=[],
    )


def _manager(
    tmp_path: Path,
    occupancy: FakeGpuOccupancy,
) -> tuple[WorkerManager, FakeLauncher]:
    launcher = FakeLauncher()
    manager = WorkerManager(
        _config(tmp_path),
        inventory=FakeGpuInventory([gpu(0, "NVIDIA GeForce RTX 5090", 32)]),
        launcher=launcher,
        client=FakeWorkerClient(),
        port_allocator=sequential_ports,
        occupancy=occupancy,
    )
    return manager, launcher


def _gpu(
    *,
    processes: tuple[GpuProcess, ...] = (),
    index: int = 0,
) -> GpuOccupancy:
    return GpuOccupancy(
        index=index,
        name="NVIDIA GeForce RTX 5090",
        uuid="GPU-test-5090",
        processes=processes,
    )


def test_start_allowed_when_gpu_has_only_display_processes(tmp_path: Path) -> None:
    occupancy = FakeGpuOccupancy(
        [
            _gpu(
                processes=(
                    GpuProcess(
                        pid=7149,
                        process_name="/usr/bin/gnome-shell",
                        gpu_index=0,
                        gpu_uuid="GPU-test-5090",
                        used_bytes=6 * 1024 * 1024,
                        kind=KIND_GRAPHICS,
                    ),
                )
            )
        ]
    )
    manager, launcher = _manager(tmp_path, occupancy)
    worker = manager.start(
        model_name="Phi-2",
        model_path=tmp_path / "Phi-2",
        weight_bytes=gb_to_bytes(4),
    )
    assert worker.model_name == "Phi-2"
    assert len(launcher.started) == 1


def test_start_refused_when_foreign_compute_holds_gpu(tmp_path: Path) -> None:
    occupancy = FakeGpuOccupancy(
        [
            _gpu(
                processes=(
                    GpuProcess(
                        pid=4242,
                        process_name="comfyui",
                        gpu_index=0,
                        gpu_uuid="GPU-test-5090",
                        used_bytes=12 * 1024 * 1024 * 1024,
                        kind=KIND_COMPUTE,
                    ),
                    GpuProcess(
                        pid=7149,
                        process_name="/usr/bin/gnome-shell",
                        gpu_index=0,
                        gpu_uuid="GPU-test-5090",
                        used_bytes=6 * 1024 * 1024,
                        kind=KIND_GRAPHICS,
                    ),
                )
            )
        ]
    )
    manager, launcher = _manager(tmp_path, occupancy)
    with pytest.raises(GpuStartError) as caught:
        manager.start(
            model_name="Phi-2",
            model_path=tmp_path / "Phi-2",
            weight_bytes=gb_to_bytes(4),
        )
    report = str(caught.value)
    assert "already in use" in report
    assert "4242" in report
    assert "comfyui" in report
    assert "gnome-shell" in report
    assert "GPU-test-5090" in report
    assert launcher.started == []
    assert manager.get("Phi-2") is None


def test_start_allowed_when_only_junction_worker_holds_gpu(tmp_path: Path) -> None:
    occupancy = FakeGpuOccupancy([_gpu()])
    manager, launcher = _manager(tmp_path, occupancy)
    first = manager.start(
        model_name="a",
        model_path=tmp_path / "a",
        weight_bytes=gb_to_bytes(4),
    )
    occupancy.gpus = [
        _gpu(
            processes=(
                GpuProcess(
                    pid=first.process.pid,
                    process_name="vllm",
                    gpu_index=0,
                    gpu_uuid="GPU-test-5090",
                    used_bytes=4 * 1024 * 1024 * 1024,
                    kind=KIND_COMPUTE,
                ),
            )
        )
    ]
    second = manager.start(
        model_name="b",
        model_path=tmp_path / "b",
        weight_bytes=gb_to_bytes(4),
    )
    assert second.gpu_index == 0
    assert len(launcher.started) == 2


def test_start_fails_when_gpu_occupancy_cannot_be_read(tmp_path: Path) -> None:
    occupancy = FakeGpuOccupancy(
        [],
        error=GpuProbeError(
            "NVIDIA GPU occupancy cannot be checked: NVML is unavailable; nvidia-smi is not available"
        ),
    )
    manager, launcher = _manager(tmp_path, occupancy)
    with pytest.raises(GpuStartError) as caught:
        manager.start(
            model_name="Phi-2",
            model_path=tmp_path / "Phi-2",
            weight_bytes=gb_to_bytes(4),
        )
    assert "cannot be checked" in str(caught.value)
    assert launcher.started == []


def test_wake_refused_when_foreign_compute_holds_gpu(tmp_path: Path) -> None:
    occupancy = FakeGpuOccupancy([_gpu()])
    manager, launcher = _manager(tmp_path, occupancy)
    worker = manager.start(
        model_name="Phi-2",
        model_path=tmp_path / "Phi-2",
        weight_bytes=gb_to_bytes(4),
    )
    manager.sleep("Phi-2", level=1)
    occupancy.gpus = [
        _gpu(
            processes=(
                GpuProcess(
                    pid=worker.process.pid,
                    process_name="vllm",
                    gpu_index=0,
                    gpu_uuid="GPU-test-5090",
                    used_bytes=512 * 1024 * 1024,
                    kind=KIND_COMPUTE,
                ),
                GpuProcess(
                    pid=9001,
                    process_name="python",
                    gpu_index=0,
                    gpu_uuid="GPU-test-5090",
                    used_bytes=8 * 1024 * 1024 * 1024,
                    kind=KIND_COMPUTE,
                ),
            )
        )
    ]
    with pytest.raises(GpuStartError) as caught:
        manager.wake("Phi-2", weight_bytes=gb_to_bytes(4))
    report = str(caught.value)
    assert "already in use" in report
    assert "9001" in report
    assert "python" in report
    assert manager.get("Phi-2") is not None
    assert manager.get("Phi-2").sleeping is True
    assert len(launcher.started) == 1


def test_occupancy_report_lists_pid_name_gpu_and_memory() -> None:
    report = format_occupancy_report(
        gpu_index=0,
        occupancy=[
            _gpu(
                processes=(
                    GpuProcess(
                        pid=4242,
                        process_name="comfyui",
                        gpu_index=0,
                        gpu_uuid="GPU-test-5090",
                        used_bytes=2048 * 1024 * 1024,
                        kind=KIND_COMPUTE,
                    ),
                )
            )
        ],
        reason="Foreign compute process holding the GPU: comfyui (pid 4242).",
    )
    assert "GPU 0" in report
    assert "already in use" in report
    assert "pid=4242" in report
    assert "name=comfyui" in report
    assert "GPU-test-5090" in report
    assert "2048 MiB" in report


def test_parse_nvidia_smi_listings() -> None:
    gpus = parse_nvidia_smi_gpu_table(
        "0, GPU-aaa, NVIDIA GeForce RTX 2070\n1, GPU-bbb, NVIDIA GeForce RTX 5090\n"
    )
    assert [gpu.index for gpu in gpus] == [0, 1]
    assert gpus[1].uuid == "GPU-bbb"
    compute = parse_nvidia_smi_compute_apps(
        "GPU-bbb, 4242, comfyui, 12000\n",
        {"GPU-aaa": 0, "GPU-bbb": 1},
    )
    assert compute[0].pid == 4242
    assert compute[0].process_name == "comfyui"
    assert compute[0].gpu_index == 1
    pids = parse_nvidia_smi_pids(
        """
GPU 00000000:8D:00.0
    Processes
        Process ID                        : 7149
            Type                          : G
            Name                          : /usr/bin/gnome-shell
            Used GPU Memory               : 6 MiB
        Process ID                        : 4242
            Type                          : C
            Name                          : comfyui
            Used GPU Memory               : 12000 MiB
""",
        {"00000000:8D:00.0": 1, "8D:00.0": 1},
        {1: "GPU-bbb"},
    )
    kinds = {process.pid: process.kind for process in pids}
    assert kinds[7149] == KIND_GRAPHICS
    assert kinds[4242] == KIND_COMPUTE
    assert pids[1].process_name == "comfyui"
    assert pids[1].gpu_uuid == "GPU-bbb"
