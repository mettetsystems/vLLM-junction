from __future__ import annotations

from pathlib import Path

from junctions.config import load_config
from junctions.workers import (
    FakeGpuInventory,
    NvmlGpuInventory,
    WorkerManager,
    build_serve_command,
    default_gpu_inventory,
    gb_to_bytes,
    plan_gpu_assignment,
    PackingState,
)
from tests.fakes import FakeLauncher, FakeWorkerClient, gpu, sequential_ports


def _config(tmp_path: Path):
    return load_config(
        Path(__file__).resolve().parents[1] / "config" / "junctions.yaml",
        ssd_root=tmp_path / "ssd",
        hdd_root="",
        database=tmp_path / "junctions.sqlite",
        extra_roots=[],
    )


def _manager(tmp_path: Path, inventory: FakeGpuInventory) -> tuple[WorkerManager, FakeLauncher, FakeWorkerClient]:
    launcher = FakeLauncher()
    client = FakeWorkerClient()
    manager = WorkerManager(
        _config(tmp_path),
        inventory=inventory,
        launcher=launcher,
        client=client,
        port_allocator=sequential_ports,
    )
    return manager, launcher, client


def test_serve_command_enables_sleep_and_memory_split() -> None:
    command = build_serve_command(
        model_path="/models/Phi-2",
        host="127.0.0.1",
        port=8100,
        gpu_memory_utilization=0.25,
        served_model_name="Phi-2",
        cpu_offload_gb=0.0,
    )
    assert command[:3] == ["vllm", "serve", "/models/Phi-2"]
    assert "--enable-sleep-mode" in command
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.2500"
    assert "--cpu-offload-gb" not in command


def test_qwen_serve_command_enables_tool_calling() -> None:
    command = build_serve_command(
        model_path="/models/Qwen3-32B-AWQ",
        host="127.0.0.1",
        port=8102,
        gpu_memory_utilization=0.9,
        served_model_name="Qwen3-32B-AWQ",
        model_type="qwen3",
        architecture="Qwen3ForCausalLM",
    )
    assert "--enable-auto-tool-choice" in command
    assert command[command.index("--tool-call-parser") + 1] == "hermes"
    assert command[command.index("--reasoning-parser") + 1] == "qwen3"


def test_gguf_serve_command_uses_gguf_file_and_tokenizer(tmp_path: Path) -> None:
    model_dir = tmp_path / "Qwen3-32B-GGUF"
    model_dir.mkdir()
    gguf = model_dir / "Qwen3-32B-Q4_K_M.gguf"
    gguf.write_bytes(b"gguf")
    command = build_serve_command(
        model_path=model_dir,
        host="127.0.0.1",
        port=8103,
        gpu_memory_utilization=0.8,
        served_model_name="Qwen/Qwen3-32B-GGUF",
        weight_format="gguf",
        gguf_tokenizer="/tokenizers/Qwen3-32B",
    )
    assert command[2] == str(gguf)
    assert command[command.index("--tokenizer") + 1] == "/tokenizers/Qwen3-32B"
    assert "--enable-auto-tool-choice" in command


def test_flux_serve_command_uses_image_worker() -> None:
    command = build_serve_command(
        model_path="/models/FLUX.1-schnell",
        host="127.0.0.1",
        port=8104,
        gpu_memory_utilization=0.9,
        served_model_name="FLUX.1-schnell",
        weight_format="diffusers",
        model_type="flux",
        image_python="/opt/text/bin/python",
    )
    assert command[:3] == ["/opt/text/bin/python", "-m", "junctions.image_worker"]
    assert command[command.index("--model") + 1] == "/models/FLUX.1-schnell"


def test_serve_command_adds_cpu_offload_when_requested() -> None:
    command = build_serve_command(
        model_path="/models/Qwen3-32B",
        host="127.0.0.1",
        port=8101,
        gpu_memory_utilization=0.9,
        served_model_name="Qwen3-32B",
        cpu_offload_gb=12.5,
    )
    assert command[command.index("--cpu-offload-gb") + 1] == "12.5"


def test_nvml_inventory_is_empty_without_gpus() -> None:
    inventory = NvmlGpuInventory()
    assert inventory.devices() == []
    assert default_gpu_inventory().devices() == []


def test_start_one_process_per_model_with_sleep_mode(tmp_path: Path) -> None:
    inventory = FakeGpuInventory([gpu(0, "NVIDIA GeForce RTX 5090", 32)])
    manager, launcher, _client = _manager(tmp_path, inventory)
    model = tmp_path / "Phi-2"
    model.mkdir()

    first = manager.start(model_name="Phi-2", model_path=model, weight_bytes=gb_to_bytes(4))
    second = manager.start(model_name="Phi-2", model_path=model, weight_bytes=gb_to_bytes(4))

    assert first.port == second.port
    assert len(launcher.started) == 1
    argv = launcher.started[0].argv
    assert "--enable-sleep-mode" in argv
    assert "--gpu-memory-utilization" in argv
    assert launcher.started[0].env["CUDA_VISIBLE_DEVICES"] == "0"


def test_pack_two_models_on_primary_gpu(tmp_path: Path) -> None:
    inventory = FakeGpuInventory(
        [
            gpu(0, "NVIDIA GeForce RTX 5090", 32),
            gpu(1, "NVIDIA GeForce RTX 2070", 8),
        ]
    )
    manager, launcher, _client = _manager(tmp_path, inventory)
    manager.start(model_name="a", model_path=tmp_path / "a", weight_bytes=gb_to_bytes(6))
    manager.start(model_name="b", model_path=tmp_path / "b", weight_bytes=gb_to_bytes(6))

    workers = {worker.model_name: worker for worker in manager.list_workers()}
    assert workers["a"].gpu_index == 0
    assert workers["b"].gpu_index == 0
    assert workers["a"].gpu_memory_utilization < 0.9
    assert workers["b"].gpu_memory_utilization < 0.9
    assert len(launcher.started) == 2


def test_overflow_small_model_to_2070(tmp_path: Path) -> None:
    inventory = FakeGpuInventory(
        [
            gpu(0, "NVIDIA GeForce RTX 5090", 32, free_gb=8),
            gpu(1, "NVIDIA GeForce RTX 2070", 8),
        ]
    )
    manager, _launcher, _client = _manager(tmp_path, inventory)
    manager.packing.add(0, gb_to_bytes(28))
    worker = manager.start(
        model_name="Phi-2",
        model_path=tmp_path / "Phi-2",
        weight_bytes=gb_to_bytes(4),
    )
    assert worker.gpu_index == 1
    assert "2070" in worker.gpu_name


def test_cpu_offload_when_weights_exceed_free_vram(tmp_path: Path) -> None:
    inventory = FakeGpuInventory([gpu(0, "NVIDIA GeForce RTX 5090", 32, free_gb=20)])
    manager, launcher, _client = _manager(tmp_path, inventory)
    worker = manager.start(
        model_name="Qwen3-32B",
        model_path=tmp_path / "Qwen3-32B",
        weight_bytes=gb_to_bytes(40),
    )
    assert worker.cpu_offload_gb > 0
    assert "--cpu-offload-gb" in launcher.started[0].argv


def test_sleep_and_wake_release_and_restore_vram(tmp_path: Path) -> None:
    inventory = FakeGpuInventory([gpu(0, "NVIDIA GeForce RTX 5090", 32)])
    manager, _launcher, client = _manager(tmp_path, inventory)
    worker = manager.start(
        model_name="Phi-2",
        model_path=tmp_path / "Phi-2",
        weight_bytes=gb_to_bytes(4),
    )
    free_after_start = inventory.devices()[0].free_bytes
    manager.sleep("Phi-2", level=1)
    assert client.sleep_calls[-1][2] == 1
    assert manager.get("Phi-2").sleeping is True
    assert inventory.devices()[0].free_bytes > free_after_start

    manager.wake("Phi-2", weight_bytes=gb_to_bytes(4))
    assert client.wake_calls
    assert manager.get("Phi-2").sleeping is False
    assert inventory.devices()[0].free_bytes == free_after_start
    manager.stop("Phi-2")
    assert manager.get("Phi-2") is None


def test_plan_reports_insufficient_vram_without_offload_room() -> None:
    devices = [gpu(0, "NVIDIA GeForce RTX 5090", 32, free_gb=1.2)]
    packing = PackingState()
    plan = plan_gpu_assignment(
        weight_bytes=gb_to_bytes(8),
        devices=devices,
        preferences=(),
        packing=packing,
        cuda_reserve_bytes=gb_to_bytes(1),
        kv_overhead_bytes=gb_to_bytes(1),
        allow_offload=False,
    )
    assert plan is not None
    assert plan.fits is False
    assert plan.reason == "insufficient-vram"
