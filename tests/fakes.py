"""Fake GPU, process, HTTP, RAM, and copy backends for worker/placement tests."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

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
