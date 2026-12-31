"""Idle residency ladder, pins, and on-demand promotion onto GPU workers."""

from __future__ import annotations

import shutil
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from junctions.catalog import Catalog, CatalogEntry, utc_now
from junctions.config import IdleWindows, JunctionsConfig
from junctions.workers import (
    GpuAssignment,
    PlacementCapacityError,
    WorkerManager,
    WorkerRecord,
    gb_to_bytes,
)

TIER_IN_USE = "in_use"
TIER_HIGH_TRAFFIC = "high_traffic"
TIER_LOW_TRAFFIC = "low_traffic"
TIER_COLD = "cold"

RESIDENCY_DISK = "disk"
RESIDENCY_SLEEPING = "sleeping"
RESIDENCY_AWAKE = "awake"
RESIDENCY_PROMOTING = "promoting"

PIN_SSD = "ssd"
PIN_HDD = "hdd"


class PlacementError(RuntimeError):
    """Raised when a model cannot be placed, promoted, or migrated."""


class Clock(Protocol):
    def now(self) -> datetime:
        ...


class RamProbe(Protocol):
    def available_bytes(self) -> int:
        ...


class ModelMover(Protocol):
    def copy_tree(self, source: Path, destination: Path) -> None:
        ...

    def remove_tree(self, path: Path) -> None:
        ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class ProcRamProbe:
    def available_bytes(self) -> int:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            values: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    try:
                        values[parts[0][:-1]] = int(parts[1]) * 1024
                    except ValueError:
                        continue
            if "MemAvailable" in values:
                return values["MemAvailable"]
            if "MemFree" in values:
                return values["MemFree"]
        return 0


class FilesystemMover:
    def copy_tree(self, source: Path, destination: Path) -> None:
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
class FakeClock:
    current: datetime

    def now(self) -> datetime:
        return self.current

    def advance(self, **delta: float) -> None:
        self.current = self.current + timedelta(**delta)


@dataclass
class FakeRamProbe:
    available: int

    def available_bytes(self) -> int:
        return self.available


@dataclass(frozen=True)
class PlacementState:
    model_name: str
    last_used_at: str | None
    pin: str | None
    residency: str
    gpu_index: int | None
    port: int | None
    path: str | None
    storage: str | None
    active_requests: int
    updated_at: str


@dataclass(frozen=True)
class ModelView:
    entry: CatalogEntry
    state: PlacementState
    tier: str
    worker: WorkerRecord | None


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def classify_tier(
    *,
    last_used_at: str | None,
    first_seen_at: str,
    now: datetime,
    windows: IdleWindows,
    serving: bool,
) -> str:
    if serving:
        return TIER_IN_USE
    last_used = parse_time(last_used_at)
    if last_used is not None:
        idle = now - last_used
        if idle <= timedelta(minutes=windows.in_use_minutes):
            return TIER_IN_USE
        high_traffic = timedelta(days=windows.high_traffic_days)
        hour_window = timedelta(hours=windows.high_traffic_hours)
        if idle <= max(high_traffic, hour_window):
            return TIER_HIGH_TRAFFIC
        if idle < timedelta(days=windows.cold_days):
            return TIER_LOW_TRAFFIC
        return TIER_COLD

    first_seen = parse_time(first_seen_at) or now
    idle = now - first_seen
    if idle >= timedelta(days=windows.cold_days):
        return TIER_COLD
    return TIER_LOW_TRAFFIC


class PlacementStore:
    def __init__(self, database: Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.database, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self.initialize()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def initialize(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS placement_state (
                    model_name TEXT PRIMARY KEY,
                    last_used_at TEXT,
                    pin TEXT CHECK (pin IN ('ssd', 'hdd') OR pin IS NULL),
                    residency TEXT NOT NULL DEFAULT 'disk',
                    gpu_index INTEGER,
                    port INTEGER,
                    path TEXT,
                    storage TEXT,
                    active_requests INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def get(self, model_name: str) -> PlacementState | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM placement_state WHERE model_name = ?",
                (model_name,),
            ).fetchone()
        return self._row(row) if row is not None else None

    def ensure(self, model_name: str, *, path: str, storage: str) -> PlacementState:
        existing = self.get(model_name)
        if existing is not None:
            if existing.path != path or existing.storage != storage:
                return self.update(model_name, path=path, storage=storage)
            return existing
        now = utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO placement_state(
                    model_name, last_used_at, pin, residency, gpu_index, port,
                    path, storage, active_requests, updated_at
                ) VALUES (?, NULL, NULL, ?, NULL, NULL, ?, ?, 0, ?)
                """,
                (model_name, RESIDENCY_DISK, path, storage, now),
            )
            self._conn.commit()
        state = self.get(model_name)
        assert state is not None
        return state

    def update(self, model_name: str, **changes: object) -> PlacementState:
        allowed = {
            "last_used_at",
            "pin",
            "residency",
            "gpu_index",
            "port",
            "path",
            "storage",
            "active_requests",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"unsupported placement fields: {sorted(unknown)}")
        current = self.get(model_name)
        if current is None:
            raise KeyError(model_name)
        assignments = ", ".join(f"{key} = ?" for key in changes)
        values = list(changes.values())
        values.extend([utc_now(), model_name])
        with self._lock:
            self._conn.execute(
                f"UPDATE placement_state SET {assignments}, updated_at = ? WHERE model_name = ?",
                values,
            )
            self._conn.commit()
        state = self.get(model_name)
        assert state is not None
        return state

    def list_states(self) -> list[PlacementState]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM placement_state ORDER BY model_name"
            ).fetchall()
        return [self._row(row) for row in rows]

    def _row(self, row: sqlite3.Row) -> PlacementState:
        return PlacementState(
            model_name=row["model_name"],
            last_used_at=row["last_used_at"],
            pin=row["pin"],
            residency=row["residency"],
            gpu_index=row["gpu_index"],
            port=row["port"],
            path=row["path"],
            storage=row["storage"],
            active_requests=int(row["active_requests"]),
            updated_at=row["updated_at"],
        )


def hdd_is_mounted(config: JunctionsConfig) -> bool:
    root = config.hdd_root
    return root is not None and root.expanduser().is_dir()


def ssd_is_mounted(config: JunctionsConfig) -> bool:
    root = config.ssd_root
    return root is not None and root.expanduser().is_dir()


def destination_path(entry_path: Path, source_root: Path | None, dest_root: Path, name: str) -> Path:
    resolved = entry_path.resolve()
    if source_root is not None:
        try:
            relative = resolved.relative_to(source_root.expanduser().resolve())
            return dest_root.expanduser().resolve() / relative
        except ValueError:
            pass
    safe_name = name.replace("/", "--")
    return dest_root.expanduser().resolve() / safe_name


class PlacementController:
    """Promote models on demand and demote idle models down the storage ladder."""

    def __init__(
        self,
        config: JunctionsConfig,
        catalog: Catalog,
        workers: WorkerManager,
        *,
        store: PlacementStore | None = None,
        clock: Clock | None = None,
        ram: RamProbe | None = None,
        mover: ModelMover | None = None,
    ) -> None:
        self.config = config
        self.catalog = catalog
        self.workers = workers
        self.store = store or PlacementStore(config.catalog.database)
        self.clock = clock or SystemClock()
        self.ram = ram or ProcRamProbe()
        self.mover = mover or FilesystemMover()
        self._catalog_lock = threading.RLock()
        self._model_locks: dict[str, threading.RLock] = {}
        self._locks_guard = threading.Lock()
        self._sleeping_ram: dict[str, int] = {}

    def close(self) -> None:
        self.store.close()

    def _lock_for(self, model_name: str) -> threading.RLock:
        with self._locks_guard:
            lock = self._model_locks.get(model_name)
            if lock is None:
                lock = threading.RLock()
                self._model_locks[model_name] = lock
            return lock

    def _entry(self, model_name: str) -> CatalogEntry:
        with self._catalog_lock:
            matches = self.catalog.find_by_name(model_name)
        if not matches:
            raise PlacementError(f"unknown model: {model_name}")
        return matches[0]

    def _state_for(self, entry: CatalogEntry) -> PlacementState:
        return self.store.ensure(entry.name, path=entry.path, storage=entry.storage)

    def view(self, model_name: str) -> ModelView:
        entry = self._entry(model_name)
        state = self._state_for(entry)
        worker = self.workers.get(model_name)
        serving = state.active_requests > 0
        tier = classify_tier(
            last_used_at=state.last_used_at,
            first_seen_at=entry.first_seen_at,
            now=self.clock.now(),
            windows=self.config.idle,
            serving=serving,
        )
        return ModelView(entry=entry, state=state, tier=tier, worker=worker)

    def list_views(self) -> list[ModelView]:
        with self._catalog_lock:
            entries = self.catalog.list_models()
        views: list[ModelView] = []
        seen: set[str] = set()
        for entry in entries:
            if entry.name in seen:
                continue
            seen.add(entry.name)
            views.append(self.view(entry.name))
        return views

    def set_pin(self, model_name: str, pin: str | None) -> PlacementState:
        if pin not in {None, PIN_SSD, PIN_HDD}:
            raise PlacementError(f"unsupported pin: {pin}")
        entry = self._entry(model_name)
        self._state_for(entry)
        state = self.store.update(model_name, pin=pin)
        if pin == PIN_HDD:
            self._maybe_move_to_hdd(model_name, force=True)
            state = self.store.get(model_name) or state
        return state

    def unload(self, model_name: str) -> PlacementState:
        """Stop a resident worker and leave checkpoint files on disk."""

        lock = self._lock_for(model_name)
        with lock:
            view = self.view(model_name)
            if view.state.active_requests > 0:
                raise PlacementError(f"cannot unload in-use model: {model_name}")
            self._demote_to_disk(model_name)
            return self._state_for(self._entry(model_name))

    def begin_request(self, model_name: str) -> WorkerRecord:
        worker = self.promote(model_name)
        with self._lock_for(model_name):
            state = self.store.get(model_name)
            active = (state.active_requests if state else 0) + 1
            self.store.update(
                model_name,
                active_requests=active,
                last_used_at=self._now_iso(),
                residency=RESIDENCY_AWAKE,
            )
        return worker

    def end_request(self, model_name: str) -> None:
        with self._lock_for(model_name):
            state = self.store.get(model_name)
            if state is None:
                return
            active = max(0, state.active_requests - 1)
            self.store.update(
                model_name,
                active_requests=active,
                last_used_at=self._now_iso(),
            )

    def promote(self, model_name: str) -> WorkerRecord:
        lock = self._lock_for(model_name)
        with lock:
            return self._promote_locked(model_name)

    def _promote_locked(self, model_name: str) -> WorkerRecord:
        entry = self._entry(model_name)
        self._state_for(entry)
        self.store.update(model_name, residency=RESIDENCY_PROMOTING)
        try:
            entry = self._ensure_on_ssd(entry)
            worker = self.workers.get(model_name)
            if worker is not None and worker.process.poll() is None:
                if worker.sleeping:
                    self._ensure_capacity(entry, waking=worker)
                    try:
                        worker = self.workers.wake(model_name, weight_bytes=entry.size_bytes)
                    except PlacementCapacityError:
                        self.workers.stop(model_name)
                        worker = None
                    else:
                        self._sleeping_ram.pop(model_name, None)
                if worker is not None:
                    self.store.update(
                        model_name,
                        last_used_at=self._now_iso(),
                        residency=RESIDENCY_AWAKE,
                        gpu_index=worker.gpu_index,
                        port=worker.port,
                        path=entry.path,
                        storage=entry.storage,
                    )
                    return worker

            assignment = self._ensure_capacity(entry, waking=None)
            worker = self.workers.start(
                model_name=model_name,
                model_path=entry.path,
                weight_bytes=entry.size_bytes,
                assignment=assignment,
                weight_format=entry.weight_format,
                model_type=entry.model_type,
                architecture=entry.architecture,
            )
            self.store.update(
                model_name,
                last_used_at=self._now_iso(),
                residency=RESIDENCY_AWAKE,
                gpu_index=worker.gpu_index,
                port=worker.port,
                path=entry.path,
                storage=entry.storage,
            )
            return worker
        except Exception:
            current = self.workers.get(model_name)
            residency = RESIDENCY_DISK
            if current is not None and current.process.poll() is None:
                residency = RESIDENCY_SLEEPING if current.sleeping else RESIDENCY_AWAKE
            self.store.update(model_name, residency=residency)
            raise

    def _ensure_on_ssd(self, entry: CatalogEntry) -> CatalogEntry:
        if entry.storage == "ssd":
            source = Path(entry.path)
            if not source.exists():
                raise PlacementError(f"SSD checkpoint missing: {source}")
            return entry
        if not ssd_is_mounted(self.config):
            raise PlacementError("SSD root is not mounted; cannot promote HDD model")
        assert self.config.ssd_root is not None
        source = Path(entry.path)
        if not source.exists():
            raise PlacementError(f"HDD checkpoint missing: {source}")
        destination = destination_path(
            source, self.config.hdd_root, self.config.ssd_root, entry.name
        )
        if not destination.exists():
            self.mover.copy_tree(source, destination)
        with self._catalog_lock:
            relocated = self.catalog.relocate(entry.id, str(destination), "ssd")
        if source.exists() and source.resolve() != destination.resolve():
            self.mover.remove_tree(source)
        self.store.update(entry.name, path=relocated.path, storage="ssd")
        return relocated

    def _ensure_capacity(
        self,
        entry: CatalogEntry,
        *,
        waking: WorkerRecord | None,
    ) -> GpuAssignment:
        while True:
            plan = self.workers.plan(entry.size_bytes)
            if plan is not None and plan.fits:
                if waking is None or plan.gpu_index == waking.gpu_index:
                    return plan
                # Waking is bound to the original GPU; treat a different GPU fit as insufficient
                # until the original GPU has room.
            victim = self._eviction_candidate(exclude=entry.name)
            if victim is None:
                if plan is None:
                    raise PlacementCapacityError("no GPUs available")
                raise PlacementCapacityError(
                    f"model {entry.name} does not fit and no idle awake model can be evicted"
                )
            self._evict(victim)

    def _eviction_candidate(self, *, exclude: str) -> str | None:
        idle: list[tuple[datetime, str]] = []
        fallback: list[tuple[datetime, str]] = []
        for worker in self.workers.list_workers():
            if worker.model_name == exclude or worker.sleeping:
                continue
            if worker.process.poll() is not None:
                continue
            try:
                view = self.view(worker.model_name)
            except PlacementError:
                view = None
            if view is not None and view.state.active_requests > 0:
                continue
            last_used = parse_time(view.state.last_used_at) if view is not None else None
            stamp = last_used or datetime.fromtimestamp(0, tz=timezone.utc)
            if view is not None and view.tier == TIER_IN_USE:
                fallback.append((stamp, worker.model_name))
            else:
                idle.append((stamp, worker.model_name))
        pool = idle or fallback
        if not pool:
            return None
        pool.sort(key=lambda item: item[0])
        return pool[0][1]

    def _evict(self, model_name: str) -> None:
        view = self.view(model_name)
        if view.state.active_requests > 0:
            raise PlacementCapacityError(f"refusing to evict in-use model {model_name}")
        if self._ram_allows_sleep(view.entry.size_bytes):
            self.workers.sleep(model_name, level=self.config.runtime.sleep_level)
            self._sleeping_ram[model_name] = view.entry.size_bytes
            self.store.update(model_name, residency=RESIDENCY_SLEEPING)
            return
        self.workers.stop(model_name)
        self._sleeping_ram.pop(model_name, None)
        self.store.update(
            model_name,
            residency=RESIDENCY_DISK,
            gpu_index=None,
            port=None,
        )

    def _ram_allows_sleep(self, weight_bytes: int) -> bool:
        reserved = gb_to_bytes(self.config.runtime.ram_reserve_gb)
        held = sum(self._sleeping_ram.values())
        available = self.ram.available_bytes()
        return available - reserved - held >= weight_bytes

    def apply_idle_policy(self) -> list[ModelView]:
        results: list[ModelView] = []
        for view in self.list_views():
            lock = self._lock_for(view.entry.name)
            with lock:
                self._apply_one(view.entry.name)
                results.append(self.view(view.entry.name))
        return results

    def _apply_one(self, model_name: str) -> None:
        view = self.view(model_name)
        if view.state.active_requests > 0 or view.tier == TIER_IN_USE:
            return
        if view.state.pin == PIN_HDD:
            self._demote_to_disk(model_name)
            self._maybe_move_to_hdd(model_name, force=True)
            return
        if view.tier == TIER_HIGH_TRAFFIC:
            self._demote_high_traffic(model_name)
            return
        if view.tier == TIER_LOW_TRAFFIC:
            self._demote_to_disk(model_name)
            return
        if view.tier == TIER_COLD:
            self._demote_to_disk(model_name)
            self._maybe_move_to_hdd(model_name, force=False)

    def _demote_high_traffic(self, model_name: str) -> None:
        worker = self.workers.get(model_name)
        entry = self._entry(model_name)
        if worker is None or worker.process.poll() is not None:
            self.store.update(model_name, residency=RESIDENCY_DISK, gpu_index=None, port=None)
            return
        if worker.sleeping:
            self.store.update(model_name, residency=RESIDENCY_SLEEPING)
            return
        if self._ram_allows_sleep(entry.size_bytes):
            self.workers.sleep(model_name, level=1)
            self._sleeping_ram[model_name] = entry.size_bytes
            self.store.update(model_name, residency=RESIDENCY_SLEEPING)
            return
        self.workers.stop(model_name)
        self._sleeping_ram.pop(model_name, None)
        self.store.update(model_name, residency=RESIDENCY_DISK, gpu_index=None, port=None)

    def _demote_to_disk(self, model_name: str) -> None:
        worker = self.workers.get(model_name)
        if worker is not None:
            self.workers.stop(model_name)
        self._sleeping_ram.pop(model_name, None)
        self.store.update(model_name, residency=RESIDENCY_DISK, gpu_index=None, port=None)

    def _maybe_move_to_hdd(self, model_name: str, *, force: bool) -> None:
        view = self.view(model_name)
        if view.state.pin == PIN_SSD:
            return
        if view.state.active_requests > 0:
            return
        if not force and view.tier != TIER_COLD and view.state.pin != PIN_HDD:
            return
        if view.state.pin != PIN_HDD and view.tier != TIER_COLD:
            return
        if not hdd_is_mounted(self.config):
            return
        if not ssd_is_mounted(self.config):
            return
        entry = view.entry
        if entry.storage == "hdd":
            return
        worker = self.workers.get(model_name)
        if worker is not None:
            self._demote_to_disk(model_name)
            entry = self._entry(model_name)
        assert self.config.hdd_root is not None
        source = Path(entry.path)
        if not source.exists():
            return
        destination = destination_path(
            source, self.config.ssd_root, self.config.hdd_root, entry.name
        )
        if destination.resolve() == source.resolve():
            return
        if not destination.exists():
            self.mover.copy_tree(source, destination)
        with self._catalog_lock:
            relocated = self.catalog.relocate(entry.id, str(destination), "hdd")
        if source.exists():
            self.mover.remove_tree(source)
        self.store.update(
            model_name,
            path=relocated.path,
            storage="hdd",
            residency=RESIDENCY_DISK,
            gpu_index=None,
            port=None,
        )

    def _now_iso(self) -> str:
        return self.clock.now().replace(microsecond=0).isoformat()
