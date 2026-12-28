"""Scan SSD/HDD model roots, register vLLM-loadable checkpoints, persist SQLite state."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from junctions.config import JunctionsConfig

SCHEMA_VERSION = 1

WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}
GGUF_SUFFIX = ".gguf"

# Transformers-style configs that vLLM is not asked to serve in this phase.
ASR_MODEL_TYPES = {
    "whisper",
    "wav2vec2",
    "wav2vec2-conformer",
    "hubert",
    "wavlm",
    "unispeech",
    "unispeech-sat",
    "sew",
    "sew-d",
    "speech_to_text",
    "speech-encoder-decoder",
    "data2vec-audio",
    "mms",
    "wav2vec2-bert",
}
ASR_ARCHITECTURE_MARKERS = (
    "Whisper",
    "Wav2Vec2",
    "Hubert",
    "WavLM",
    "UniSpeech",
    "SEW",
    "SpeechEncoderDecoder",
    "Speech2Text",
)

DIFFUSION_MODEL_TYPES = {
    "stable-diffusion",
    "stable_diffusion",
    "sdxl",
    "flux",
    "latent-diffusion",
    "diffusers",
}
DIFFUSION_CLASS_MARKERS = (
    "Pipeline",
    "Diffusion",
    "UNet2D",
    "UNet3D",
    "AutoencoderKL",
    "VQModel",
)
DIFFUSION_COMPONENT_DIRS = {"unet", "vae", "text_encoder", "text_encoder_2", "scheduler"}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class DiscoveredModel:
    name: str
    path: Path
    storage: str
    architecture: str | None
    model_type: str | None
    weight_format: str
    size_bytes: int


@dataclass(frozen=True)
class SkippedArtifact:
    path: Path
    storage: str
    reason: str


@dataclass
class RootScan:
    storage: str
    root: Path | None
    status: str
    models: list[DiscoveredModel] = field(default_factory=list)
    skipped: list[SkippedArtifact] = field(default_factory=list)


@dataclass
class ScanResult:
    roots: list[RootScan]
    scanned_at: str

    @property
    def models(self) -> list[DiscoveredModel]:
        found: list[DiscoveredModel] = []
        for root in self.roots:
            found.extend(root.models)
        return found

    @property
    def skipped(self) -> list[SkippedArtifact]:
        items: list[SkippedArtifact] = []
        for root in self.roots:
            items.extend(root.skipped)
        return items

    @property
    def scanned_storages(self) -> set[str]:
        return {root.storage for root in self.roots if root.status == "scanned"}


@dataclass(frozen=True)
class CatalogEntry:
    id: int
    name: str
    path: str
    storage: str
    architecture: str | None
    model_type: str | None
    weight_format: str
    size_bytes: int
    present: bool
    first_seen_at: str
    last_seen_at: str


# Filesystem metadata dirs that are never model checkpoints. lost+found is
# root-owned on the workstation SSD and raises PermissionError if scanned.
SKIP_DIR_NAMES = {"lost+found"}


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _iter_files(directory: Path) -> Iterator[Path]:
    try:
        children = list(directory.iterdir())
    except OSError:
        return
    for child in children:
        if _safe_is_file(child):
            yield child


def _weight_files(directory: Path, *, recursive: bool = False) -> list[Path]:
    weights: list[Path] = []
    if recursive:
        try:
            candidates = directory.rglob("*")
        except OSError:
            return weights
        for path in candidates:
            if path.suffix.lower() in WEIGHT_SUFFIXES and _safe_is_file(path):
                weights.append(path)
        return weights
    for path in _iter_files(directory):
        suffix = path.suffix.lower()
        if suffix in WEIGHT_SUFFIXES:
            weights.append(path)
    return weights


def _gguf_files(directory: Path) -> list[Path]:
    files = [
        path
        for path in _iter_files(directory)
        if path.suffix.lower() == GGUF_SUFFIX and "mmproj" not in path.name.lower()
    ]
    preferred = [path for path in files if "q4_k_m" in path.name.lower()]
    return preferred or files


def _size_bytes(paths: Iterable[Path]) -> int:
    total = 0
    for path in paths:
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def _architectures(config: dict) -> list[str]:
    raw = config.get("architectures") or []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return [str(item) for item in raw]
    return []


def _is_diffusion(directory: Path, config: dict | None) -> bool:
    if (directory / "model_index.json").is_file():
        return True
    child_names = set()
    try:
        child_names = {child.name for child in directory.iterdir() if child.is_dir()}
    except OSError:
        child_names = set()
    if {"unet", "vae"}.issubset(child_names) or DIFFUSION_COMPONENT_DIRS.issubset(child_names):
        return True
    if config is None:
        return False
    model_type = str(config.get("model_type") or "").lower()
    if model_type in DIFFUSION_MODEL_TYPES:
        return True
    class_name = str(config.get("_class_name") or "")
    if any(marker in class_name for marker in DIFFUSION_CLASS_MARKERS):
        return True
    architectures = _architectures(config)
    if any(any(marker in arch for marker in DIFFUSION_CLASS_MARKERS) for arch in architectures):
        return True
    return False


def _is_asr(config: dict | None) -> bool:
    if config is None:
        return False
    model_type = str(config.get("model_type") or "").lower()
    if model_type in ASR_MODEL_TYPES:
        return True
    architectures = _architectures(config)
    return any(
        any(marker in arch for marker in ASR_ARCHITECTURE_MARKERS) for arch in architectures
    )


def _is_transformers_config(config: dict | None) -> bool:
    if config is None:
        return False
    return bool(config.get("model_type") or config.get("architectures"))


def _weight_format(weights: list[Path]) -> str:
    suffixes = {path.suffix.lower() for path in weights}
    if ".gguf" in suffixes:
        return "gguf"
    if ".safetensors" in suffixes:
        return "safetensors"
    if suffixes & {".bin", ".pt", ".pth"}:
        return "pytorch"
    return "unknown"


def is_image_model(*, weight_format: str | None = None, model_type: str | None = None) -> bool:
    if (weight_format or "").lower() == "diffusers":
        return True
    return str(model_type or "").lower() in DIFFUSION_MODEL_TYPES


def is_gguf_model(*, weight_format: str | None = None) -> bool:
    return (weight_format or "").lower() == "gguf"


def resolve_gguf_file(path: Path) -> Path:
    if path.is_file() and path.suffix.lower() == GGUF_SUFFIX:
        return path
    files = _gguf_files(path)
    if not files:
        raise FileNotFoundError(f"no GGUF weights in {path}")
    return files[0]


def classify_directory(directory: Path) -> tuple[str, dict | None, list[Path]]:
    """Return (verdict, config, weights).

    Verdict is one of: checkpoint, skip:<reason>, ignore.
    """

    config_path = directory / "config.json"
    config = _read_json(config_path) if _safe_is_file(config_path) else None
    weights = _weight_files(directory)
    gguf = _gguf_files(directory)
    has_index = _safe_is_file(directory / "model_index.json")

    if _is_asr(config):
        return "skip:asr", config, weights
    if _is_diffusion(directory, config) or has_index:
        image_weights = _weight_files(directory, recursive=True)
        if image_weights or has_index:
            return "checkpoint", config, image_weights
        return "skip:incomplete", config, weights
    if gguf and not weights:
        return "checkpoint", config, gguf
    if config is None and not weights and not gguf and not has_index:
        return "ignore", None, weights
    if config is not None and weights and _is_transformers_config(config):
        return "checkpoint", config, weights
    if config is not None and not weights:
        if gguf:
            return "checkpoint", config, gguf
        return "skip:incomplete", config, weights
    if gguf:
        return "checkpoint", config, gguf
    if config is not None and weights:
        return "skip:non-llm", config, weights
    return "ignore", config, weights


def _hf_cache_name(directory: Path) -> str | None:
    name = directory.name
    if not name.startswith("models--"):
        return None
    remainder = name[len("models--") :]
    if "--" not in remainder:
        return remainder.replace("--", "/")
    org, model = remainder.split("--", 1)
    return f"{org}/{model.replace('--', '/')}"


def _snapshot_dirs(cache_dir: Path) -> list[Path]:
    snapshots = cache_dir / "snapshots"
    if not snapshots.is_dir():
        return []
    preferred: Path | None = None
    ref_main = cache_dir / "refs" / "main"
    if ref_main.is_file():
        try:
            commit = ref_main.read_text(encoding="utf-8").strip()
        except OSError:
            commit = ""
        if commit:
            candidate = snapshots / commit
            if candidate.is_dir():
                preferred = candidate
    found = [path for path in snapshots.iterdir() if path.is_dir()]
    found.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    if preferred is not None:
        return [preferred] + [path for path in found if path != preferred]
    return found


def _model_name(directory: Path, cache_root: Path | None) -> str:
    if cache_root is not None:
        hf_name = _hf_cache_name(cache_root)
        if hf_name:
            return hf_name
    hf_name = _hf_cache_name(directory)
    if hf_name:
        return hf_name
    return directory.name


def scan_root(root: Path | None, storage: str, scan_depth: int) -> RootScan:
    """Scan one storage root. Unset or missing roots are reported, not raised."""

    if root is None:
        return RootScan(storage=storage, root=None, status="unset")
    resolved = root.expanduser()
    if not resolved.exists():
        return RootScan(storage=storage, root=resolved, status="missing")
    if not resolved.is_dir():
        return RootScan(storage=storage, root=resolved, status="missing")

    result = RootScan(storage=storage, root=resolved, status="scanned")
    seen_real: set[Path] = set()

    def visit(directory: Path, depth: int, cache_root: Path | None) -> None:
        if directory.name in SKIP_DIR_NAMES:
            return
        try:
            real = directory.resolve()
        except OSError:
            return
        if real in seen_real:
            return
        seen_real.add(real)

        hf_name = _hf_cache_name(directory)
        if hf_name is not None:
            snapshots = _snapshot_dirs(directory)
            if snapshots:
                visit(snapshots[0], depth + 1, directory)
                return

        try:
            verdict, config, weights = classify_directory(directory)
        except OSError:
            return
        if verdict == "checkpoint":
            weight_format = _weight_format(weights)
            model_type = str(config.get("model_type")) if config and config.get("model_type") else None
            if weight_format != "gguf" and (
                _safe_is_file(directory / "model_index.json") or _is_diffusion(directory, config)
            ):
                weight_format = "diffusers"
                if model_type is None:
                    model_type = "flux" if "flux" in directory.name.lower() else "diffusers"
            result.models.append(
                DiscoveredModel(
                    name=_model_name(directory, cache_root),
                    path=directory.resolve(),
                    storage=storage,
                    architecture=(_architectures(config)[0] if config and _architectures(config) else None),
                    model_type=model_type,
                    weight_format=weight_format,
                    size_bytes=_size_bytes(weights),
                )
            )
            return
        if verdict.startswith("skip:"):
            result.skipped.append(
                SkippedArtifact(path=directory.resolve(), storage=storage, reason=verdict.split(":", 1)[1])
            )
            return

        if depth >= scan_depth:
            return
        try:
            children = sorted(directory.iterdir(), key=lambda path: path.name)
        except OSError:
            return
        for child in children:
            if child.name in SKIP_DIR_NAMES or child.name.startswith("."):
                continue
            try:
                is_dir = child.is_dir()
            except OSError:
                continue
            if is_dir:
                visit(child, depth + 1, cache_root)

    visit(resolved, 0, None)
    return result


def scan_catalog(config: JunctionsConfig) -> ScanResult:
    roots = [
        scan_root(config.ssd_root, "ssd", config.catalog.scan_depth),
        scan_root(config.hdd_root, "hdd", config.catalog.scan_depth),
    ]
    for extra in config.catalog.extra_roots:
        roots.append(scan_root(extra, "ssd", config.catalog.scan_depth))
    return ScanResult(roots=roots, scanned_at=utc_now())


class Catalog:
    """SQLite-backed catalog of discovered checkpoints."""

    def __init__(self, database: Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.database, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self.initialize()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Catalog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def initialize(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS catalog_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                path TEXT NOT NULL UNIQUE,
                storage TEXT NOT NULL CHECK (storage IN ('ssd', 'hdd')),
                architecture TEXT,
                model_type TEXT,
                weight_format TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                present INTEGER NOT NULL DEFAULT 1,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_models_name ON models(name);
            CREATE TABLE IF NOT EXISTS scan_roots (
                storage TEXT PRIMARY KEY,
                root TEXT,
                status TEXT NOT NULL,
                scanned_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS skipped_artifacts (
                path TEXT PRIMARY KEY,
                storage TEXT NOT NULL,
                reason TEXT NOT NULL,
                scanned_at TEXT NOT NULL
            );
            """
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO catalog_meta(key, value) VALUES (?, ?)",
            ("schema_version", str(SCHEMA_VERSION)),
        )
        self._conn.commit()

    def sync(self, scan: ScanResult) -> None:
        seen_paths = {str(model.path) for model in scan.models}
        now = scan.scanned_at

        for model in scan.models:
            existing = self._conn.execute(
                "SELECT id, first_seen_at FROM models WHERE path = ?",
                (str(model.path),),
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO models(
                        name, path, storage, architecture, model_type, weight_format,
                        size_bytes, present, first_seen_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        model.name,
                        str(model.path),
                        model.storage,
                        model.architecture,
                        model.model_type,
                        model.weight_format,
                        model.size_bytes,
                        now,
                        now,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE models SET
                        name = ?, storage = ?, architecture = ?, model_type = ?,
                        weight_format = ?, size_bytes = ?, present = 1, last_seen_at = ?
                    WHERE path = ?
                    """,
                    (
                        model.name,
                        model.storage,
                        model.architecture,
                        model.model_type,
                        model.weight_format,
                        model.size_bytes,
                        now,
                        str(model.path),
                    ),
                )

        for storage in scan.scanned_storages:
            rows = self._conn.execute(
                "SELECT path FROM models WHERE storage = ? AND present = 1",
                (storage,),
            ).fetchall()
            for row in rows:
                if row["path"] not in seen_paths:
                    self._conn.execute(
                        "UPDATE models SET present = 0, last_seen_at = ? WHERE path = ?",
                        (now, row["path"]),
                    )

        for root in scan.roots:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO scan_roots(storage, root, status, scanned_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    root.storage,
                    str(root.root) if root.root is not None else None,
                    root.status,
                    now,
                ),
            )

        self._conn.execute("DELETE FROM skipped_artifacts")
        for skipped in scan.skipped:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO skipped_artifacts(path, storage, reason, scanned_at)
                VALUES (?, ?, ?, ?)
                """,
                (str(skipped.path), skipped.storage, skipped.reason, now),
            )

        self._conn.execute(
            "INSERT OR REPLACE INTO catalog_meta(key, value) VALUES (?, ?)",
            ("last_scan_at", now),
        )
        self._conn.commit()

    def list_models(self, *, present_only: bool = True) -> list[CatalogEntry]:
        query = "SELECT * FROM models"
        if present_only:
            query += " WHERE present = 1"
        query += " ORDER BY storage, name, path"
        return [self._row_to_entry(row) for row in self._conn.execute(query)]

    def get_by_id(self, model_id: int) -> CatalogEntry | None:
        row = self._conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        return self._row_to_entry(row) if row is not None else None

    def find_by_name(self, name: str, *, present_only: bool = True) -> list[CatalogEntry]:
        query = "SELECT * FROM models WHERE name = ?"
        if present_only:
            query += " AND present = 1"
        query += " ORDER BY CASE storage WHEN 'ssd' THEN 0 ELSE 1 END, path"
        return [self._row_to_entry(row) for row in self._conn.execute(query, (name,))]

    def relocate(self, model_id: int, new_path: str, storage: str) -> CatalogEntry:
        if storage not in {"ssd", "hdd"}:
            raise ValueError(f"unsupported storage: {storage}")
        conflict = self._conn.execute(
            "SELECT id FROM models WHERE path = ? AND id != ?",
            (new_path, model_id),
        ).fetchone()
        if conflict is not None:
            self._conn.execute("DELETE FROM models WHERE id = ?", (int(conflict["id"]),))
        now = utc_now()
        self._conn.execute(
            """
            UPDATE models
            SET path = ?, storage = ?, present = 1, last_seen_at = ?
            WHERE id = ?
            """,
            (new_path, storage, now, model_id),
        )
        self._conn.commit()
        entry = self.get_by_id(model_id)
        if entry is None:
            raise KeyError(f"catalog model {model_id} not found after relocate")
        return entry

    def skipped(self) -> list[SkippedArtifact]:
        rows = self._conn.execute(
            "SELECT path, storage, reason FROM skipped_artifacts ORDER BY storage, path"
        )
        return [
            SkippedArtifact(path=Path(row["path"]), storage=row["storage"], reason=row["reason"])
            for row in rows
        ]

    def root_status(self) -> list[dict[str, str | None]]:
        rows = self._conn.execute(
            "SELECT storage, root, status, scanned_at FROM scan_roots ORDER BY storage"
        )
        return [dict(row) for row in rows]

    def _row_to_entry(self, row: sqlite3.Row) -> CatalogEntry:
        return CatalogEntry(
            id=int(row["id"]),
            name=row["name"],
            path=row["path"],
            storage=row["storage"],
            architecture=row["architecture"],
            model_type=row["model_type"],
            weight_format=row["weight_format"],
            size_bytes=int(row["size_bytes"]),
            present=bool(row["present"]),
            first_seen_at=row["first_seen_at"],
            last_seen_at=row["last_seen_at"],
        )


def refresh_catalog(config: JunctionsConfig) -> ScanResult:
    scan = scan_catalog(config)
    with Catalog(config.catalog.database) as catalog:
        catalog.sync(scan)
    return scan
