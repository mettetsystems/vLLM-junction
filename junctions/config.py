"""Load Junctions configuration from YAML with environment overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_SSD_ROOT = "/run/media/ojoseph/model-repo"
DEFAULT_API_PORT = 8088
DEFAULT_SCAN_DEPTH = 4
DEFAULT_DATABASE = "data/junctions.sqlite"

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config" / "junctions.yaml"


@dataclass(frozen=True)
class IdleWindows:
    in_use_minutes: int = 5
    high_traffic_hours: int = 1
    high_traffic_days: int = 1
    low_traffic_days: int = 1
    cold_days: int = 3


@dataclass(frozen=True)
class GpuPreference:
    match: str
    role: str
    vram_gb: int
    max_model_fit_gb: int | None = None


@dataclass(frozen=True)
class GpuConfig:
    preference: tuple[GpuPreference, ...] = (
        GpuPreference(match="5090", role="primary", vram_gb=32),
        GpuPreference(match="2070", role="overflow", vram_gb=8, max_model_fit_gb=8),
    )


@dataclass(frozen=True)
class ApiConfig:
    host: str = "127.0.0.1"
    port: int = DEFAULT_API_PORT


@dataclass(frozen=True)
class CatalogConfig:
    database: Path
    scan_depth: int = DEFAULT_SCAN_DEPTH
    extra_roots: tuple[Path, ...] = ()


@dataclass(frozen=True)
class RuntimeConfig:
    cuda_reserve_gb: float = 1.0
    ram_reserve_gb: float = 8.0
    kv_overhead_gb: float = 1.0
    worker_host: str = "127.0.0.1"
    worker_port_start: int = 8100
    vllm_bin: str = "vllm"
    start_timeout_s: float = 120.0
    sleep_level: int = 1
    gguf_tokenizer: str | None = None
    image_python: str | None = None
    image_backend: str = "auto"
    enable_tool_calling: bool = True


@dataclass(frozen=True)
class RouterConfig:
    management_url: str = "http://127.0.0.1:8080"
    inference_url: str = "http://127.0.0.1:8899"
    entrypoint: str = "vllm-sr/auto"
    timeout_s: float = 5.0
    default_model: str = "Phi-2"


@dataclass(frozen=True)
class JunctionsConfig:
    ssd_root: Path | None
    hdd_root: Path | None
    api: ApiConfig
    idle: IdleWindows
    gpu: GpuConfig
    catalog: CatalogConfig
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    source_path: Path | None = None
    project_root: Path = field(default_factory=lambda: PACKAGE_ROOT)


def _as_path(value: Any) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "unset"}:
        return None
    return Path(text).expanduser()


def _env_path(name: str) -> Path | None | object:
    raw = os.environ.get(name)
    if raw is None:
        return _MISSING
    return _as_path(raw)


_MISSING = object()


def _gpu_preference(raw: Any) -> tuple[GpuPreference, ...]:
    if not raw:
        return GpuConfig().preference
    items: list[GpuPreference] = []
    for entry in raw:
        items.append(
            GpuPreference(
                match=str(entry["match"]),
                role=str(entry.get("role", "primary")),
                vram_gb=int(entry.get("vram_gb", 0)),
                max_model_fit_gb=(
                    int(entry["max_model_fit_gb"])
                    if entry.get("max_model_fit_gb") is not None
                    else None
                ),
            )
        )
    return tuple(items)


def _resolve_database(database: Path, project_root: Path) -> Path:
    if database.is_absolute():
        return database
    return (project_root / database).resolve()


def load_config(
    path: str | Path | None = None,
    *,
    ssd_root: str | Path | None = None,
    hdd_root: str | Path | None = None,
    database: str | Path | None = None,
    extra_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
) -> JunctionsConfig:
    """Load config/junctions.yaml and apply CLI or environment overrides."""

    config_path: Path | None
    if path is not None:
        config_path = Path(path).expanduser()
    elif os.environ.get("JUNCTIONS_CONFIG"):
        config_path = Path(os.environ["JUNCTIONS_CONFIG"]).expanduser()
    elif DEFAULT_CONFIG_PATH.is_file():
        config_path = DEFAULT_CONFIG_PATH
    elif (Path.cwd() / "config" / "junctions.yaml").is_file():
        config_path = Path.cwd() / "config" / "junctions.yaml"
    else:
        config_path = None

    data: dict[str, Any] = {}
    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"config file not found: {config_path}")
        loaded = yaml.safe_load(config_path.read_text()) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"config file must contain a mapping: {config_path}")
        data = loaded

    project_root = (
        config_path.parent.parent
        if config_path is not None and config_path.parent.name == "config"
        else PACKAGE_ROOT
    )

    idle_raw = data.get("idle") or {}
    api_raw = data.get("api") or {}
    gpu_raw = data.get("gpu") or {}
    catalog_raw = data.get("catalog") or {}
    runtime_raw = data.get("runtime") or {}
    router_raw = data.get("router") or {}

    resolved_ssd = _as_path(data.get("ssd_root", DEFAULT_SSD_ROOT))
    resolved_hdd = _as_path(data.get("hdd_root"))

    env_ssd = _env_path("JUNCTIONS_SSD_ROOT")
    env_hdd = _env_path("JUNCTIONS_HDD_ROOT")
    env_db = os.environ.get("JUNCTIONS_CATALOG_DB")
    env_router = os.environ.get("JUNCTIONS_ROUTER_MANAGEMENT_URL")
    env_default_model = os.environ.get("JUNCTIONS_DEFAULT_MODEL")

    if env_ssd is not _MISSING:
        resolved_ssd = env_ssd  # type: ignore[assignment]
    if env_hdd is not _MISSING:
        resolved_hdd = env_hdd  # type: ignore[assignment]
    if ssd_root is not None:
        resolved_ssd = _as_path(ssd_root)
    if hdd_root is not None:
        resolved_hdd = _as_path(hdd_root)

    db_value = database or env_db or catalog_raw.get("database") or DEFAULT_DATABASE
    db_path = _resolve_database(Path(str(db_value)).expanduser(), project_root)

    return JunctionsConfig(
        ssd_root=resolved_ssd,
        hdd_root=resolved_hdd,
        api=ApiConfig(
            host=str(api_raw.get("host", "127.0.0.1")),
            port=int(api_raw.get("port", DEFAULT_API_PORT)),
        ),
        idle=IdleWindows(
            in_use_minutes=int(idle_raw.get("in_use_minutes", 5)),
            high_traffic_hours=int(idle_raw.get("high_traffic_hours", 1)),
            high_traffic_days=int(idle_raw.get("high_traffic_days", 1)),
            low_traffic_days=int(idle_raw.get("low_traffic_days", 1)),
            cold_days=int(idle_raw.get("cold_days", 3)),
        ),
        gpu=GpuConfig(preference=_gpu_preference(gpu_raw.get("preference"))),
        catalog=CatalogConfig(
            database=db_path,
            scan_depth=int(catalog_raw.get("scan_depth", DEFAULT_SCAN_DEPTH)),
            extra_roots=tuple(
                path
                for path in (
                    _as_path(item)
                    for item in (
                        extra_roots
                        if extra_roots is not None
                        else (catalog_raw.get("extra_roots") or [])
                    )
                )
                if path is not None
            ),
        ),
        runtime=RuntimeConfig(
            cuda_reserve_gb=float(runtime_raw.get("cuda_reserve_gb", 1.0)),
            ram_reserve_gb=float(runtime_raw.get("ram_reserve_gb", 8.0)),
            kv_overhead_gb=float(runtime_raw.get("kv_overhead_gb", 1.0)),
            worker_host=str(runtime_raw.get("worker_host", "127.0.0.1")),
            worker_port_start=int(runtime_raw.get("worker_port_start", 8100)),
            vllm_bin=str(runtime_raw.get("vllm_bin", "vllm")),
            start_timeout_s=float(runtime_raw.get("start_timeout_s", 120.0)),
            sleep_level=int(runtime_raw.get("sleep_level", 1)),
            gguf_tokenizer=(
                str(runtime_raw["gguf_tokenizer"])
                if runtime_raw.get("gguf_tokenizer")
                else None
            ),
            image_python=(
                str(runtime_raw["image_python"]) if runtime_raw.get("image_python") else None
            ),
            image_backend=str(runtime_raw.get("image_backend", "auto")),
            enable_tool_calling=bool(runtime_raw.get("enable_tool_calling", True)),
        ),
        router=RouterConfig(
            management_url=str(
                env_router
                or router_raw.get("management_url", "http://127.0.0.1:8080")
            ),
            inference_url=str(router_raw.get("inference_url", "http://127.0.0.1:8899")),
            entrypoint=str(router_raw.get("entrypoint", "vllm-sr/auto")),
            timeout_s=float(router_raw.get("timeout_s", 5.0)),
            default_model=str(
                env_default_model or router_raw.get("default_model", "Phi-2")
            ),
        ),
        source_path=config_path,
        project_root=project_root,
    )
