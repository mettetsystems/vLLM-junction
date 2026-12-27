"""Prometheus metrics for per-model tier, location, request rate, and load latency."""

from __future__ import annotations

from datetime import timezone
from typing import Iterable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from junctions.placement import (
    RESIDENCY_AWAKE,
    RESIDENCY_SLEEPING,
    ModelView,
    parse_time,
)

LOCATION_GPU = "gpu"
LOCATION_RAM = "ram"
LOCATION_SSD = "ssd"
LOCATION_HDD = "hdd"

TIER_CODES = {
    "cold": 0,
    "low_traffic": 1,
    "high_traffic": 2,
    "in_use": 3,
}

LOAD_LATENCY_BUCKETS = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    300.0,
)


def location_for(view: ModelView) -> str:
    """Map residency and storage onto GPU, RAM, SSD, or HDD."""

    worker = view.worker
    if worker is not None and worker.awake:
        return LOCATION_GPU
    if view.state.residency == RESIDENCY_AWAKE:
        return LOCATION_GPU
    if worker is not None and worker.sleeping:
        return LOCATION_RAM
    if view.state.residency == RESIDENCY_SLEEPING:
        return LOCATION_RAM
    storage = view.entry.storage or view.state.storage or LOCATION_SSD
    if storage == LOCATION_HDD:
        return LOCATION_HDD
    return LOCATION_SSD


def last_used_timestamp(value: str | None) -> float:
    parsed = parse_time(value)
    if parsed is None:
        return 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


class JunctionsMetrics:
    """Per-app Prometheus registry. State gauges refresh on scrape."""

    content_type = CONTENT_TYPE_LATEST

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.models = Gauge(
            "junctions_models",
            "Catalog models currently present",
            registry=self.registry,
        )
        self.tier = Gauge(
            "junctions_model_tier",
            "Current placement tier for a model (1 for the active tier)",
            ["model", "tier"],
            registry=self.registry,
        )
        self.tier_code = Gauge(
            "junctions_model_tier_code",
            "Numeric placement tier: 0 cold, 1 low_traffic, 2 high_traffic, 3 in_use",
            ["model"],
            registry=self.registry,
        )
        self.last_used = Gauge(
            "junctions_model_last_used_timestamp_seconds",
            "Unix timestamp of last use; 0 if the model has never been used",
            ["model"],
            registry=self.registry,
        )
        self.location = Gauge(
            "junctions_model_location",
            "Current GPU, RAM, SSD, or HDD location (1 for the active location)",
            ["model", "location"],
            registry=self.registry,
        )
        self.residency = Gauge(
            "junctions_model_residency",
            "Worker residency (1 for the active residency)",
            ["model", "residency"],
            registry=self.registry,
        )
        self.storage = Gauge(
            "junctions_model_storage",
            "Checkpoint storage (1 for the active store)",
            ["model", "storage"],
            registry=self.registry,
        )
        self.active_requests = Gauge(
            "junctions_model_active_requests",
            "In-flight requests for a model",
            ["model"],
            registry=self.registry,
        )
        self.gpu_index = Gauge(
            "junctions_model_gpu_index",
            "GPU index when the model is resident on a worker; -1 otherwise",
            ["model"],
            registry=self.registry,
        )
        self.requests = Counter(
            "junctions_model_requests_total",
            "Completion requests accepted for a catalog model",
            ["model", "route"],
            registry=self.registry,
        )
        self.load_latency = Histogram(
            "junctions_model_load_latency_seconds",
            "Seconds to promote, wake, or confirm a model is ready to serve",
            ["model"],
            buckets=LOAD_LATENCY_BUCKETS,
            registry=self.registry,
        )

    def refresh(self, views: Iterable[ModelView]) -> None:
        snapshot = list(views)
        self.models.set(len(snapshot))
        self.tier.clear()
        self.tier_code.clear()
        self.last_used.clear()
        self.location.clear()
        self.residency.clear()
        self.storage.clear()
        self.active_requests.clear()
        self.gpu_index.clear()
        for view in snapshot:
            name = view.entry.name
            self.tier.labels(model=name, tier=view.tier).set(1)
            self.tier_code.labels(model=name).set(TIER_CODES.get(view.tier, -1))
            self.last_used.labels(model=name).set(last_used_timestamp(view.state.last_used_at))
            self.location.labels(model=name, location=location_for(view)).set(1)
            self.residency.labels(model=name, residency=view.state.residency).set(1)
            storage = view.entry.storage or view.state.storage or LOCATION_SSD
            self.storage.labels(model=name, storage=storage).set(1)
            self.active_requests.labels(model=name).set(view.state.active_requests)
            gpu = view.state.gpu_index
            if gpu is None and view.worker is not None:
                gpu = view.worker.gpu_index
            self.gpu_index.labels(model=name).set(-1 if gpu is None else gpu)

    def inc_request(self, model: str, route: str) -> None:
        self.requests.labels(model=model, route=route).inc()

    def observe_load(self, model: str, seconds: float) -> None:
        self.load_latency.labels(model=model).observe(max(0.0, seconds))

    def render(self) -> bytes:
        return generate_latest(self.registry)
