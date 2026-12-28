from __future__ import annotations

import json
from pathlib import Path

import yaml

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


def test_prometheus_scrapes_junctions_metrics() -> None:
    payload = yaml.safe_load((DEPLOY / "prometheus.yml").read_text(encoding="utf-8"))
    jobs = payload["scrape_configs"]
    junctions = next(job for job in jobs if job["job_name"] == "junctions")
    assert junctions["metrics_path"] == "/metrics"
    targets = junctions["static_configs"][0]["targets"]
    assert "127.0.0.1:8088" in targets


def test_compose_ships_prometheus_grafana_and_semantic_router() -> None:
    payload = yaml.safe_load((DEPLOY / "docker-compose.yml").read_text(encoding="utf-8"))
    services = payload["services"]
    assert "prometheus" in services
    assert "grafana" in services
    assert "semantic-router" in services
    assert services["prometheus"]["network_mode"] == "host"
    assert services["grafana"]["network_mode"] == "host"
    router = services["semantic-router"]
    assert router["network_mode"] == "host"
    assert "vllm-sr" in router["image"]
    assert router["environment"]["VLLM_SR_PLATFORM"] == "cpu"
    grafana_env = services["grafana"]["environment"]
    plugin = grafana_env["GF_PLUGINS_PREINSTALL"]
    assert "infinity" in plugin


def test_semantic_router_config_lists_junctions_workers_as_backends() -> None:
    payload = yaml.safe_load((DEPLOY / "semantic-router.yaml").read_text(encoding="utf-8"))
    names = {item["name"] for item in payload["providers"]["models"]}
    assert names == {"Phi-2", "Qwen3-32B"}
    endpoints = {
        ref["endpoint"]
        for item in payload["providers"]["models"]
        for ref in item["backend_refs"]
    }
    assert endpoints == {"127.0.0.1:8100", "127.0.0.1:8101"}
    providers = {
        ref["provider"]
        for item in payload["providers"]["models"]
        for ref in item["backend_refs"]
    }
    assert providers == {"vllm"}
    entry_names = {
        name
        for item in payload["entrypoints"]
        for name in item["model_names"]
    }
    assert "vllm-sr/auto" in entry_names


def test_grafana_dashboard_covers_state_and_admin_pins() -> None:
    dashboard = json.loads((DEPLOY / "grafana" / "dashboards" / "junctions.json").read_text(encoding="utf-8"))
    titles = {panel["title"] for panel in dashboard["panels"]}
    assert "Model state and placement controls" in titles
    assert "Prometheus model location" in titles
    assert "GPU / RAM / SSD / HDD location" in titles
    assert "Request rate by model" in titles
    assert "Load latency" in titles
    assert "Time since last use" in titles
    encoded = json.dumps(dashboard)
    assert "/admin/models" in encoded
    assert "/admin/pin" in encoded
    assert "/admin/load" in encoded
    assert "/admin/unload" in encoded
    assert "Pin SSD" in encoded
    assert "Move to HDD" in encoded
    assert "junctions_model_tier_code" in encoded
    assert "junctions_model_last_used_timestamp_seconds" in encoded
    assert "junctions_model_location" in encoded
    assert "junctions_model_requests_total" in encoded
    assert "junctions_model_load_latency_seconds" in encoded
    assert "junctions/auto" not in encoded

    sources = yaml.safe_load(
        (DEPLOY / "grafana" / "provisioning" / "datasources" / "datasources.yml").read_text(
            encoding="utf-8"
        )
    )
    names = {item["name"] for item in sources["datasources"]}
    assert names == {"Prometheus", "Junctions"}
