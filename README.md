# vLLM Junction

Local Model-as-a-Service control plane for vLLM checkpoints stored on SSD and HDD.

This repository contains the project scaffold, worker lifecycle, the idle placement ladder, the OpenAI-compatible API, the model selection UI, Prometheus/Grafana observability, and Semantic Router auto-routing.

## Requirements

- Python 3.11
- Model roots are optional. The scanner skips a root that is unset or not mounted.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Configuration

Defaults live in [`config/junctions.yaml`](config/junctions.yaml):

- SSD root: `/run/media/ojoseph/model-repo`
- HDD root: unset until the cold store is mounted
- API port: `8088`
- Idle windows for the placement ladder
- GPU preference: RTX 5090 first, RTX 2070 for models that fit in 8 GB
- Semantic Router management URL: `http://127.0.0.1:8080`
- Default chat model for auto-route fallback: `Qwen3-32B-AWQ`
- HDD model root: `/run/media/ojoseph/hdd/junction-models`

Override paths without editing the file:

```bash
export JUNCTIONS_SSD_ROOT=/path/to/ssd-models
export JUNCTIONS_HDD_ROOT=/path/to/hdd-models   # optional
export JUNCTIONS_CATALOG_DB=/path/to/junctions.sqlite
```

## Scan the catalog

```bash
junctions scan
junctions list
```

Point the scanner at temporary directories when the workstation mounts are absent:

```bash
junctions --ssd-root /tmp/ssd-models --hdd-root /tmp/hdd-models scan
```

The scanner registers Hugging Face-style checkpoints that vLLM can load (`config.json` plus weight files), GGUF-only LLM trees, and Diffusers image pipelines such as FLUX. It skips ASR models. Extra roots such as the local Hugging Face cache can be listed in `catalog.extra_roots`. Catalog state is stored in SQLite (`data/junctions.sqlite` by default).

## Workers and placement

`junctions.workers` starts one worker process per resident model with sleep/wake support. Free VRAM is read from NVML when a GPU is present. Each awake model gets a `--gpu-memory-utilization` slice so several processes can share a GPU. `--cpu-offload-gb` is set when weights exceed free VRAM. Qwen3 workers start with `--enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3`. GGUF workers serve the `.gguf` file and use the configured tokenizer/config path. FLUX workers start `junctions.image_worker` unless `runtime.image_backend` is `omni`.

Before a worker starts or wakes, Junction checks GPU occupancy with NVML, then `nvidia-smi`. Display and compositor processes may hold a little VRAM and do not block a start. Junction refuses to load a model when another compute process already holds the target GPU, and the error report lists every current GPU process with PID, name, GPU index or UUID, and memory when those values are available. Junction's own running workers are not treated as foreign occupants, so several of its models can still share a GPU. If neither NVML nor `nvidia-smi` can read the GPUs, the start fails with a clear error.

`junctions.placement` applies the idle ladder:

- `in_use`: queried in the last few minutes; weights stay awake on GPU
- `high_traffic`: used within the last day; sleep level 1 when RAM allows, otherwise stop and keep files on SSD
- `low_traffic`: idle more than a day; process stopped, files on SSD
- `cold`: idle multiple days; move to HDD only when the HDD is mounted

Operator pins can keep a model on SSD or request an HDD move. Promoting a model copies it from HDD to SSD when needed. Concurrent promotions of the same model wait on one copy.

## OpenAI-compatible API

vLLM Junction is the public endpoint. Start it on the configured host and port (`127.0.0.1:8088` by default):

```bash
junctions serve
```

Clients send a concrete catalog model name, or `junctions/auto`. A catalog name skips routing. `junctions/auto` asks the Semantic Router sidecar which backend to use. vLLM Junction then promotes that model if it is cold, sleeping, or on HDD, and proxies the request to the matching vLLM worker. Concurrent requests for the same cold model wait on one promotion.

If the router is down, vLLM Junction falls back to the last-used catalog model, then `router.default_model` (`Phi-2` by default).

```bash
curl http://127.0.0.1:8088/health
curl http://127.0.0.1:8088/v1/models
curl http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Phi-2","messages":[{"role":"user","content":"hello"}]}'
curl http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"junctions/auto","messages":[{"role":"user","content":"hello"}]}'
```

Supported routes: `/v1/chat/completions`, `/v1/completions`, `/v1/images/generations`, `/v1/models`, and `/health`. Streaming responses are proxied from the worker. Image requests promote the cataloged FLUX pipeline, then proxy to that worker.

## User UI

Open the model picker at [http://127.0.0.1:8088/ui/](http://127.0.0.1:8088/ui/) after `junctions serve`. The page lists catalog models with current tier, residency, storage, and pin. From the table you can load or unload a model, pin it to SSD, or request an HDD move. Chat sends `/v1/chat/completions` against auto-route or the chosen catalog name.

The UI uses these admin endpoints:

- `GET /admin/models` — residency, tier, storage, and pin for each catalog model
- `POST /admin/load` — `{"model":"Phi-2"}` promotes the model onto a GPU worker
- `POST /admin/unload` — `{"model":"Phi-2"}` stops the worker and leaves files on disk
- `POST /admin/pin` — `{"model":"Phi-2","pin":"ssd"}`, `"hdd"`, or `null`

An HDD pin moves files as soon as the HDD is mounted. An SSD pin keeps the checkpoint on SSD.

## Prometheus and Grafana

`junctions serve` exports Prometheus metrics at [http://127.0.0.1:8088/metrics](http://127.0.0.1:8088/metrics):

- per-model tier and last-used timestamp
- GPU, RAM, SSD, or HDD location
- request counters for `/v1/chat/completions` and `/v1/completions`
- load latency while a model is promoted, woken, or confirmed ready

Start the scrape stack from the repository root after Junctions is serving:

```bash
docker compose -f deploy/docker-compose.yml up
```

Prometheus listens on `127.0.0.1:9090`. Grafana listens on [http://127.0.0.1:3000](http://127.0.0.1:3000) and loads the Junctions dashboard. The dashboard table reads `GET /admin/models`. Load, unload, pin SSD, move to HDD, and clear pin POST the same `/admin/load`, `/admin/unload`, and `/admin/pin` endpoints the UI uses.

## Semantic Router

Semantic Router runs as a CPU sidecar. Junctions asks its management preview API (`POST /api/v1/routing/preview` on `http://127.0.0.1:8080`) which backend should serve `junctions/auto`. The sidecar config in [`deploy/semantic-router.yaml`](deploy/semantic-router.yaml) lists Junctions workers as vLLM backends. Worker ports start at `8100`.

```bash
docker compose -f deploy/docker-compose.yml up
```

Override the sidecar URL or fallback model with `JUNCTIONS_ROUTER_MANAGEMENT_URL` and `JUNCTIONS_DEFAULT_MODEL`.

## Tests

```bash
pytest
```
