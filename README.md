# vLLM Junctions

Local Model-as-a-Service control plane for vLLM checkpoints stored on SSD and HDD.

This repository currently contains the project scaffold: configuration, a SQLite catalog, and a scanner that registers vLLM-loadable checkpoints. Worker lifecycle, the OpenAI-compatible API, the UI, Grafana, and Semantic Router are later phases.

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
- Idle windows for the later placement ladder
- GPU preference: RTX 5090 first, RTX 2070 for models that fit in 8 GB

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

The scanner registers Hugging Face-style checkpoints that vLLM can load (`config.json` plus weight files). It skips diffusion pipelines, ASR models, and GGUF-only trees. Catalog state is stored in SQLite (`data/junctions.sqlite` by default).

## Tests

```bash
pytest
```
