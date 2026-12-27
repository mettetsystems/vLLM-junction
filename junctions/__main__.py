"""Command-line entry point for catalog scan, listing, and the OpenAI API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from junctions.catalog import Catalog, refresh_catalog
from junctions.config import load_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="junctions",
        description="Scan SSD/HDD model roots and persist the vLLM Junctions catalog.",
    )
    parser.add_argument("--config", type=Path, help="Path to junctions.yaml")
    parser.add_argument("--ssd-root", type=Path, help="Override the SSD model root")
    parser.add_argument("--hdd-root", type=Path, help="Override the HDD model root")
    parser.add_argument("--database", type=Path, help="Override the SQLite catalog path")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scan", help="Scan configured roots and update the catalog")
    list_parser = sub.add_parser("list", help="List cataloged models")
    list_parser.add_argument("--all", action="store_true", help="Include models no longer present")
    list_parser.add_argument("--json", action="store_true", help="Emit JSON")
    serve_parser = sub.add_parser("serve", help="Run the OpenAI-compatible API")
    serve_parser.add_argument("--host", help="Override the API bind host")
    serve_parser.add_argument("--port", type=int, help="Override the API bind port")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = load_config(
        args.config,
        ssd_root=args.ssd_root,
        hdd_root=args.hdd_root,
        database=args.database,
    )

    if args.command == "serve":
        from junctions.api import run_server

        run_server(config, host=args.host, port=args.port)
        return 0

    if args.command == "scan":
        scan = refresh_catalog(config)
        print(f"catalog: {config.catalog.database}")
        for root in scan.roots:
            location = root.root if root.root is not None else "(unset)"
            print(f"{root.storage}: {root.status} {location}")
            print(f"  registered: {len(root.models)}")
            print(f"  skipped: {len(root.skipped)}")
            for skipped in root.skipped:
                print(f"    skip {skipped.reason}: {skipped.path}")
        print(f"models: {len(scan.models)}")
        return 0

    with Catalog(config.catalog.database) as catalog:
        entries = catalog.list_models(present_only=not args.all)
        if args.json:
            payload = [
                {
                    "name": entry.name,
                    "path": entry.path,
                    "storage": entry.storage,
                    "architecture": entry.architecture,
                    "model_type": entry.model_type,
                    "weight_format": entry.weight_format,
                    "size_bytes": entry.size_bytes,
                    "present": entry.present,
                }
                for entry in entries
            ]
            json.dump(payload, sys.stdout, indent=2)
            sys.stdout.write("\n")
            return 0
        if not entries:
            print("catalog is empty")
            return 0
        for entry in entries:
            state = "present" if entry.present else "missing"
            print(
                f"{entry.name}\t{entry.storage}\t{state}\t{entry.weight_format}\t{entry.path}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
