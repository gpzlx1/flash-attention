"""Command-line interface for FA4 CuTe AOT bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compiler import build_bundle
from .config import load_config
from .manifest import load_manifest
from .runtime import AOTBundle


def _config_summary(config) -> dict:
    return {
        "config": str(config.source_path),
        "operator": "flash_attn_cute",
        "target_archs": list(config.target_archs),
        "kernel_key_count": len(config.kernel_keys),
        "kernel_keys": [
            {
                "compile_key": kernel_key.literal,
                "family": kernel_key.family,
                "target_arch": kernel_key.target_arch,
            }
            for kernel_key in config.kernel_keys
        ],
        "output_directory": str(config.output_directory),
    }


def _manifest_summary(
    path: Path,
    *,
    validate: bool,
    check_current_arch: bool = True,
) -> dict:
    manifest = load_manifest(path)
    if validate:
        AOTBundle(path.resolve(), manifest).validate(check_current_arch=check_current_arch)
    return {
        "bundle": str(path.resolve()),
        "operator": manifest.operator,
        "target_archs": list(manifest.target_archs),
        "artifact_count": len(manifest.artifacts),
        "artifact_bytes": sum(record.size_bytes for record in manifest.artifacts),
        "validated": validate,
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ("validate", "plan", "build"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("config", type=Path)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("bundle", type=Path)
    inspect_parser.add_argument(
        "--validate-runtime",
        action="store_true",
        help="also verify runtime compatibility and all artifact checksums",
    )
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.command in {"validate", "plan"}:
        print(json.dumps(_config_summary(load_config(args.config)), indent=2))
        return
    if args.command == "build":
        config = load_config(args.config)
        build_bundle(config)
        print(
            json.dumps(
                _manifest_summary(
                    config.output_directory,
                    validate=True,
                    check_current_arch=False,
                ),
                indent=2,
            )
        )
        return
    print(
        json.dumps(
            _manifest_summary(args.bundle, validate=args.validate_runtime),
            indent=2,
        )
    )
