"""Isolated architecture worker for AOT compilation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compiler import _export_arch
from .spec import AOTKernelKey


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=("sm_90", "sm_100"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--staging-dir", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    kernel_keys = tuple(
        AOTKernelKey.parse_literal(
            target_arch=value["target_arch"],
            family=value["family"],
            value=value["compile_key"],
        )
        for value in plan["kernel_keys"]
    )
    records = _export_arch(args.arch, kernel_keys, args.staging_dir)
    args.result.write_text(json.dumps(records, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
