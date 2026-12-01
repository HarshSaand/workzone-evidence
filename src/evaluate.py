#!/usr/bin/env python3
"""Evaluate a trained detector and write a machine-readable evidence report."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
from ultralytics import YOLO


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation.json"))
    parser.add_argument("--device", default="mps")
    return parser.parse_args()


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    metrics = model.val(
        data="data/roadwork/roadwork.yaml",
        split="val",
        imgsz=640,
        batch=8,
        device=args.device,
        plots=True,
        save_json=True,
        project="runs",
        name="heldout-evaluation",
    )
    names = model.names
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "weights": str(args.weights),
        "weights_sha256": sha256(args.weights),
        "split": "official ROADWork GPS-separated validation split",
        "device": args.device,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__},
        "metrics": {
            "map_50_95": float(metrics.box.map),
            "map_50": float(metrics.box.map50),
            "map_75": float(metrics.box.map75),
            "mean_precision": float(metrics.box.mp),
            "mean_recall": float(metrics.box.mr),
        },
        "per_class_map_50_95": {
            names[index]: float(value) for index, value in enumerate(metrics.box.maps)
        },
        "limitations": [
            "The GPS split is spatially separated but contains cities represented in training.",
            "These are offline object-detection results, not driving or navigation validation.",
            "The model can miss small, occluded, rare, or unfamiliar work-zone objects.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

