#!/usr/bin/env python3
"""Audit exact-file and source-video overlap between official split manifests."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    reports = json.loads(Path("data/roadwork/split_report.json").read_text())
    by_split = {item["split"]: item for item in reports}
    train_manifest = by_split["train"]["manifest"]
    val_manifest = by_split["val"]["manifest"]

    train_videos = {item["video_id"] for item in train_manifest if item.get("video_id")}
    val_videos = {item["video_id"] for item in val_manifest if item.get("video_id")}
    shared_videos = sorted(train_videos & val_videos)

    hashes = {}
    duplicate_hashes = Counter()
    for split, manifest in (("train", train_manifest), ("val", val_manifest)):
        for item in manifest:
            path = Path("data/roadwork/images") / split / item["file_name"]
            file_hash = digest(path)
            previous = hashes.get(file_hash)
            if previous and previous[0] != split:
                duplicate_hashes[file_hash] += 1
            else:
                hashes[file_hash] = (split, item["file_name"])

    audit = {
        "train_images": len(train_manifest),
        "validation_images": len(val_manifest),
        "exact_cross_split_duplicate_hashes": len(duplicate_hashes),
        "train_video_ids": len(train_videos),
        "validation_video_ids": len(val_videos),
        "shared_video_ids": len(shared_videos),
        "shared_video_id_examples": shared_videos[:20],
        "interpretation": (
            "The official GPS split is not described as sequence-independent. "
            "Shared source videos are reported rather than hidden."
        ),
    }
    output = Path("artifacts/split_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

