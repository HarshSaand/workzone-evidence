#!/usr/bin/env python3
"""Convert the official ROADWork COCO annotations to a YOLO detection dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/roadwork"))
    return parser.parse_args()


def convert_split(annotation_path: Path, images_root: Path, output: Path, split: str):
    payload = json.loads(annotation_path.read_text())
    categories = sorted(payload["categories"], key=lambda item: item["id"])
    class_index = {item["id"]: index for index, item in enumerate(categories)}
    by_image = defaultdict(list)
    for annotation in payload["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    image_dir = output / "images" / split
    label_dir = output / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    missing = []
    counts = Counter()
    manifest = []
    for image in payload["images"]:
        source = images_root / image["file_name"]
        if not source.exists():
            candidates = list(images_root.glob(f"{Path(image['file_name']).stem}.*"))
            if not candidates:
                missing.append(image["file_name"])
                continue
            source = candidates[0]
        destination = image_dir / source.name
        if not destination.exists():
            os.symlink(source.resolve(), destination)

        width, height = image["width"], image["height"]
        rows = []
        for annotation in by_image[image["id"]]:
            x, y, box_width, box_height = annotation["bbox"]
            if box_width <= 0 or box_height <= 0:
                continue
            class_id = class_index[annotation["category_id"]]
            rows.append(
                f"{class_id} {(x + box_width / 2) / width:.8f} "
                f"{(y + box_height / 2) / height:.8f} {box_width / width:.8f} "
                f"{box_height / height:.8f}"
            )
            counts[class_id] += 1
        (label_dir / f"{source.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        manifest.append(
            {
                "file_name": source.name,
                "source_image_id": image["id"],
                "city": image.get("city_name"),
                "video_id": image.get("video_info", {}).get("vid_id"),
                "scene_tags": image.get("scene_level_tags", {}),
            }
        )

    return {
        "split": split,
        "images": len(manifest),
        "annotations": sum(counts.values()),
        "class_counts": {categories[index]["name"]: counts[index] for index in range(len(categories))},
        "missing_images": missing,
        "source_annotation": str(annotation_path),
        "source_sha256": sha256(annotation_path),
        "manifest": manifest,
    }, [item["name"] for item in categories]


def main() -> None:
    args = parse_args()
    split_files = {
        "train": args.annotations / "instances_train_gps_split.json",
        "val": args.annotations / "instances_val_gps_split.json",
    }
    reports = []
    names = None
    for split, annotation_path in split_files.items():
        report, split_names = convert_split(annotation_path, args.images, args.output, split)
        reports.append(report)
        names = names or split_names
        if names != split_names:
            raise RuntimeError("Category order differs between official splits")

    dataset_yaml = {
        "path": str(args.output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for index, name in enumerate(names)},
    }
    (args.output / "roadwork.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False))
    (args.output / "split_report.json").write_text(json.dumps(reports, indent=2))
    print(json.dumps([{key: value for key, value in report.items() if key != "manifest"} for report in reports], indent=2))


if __name__ == "__main__":
    main()

