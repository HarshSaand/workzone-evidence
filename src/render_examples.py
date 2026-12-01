#!/usr/bin/env python3
"""Render held-out predictions for the static public demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


PALETTE = ["#f97316", "#38bdf8", "#a3e635", "#facc15", "#c084fc", "#fb7185"]


def render_prediction(result, names: dict[int, str], output: Path) -> list[dict[str, object]]:
    """Draw compact, readable annotations without changing the detections."""
    image = Image.open(result.path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(12, round(image.width / 90)))
    detections: list[dict[str, object]] = []

    if result.boxes is None:
        image.save(output, quality=92)
        return detections

    boxes = sorted(
        zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()),
        key=lambda item: item[2],
        reverse=True,
    )
    for rank, (coords, class_id, confidence) in enumerate(boxes):
        label = names[int(class_id)]
        detections.append({"label": label, "confidence": round(confidence, 4)})
        if rank >= 20:
            continue

        x1, y1, x2, y2 = (round(value) for value in coords)
        color = PALETTE[int(class_id) % len(PALETTE)]
        width = max(2, round(image.width / 640))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)

        text = f"{label} {confidence:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font, stroke_width=0)
        text_width, text_height = right - left, bottom - top
        label_y = y1 - text_height - 6 if y1 >= text_height + 8 else y1 + 2
        label_x = min(x1, max(2, image.width - text_width - 8))
        draw.rounded_rectangle(
            (label_x, label_y, label_x + text_width + 6, label_y + text_height + 4),
            radius=2,
            fill="#111827",
        )
        draw.text((label_x + 3, label_y + 2), text, fill="#ffffff", font=font)

    image.save(output, quality=92)
    return detections


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("web/public/examples"))
    args = parser.parse_args()

    manifest = json.loads(Path("data/roadwork/split_report.json").read_text())[1]["manifest"]
    selected = manifest[:: max(1, len(manifest) // args.count)][: args.count]
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    index = []
    for item in selected:
        source = Path("data/roadwork/images/val") / item["file_name"]
        result = model.predict(source, imgsz=640, conf=0.25, device="mps", verbose=False)[0]
        output_name = f"prediction-{len(index) + 1:02d}.jpg"
        detections = render_prediction(result, model.names, args.output / output_name)
        index.append(
            {
                "image": output_name,
                "source": item["file_name"],
                "city": item["city"],
                "detections": detections,
                "license": "ROADWork dataset, ODC-By 1.0",
            }
        )
    (args.output / "index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()

