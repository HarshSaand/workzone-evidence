#!/usr/bin/env python3
"""Export the trained detector for local browser inference."""

import argparse
from pathlib import Path
from shutil import copy2

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("web/model/workzone-evidence.onnx"))
    args = parser.parse_args()

    model = YOLO(args.weights)
    exported = Path(model.export(format="onnx", imgsz=640, simplify=True, dynamic=False, opset=19))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    copy2(exported, args.output)
    print(args.output)


if __name__ == "__main__":
    main()

