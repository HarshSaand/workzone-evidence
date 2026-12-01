#!/usr/bin/env python3
"""Train the compact ROADWork object detector with a pinned configuration."""

from pathlib import Path

import yaml
from ultralytics import YOLO


def main() -> None:
    config = yaml.safe_load(Path("configs/train.yaml").read_text())
    model_path = config.pop("model")
    model = YOLO(model_path)
    model.train(data="data/roadwork/roadwork.yaml", **config)


if __name__ == "__main__":
    main()

