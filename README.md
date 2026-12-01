# Workzone Evidence

Workzone Evidence tests a compact object detector on the official ROADWork benchmark. It focuses on a narrow question: can a small model find work-zone objects in locations kept at least 100 metres apart from its training images?

This is an offline research project. It does not plan a route, control a vehicle, or make a driving decision.

## What is measured

- 17 labels in this annotation release, including workers, barriers, cones, drums, signs and work vehicles
- the official GPS-separated train and validation split
- mAP50-95, mAP50, precision, recall and per-class AP
- retained false positives and missed objects in the public example set

The GPS split is spatially separated, but it is not a city-held-out test. Both splits contain images from the same set of cities. The repository does not describe the result as cross-city generalisation.

The split audit found no exact image duplicates across train and validation. It also found 194 shared source-video IDs, so the result is not described as sequence-independent.

## Reproduce the study

1. Download `images.zip` and `annotations.zip` from the [official ROADWork release](https://github.com/anuragxel/roadwork-dataset).
2. Create the environment with `uv venv .venv` and `uv pip install --python .venv/bin/python -r requirements.txt`.
3. Convert the official COCO annotations:

```bash
.venv/bin/python src/prepare_dataset.py \
  --images /path/to/ROADWork/images \
  --annotations /path/to/ROADWork/annotations
```

4. Train and evaluate:

```bash
.venv/bin/python src/train.py
.venv/bin/python src/evaluate.py \
  --weights runs/roadwork-yolo11n/weights/best.pt
.venv/bin/python src/audit_splits.py
.venv/bin/python src/export_model.py \
  --weights runs/roadwork-yolo11n/weights/best.pt
```

The static evidence page in `web/` includes local browser inference with the exported ONNX model. A selected file stays on the visitor's device.

The model uses a YOLO11n checkpoint, 640-pixel inputs, a fixed seed and 10 epochs. The exact configuration is in `configs/train.yaml`. Results are written to `artifacts/evaluation.json` rather than copied into this README by hand.

The validation split is used during training for checkpoint selection and early stopping. Reported values therefore describe the selected checkpoint on that validation split, not performance on a separate untouched test set. The evidence file records hashes for the selected checkpoint and browser export.

PyTorch reports a non-deterministic MPS gradient operation on this hardware. The run is configuration-reproducible, but repeated Apple GPU training may not be bit-for-bit identical.

## Dataset and license

ROADWork was introduced by Ghosh et al. at ICCV 2025. The dataset repository states that the ROADWork data is licensed under ODC-By 1.0. The code in this repository is MIT licensed. The trained weights inherit the applicable model and dataset terms; review them before redistribution.

## Limits

- Results are measured on ROADWork, not on a vehicle or public road.
- Small, distant and occluded objects remain difficult.
- Rare classes have wider uncertainty than common categories.
- A detection is evidence for review, not an instruction to proceed.

## Citation

```bibtex
@inproceedings{ghosh2025roadwork,
  title={ROADWork: A Dataset and Benchmark for Learning to Recognize, Observe, Analyze and Drive Through Work Zones},
  author={Ghosh, Anurag and Zheng, Shen and Tamburo, Robert and Vuong, Khiem and Alvarez-Padilla, Juan and Zhu, Hailiang and Cardei, Michael and Dunn, Nicholas and Mertz, Christoph and Narasimhan, Srinivasa G.},
  booktitle={ICCV},
  year={2025}
}
```

