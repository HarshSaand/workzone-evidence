import json
from pathlib import Path

from PIL import Image

from src.prepare_dataset import convert_split


def test_coco_box_is_converted_to_normalized_yolo_row(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (200, 100), color="white").save(images / "frame.jpg")
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "categories": [{"id": 4, "name": "Cone"}],
                "images": [
                    {
                        "id": 7,
                        "file_name": "frame.jpg",
                        "width": 200,
                        "height": 100,
                        "city_name": "test",
                        "video_info": {"vid_id": "video-1"},
                    }
                ],
                "annotations": [
                    {"id": 9, "image_id": 7, "category_id": 4, "bbox": [20, 10, 40, 20]}
                ],
            }
        )
    )

    report, names = convert_split(annotations, images, tmp_path / "out", "val")

    assert names == ["Cone"]
    assert report["images"] == 1
    assert report["class_counts"] == {"Cone": 1}
    label = (tmp_path / "out/labels/val/frame.txt").read_text().strip()
    assert label == "0 0.20000000 0.20000000 0.20000000 0.20000000"


def test_empty_image_writes_empty_label_file(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (10, 10), color="white").save(images / "empty.jpg")
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "Worker"}],
                "images": [{"id": 1, "file_name": "empty.jpg", "width": 10, "height": 10}],
                "annotations": [],
            }
        )
    )

    convert_split(annotations, images, tmp_path / "out", "train")

    assert (tmp_path / "out/labels/train/empty.txt").read_text() == ""

