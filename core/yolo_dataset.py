from pathlib import Path
from typing import Any

import cv2


COCO_NAMES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

COCO_CATEGORY_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38,
    39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75,
    76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)


def load_yolo_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    if not images_path.is_dir():
        raise FileNotFoundError(f"Images directory does not exist: {images_path}")
    if not labels_path.is_dir():
        raise FileNotFoundError(f"Labels directory does not exist: {labels_path}")

    categories = [
        {"id": category_id, "name": name}
        for category_id, name in zip(COCO_CATEGORY_IDS, COCO_NAMES, strict=True)
    ]
    records = []
    image_files = sorted(
        path
        for path in images_path.glob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    for image_id, image_path in enumerate(image_files, start=1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        height, width = image.shape[:2]
        label_path = labels_path / f"{image_path.stem}.txt"
        annotations = []
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"Invalid YOLO label in {label_path}: {line}")
                class_index, center_x, center_y, box_width, box_height = map(
                    float,
                    parts,
                )
                class_index_int = int(class_index)
                if class_index != class_index_int or not 0 <= class_index_int < len(COCO_NAMES):
                    raise ValueError(f"Invalid class index in {label_path}: {class_index}")
                x_min = (center_x - box_width / 2.0) * width
                y_min = (center_y - box_height / 2.0) * height
                x_max = (center_x + box_width / 2.0) * width
                y_max = (center_y + box_height / 2.0) * height
                annotations.append(
                    {
                        "category_id": COCO_CATEGORY_IDS[class_index_int],
                        "bbox_xyxy": [
                            max(0.0, x_min),
                            max(0.0, y_min),
                            min(float(width), x_max),
                            min(float(height), y_max),
                        ],
                        "iscrowd": 0,
                    }
                )

        records.append(
            {
                "image_id": f"yolo:{image_id}",
                "source_image_id": image_id,
                "source_id": image_path.stem,
                "split": "test",
                "scenario": "source",
                "image_path": str(image_path.resolve()),
                "width": width,
                "height": height,
                "annotations": annotations,
                "categories": categories,
                "source": "YOLO dataset",
            }
        )

    if not records:
        raise ValueError("No images were found.")
    return records, categories
