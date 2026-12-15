from pathlib import Path
from typing import Any
from xml.etree import ElementTree


EXDARK_TO_COCO_CATEGORY = {
    "Bicycle": ("bicycle", 2),
    "Boat": ("boat", 9),
    "Bottle": ("bottle", 44),
    "Bus": ("bus", 6),
    "Car": ("car", 3),
    "Cat": ("cat", 17),
    "Chair": ("chair", 62),
    "Cup": ("cup", 47),
    "Dog": ("dog", 18),
    "Motorbike": ("motorcycle", 4),
    "People": ("person", 1),
    "Table": ("dining table", 67),
}


def load_exdark_voc(
    annotations_dir: str | Path,
    images_dir: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    annotations_path = Path(annotations_dir)
    images_path = Path(images_dir)
    records = []
    category_ids = {
        category_id
        for _, category_id in EXDARK_TO_COCO_CATEGORY.values()
    }
    categories = [
        {"id": category_id, "name": name}
        for name, category_id in sorted(
            EXDARK_TO_COCO_CATEGORY.values(),
            key=lambda item: item[1],
        )
    ]

    for annotation_file in sorted(annotations_path.glob("*.xml")):
        root = ElementTree.parse(annotation_file).getroot()
        filename = root.findtext("filename")
        if not filename:
            raise ValueError(f"Missing filename in {annotation_file}")
        image_path = images_path / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Cannot find ExDark image: {image_path}")

        annotations = []
        for object_element in root.findall("object"):
            source_name = object_element.findtext("name")
            if source_name not in EXDARK_TO_COCO_CATEGORY:
                continue
            _, category_id = EXDARK_TO_COCO_CATEGORY[source_name]
            bbox = object_element.find("bndbox")
            if bbox is None:
                raise ValueError(f"Missing bounding box in {annotation_file}")
            xmin = float(bbox.findtext("xmin"))
            ymin = float(bbox.findtext("ymin"))
            xmax = float(bbox.findtext("xmax"))
            ymax = float(bbox.findtext("ymax"))
            annotations.append(
                {
                    "category_id": category_id,
                    "bbox_xyxy": [xmin, ymin, xmax, ymax],
                    "iscrowd": 0,
                }
            )

        if annotations:
            records.append(
                {
                    "image_id": f"exdark:{annotation_file.stem}",
                    "source_image_id": annotation_file.stem,
                    "source_id": annotation_file.stem,
                    "split": "test",
                    "scenario": "real-low-light",
                    "image_path": str(image_path.resolve()),
                    "annotations": annotations,
                    "categories": categories,
                    "source": "ExDark",
                }
            )

    if not records:
        raise ValueError("No supported ExDark annotations were found.")
    if not category_ids:
        raise AssertionError("ExDark category mapping cannot be empty.")
    return records, categories
