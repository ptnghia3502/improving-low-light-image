from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Detection:
    image_id: str
    category_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class GroundTruth:
    image_id: str
    category_id: int
    bbox_xyxy: tuple[float, float, float, float]


class Detector:
    def predict(self, image_bgr: np.ndarray) -> list[Detection]:
        raise NotImplementedError

    def configure_categories(self, categories: list[dict[str, Any]]) -> None:
        return None


class UltralyticsDetector(Detector):
    def __init__(
        self,
        model_path: str,
        *,
        imgsz: int,
        confidence_threshold: float,
        nms_iou: float,
        device: str,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Ultralytics is required for detector experiments. "
                "Install requirements.txt."
            ) from error

        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.confidence_threshold = confidence_threshold
        self.nms_iou = nms_iou
        self.device = device
        self._category_id_by_class_index: dict[int, int] = {}

    def configure_categories(self, categories: list[dict[str, Any]]) -> None:
        category_id_by_name = {
            str(category["name"]): int(category["id"]) for category in categories
        }
        model_names = self.model.names
        if isinstance(model_names, dict):
            named_classes = model_names
        else:
            named_classes = {index: name for index, name in enumerate(model_names)}
        self._category_id_by_class_index = {
            int(class_index): category_id_by_name[str(class_name)]
            for class_index, class_name in named_classes.items()
            if str(class_name) in category_id_by_name
        }

    def predict(self, image_bgr: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=image_bgr,
            imgsz=self.imgsz,
            conf=self.confidence_threshold,
            iou=self.nms_iou,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        category_ids = boxes.cls.cpu().numpy().astype(int)
        return [
            Detection(
                image_id="",
                category_id=self._category_id_by_class_index.get(
                    int(category_id),
                    int(category_id),
                ),
                bbox_xyxy=tuple(float(value) for value in bbox),
                confidence=float(confidence),
            )
            for bbox, confidence, category_id in zip(
                xyxy,
                confidences,
                category_ids,
                strict=True,
            )
        ]


def detection_to_dict(detection: Detection) -> dict[str, Any]:
    return {
        "image_id": detection.image_id,
        "category_id": detection.category_id,
        "bbox_xyxy": list(detection.bbox_xyxy),
        "confidence": detection.confidence,
    }
