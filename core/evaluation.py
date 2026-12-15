from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .detection import Detection, GroundTruth


IOU_THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.5, 1.0, 0.05))


@dataclass(frozen=True)
class EvaluationResult:
    map_50_95: float
    recall_at_confidence: float
    detections: int
    ground_truths: int


def intersection_over_union(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    denominator = first_area + second_area - intersection
    return intersection / denominator if denominator > 0 else 0.0


def _average_precision(
    detections: list[Detection],
    ground_truths: list[GroundTruth],
    iou_threshold: float,
) -> float:
    if not ground_truths:
        return 0.0

    ordered = sorted(detections, key=lambda item: item.confidence, reverse=True)
    matched = [False] * len(ground_truths)
    true_positives = np.zeros(len(ordered), dtype=np.float32)
    false_positives = np.zeros(len(ordered), dtype=np.float32)

    for detection_index, detection in enumerate(ordered):
        candidates = [
            (index, intersection_over_union(detection.bbox_xyxy, truth.bbox_xyxy))
            for index, truth in enumerate(ground_truths)
            if not matched[index]
        ]
        if candidates:
            truth_index, best_iou = max(candidates, key=lambda item: item[1])
            if best_iou >= iou_threshold:
                matched[truth_index] = True
                true_positives[detection_index] = 1.0
                continue
        false_positives[detection_index] = 1.0

    cumulative_true = np.cumsum(true_positives)
    cumulative_false = np.cumsum(false_positives)
    precision = cumulative_true / np.maximum(cumulative_true + cumulative_false, 1e-12)
    recall = cumulative_true / len(ground_truths)

    recall_levels = np.linspace(0.0, 1.0, 101)
    interpolated = [
        float(np.max(precision[recall >= level], initial=0.0))
        for level in recall_levels
    ]
    return float(np.mean(interpolated))


def evaluate_predictions(
    detections: Iterable[Detection],
    ground_truths: Iterable[GroundTruth],
    *,
    confidence_threshold: float,
) -> EvaluationResult:
    detection_list = list(detections)
    truth_list = list(ground_truths)
    category_ids = sorted(
        {
            item.category_id
            for item in [*detection_list, *truth_list]
        }
    )

    average_precisions = []
    for category_id in category_ids:
        category_detections = [
            item for item in detection_list if item.category_id == category_id
        ]
        category_truths = [
            item for item in truth_list if item.category_id == category_id
        ]
        for iou_threshold in IOU_THRESHOLDS:
            average_precisions.append(
                _average_precision(
                    category_detections,
                    category_truths,
                    iou_threshold,
                )
            )

    threshold_detections = [
        item for item in detection_list if item.confidence >= confidence_threshold
    ]
    matched_truths = set()
    for detection in sorted(
        threshold_detections,
        key=lambda item: item.confidence,
        reverse=True,
    ):
        candidates = [
            (index, intersection_over_union(detection.bbox_xyxy, truth.bbox_xyxy))
            for index, truth in enumerate(truth_list)
            if index not in matched_truths
            and truth.category_id == detection.category_id
        ]
        if candidates:
            truth_index, best_iou = max(candidates, key=lambda item: item[1])
            if best_iou >= 0.5:
                matched_truths.add(truth_index)

    recall = len(matched_truths) / len(truth_list) if truth_list else 0.0
    return EvaluationResult(
        map_50_95=float(np.mean(average_precisions)) if average_precisions else 0.0,
        recall_at_confidence=recall,
        detections=len(detection_list),
        ground_truths=len(truth_list),
    )
