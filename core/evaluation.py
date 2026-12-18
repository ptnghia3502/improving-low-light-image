from collections.abc import Mapping
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from .detection import Detection, GroundTruth


IOU_THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.5, 1.0, 0.05))


@dataclass(frozen=True)
class EvaluationResult:
    map_50_95: float
    recall_at_confidence: float
    detections: int
    ground_truths: int


@dataclass(frozen=True)
class BootstrapCI:
    lower: float
    upper: float
    confidence_level: float
    n_resamples: int
    n_groups: int


@dataclass(frozen=True)
class BrightnessCurveSummary:
    surveyed_alphas: tuple[float, ...]
    alpha_min: float
    alpha_max: float
    has_clear_sign_change: bool
    crossover_interval: tuple[float, float] | None
    best_alpha: float
    best_delta_map: float
    note: str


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
    gt_by_image: dict[str, list[tuple[int, GroundTruth]]] = {}
    for index, truth in enumerate(ground_truths):
        gt_by_image.setdefault(truth.image_id, []).append((index, truth))

    true_positives = np.zeros(len(ordered), dtype=np.float32)
    false_positives = np.zeros(len(ordered), dtype=np.float32)

    for detection_index, detection in enumerate(ordered):
        candidates = [
            (index, intersection_over_union(detection.bbox_xyxy, truth.bbox_xyxy))
            for index, truth in gt_by_image.get(detection.image_id, ())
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
    # Average AP only over categories present in ground truth (0-GT false-positive
    # categories must not drag down mAP).
    category_ids = sorted({item.category_id for item in truth_list})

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

    truth_by_image_category: dict[tuple[str, int], list[tuple[int, GroundTruth]]] = {}
    for index, truth in enumerate(truth_list):
        truth_by_image_category.setdefault(
            (truth.image_id, truth.category_id), []
        ).append((index, truth))

    threshold_detections = [
        item for item in detection_list if item.confidence >= confidence_threshold
    ]
    matched_truths: set[int] = set()
    for detection in sorted(
        threshold_detections,
        key=lambda item: item.confidence,
        reverse=True,
    ):
        candidates = [
            (index, intersection_over_union(detection.bbox_xyxy, truth.bbox_xyxy))
            for index, truth in truth_by_image_category.get(
                (detection.image_id, detection.category_id), ()
            )
            if index not in matched_truths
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


def summarize_brightness_curve(
    alpha_to_delta_map: dict[float, float],
    min_abs_threshold: float = 0.005,
) -> BrightnessCurveSummary:
    """Summarize Delta mAP(alpha) without forcing an artificial crossover point.

    Tracks the last significant point (|delta| >= min_abs_threshold) so curves
    crossing zero via a near-zero intermediate point are still detected.
    If no clear sign change occurs, reports the full surveyed [alpha_min, alpha_max].
    """
    if not alpha_to_delta_map:
        raise ValueError("alpha_to_delta_map must be non-empty.")

    sorted_items = sorted(alpha_to_delta_map.items(), key=lambda item: item[0])
    alphas = tuple(float(alpha) for alpha, _ in sorted_items)
    best_alpha, best_delta = max(sorted_items, key=lambda item: item[1])

    crossover: tuple[float, float] | None = None
    last_sig: tuple[float, float] | None = None
    for alpha, delta in sorted_items:
        if abs(delta) < min_abs_threshold:
            continue
        if last_sig is not None and (last_sig[1] * delta < 0):
            crossover = (float(last_sig[0]), float(alpha))
            break
        last_sig = (float(alpha), float(delta))

    if crossover is not None:
        note = (
            f"Delta mAP đổi dấu trong khoảng alpha ∈ [{crossover[0]:.2f}, {crossover[1]:.2f}] "
            f"(đã khảo sát [{alphas[0]:.2f}, {alphas[-1]:.2f}])."
        )
    else:
        note = (
            f"Delta mAP chưa có điểm đổi dấu rõ ràng trên khoảng mức sáng đã khảo sát "
            f"alpha ∈ [{alphas[0]:.2f}, {alphas[-1]:.2f}]; không nội suy gượng ép."
        )

    return BrightnessCurveSummary(
        surveyed_alphas=alphas,
        alpha_min=alphas[0],
        alpha_max=alphas[-1],
        has_clear_sign_change=crossover is not None,
        crossover_interval=crossover,
        best_alpha=float(best_alpha),
        best_delta_map=round(float(best_delta), 6),
        note=note,
    )


def compute_psnr(reference_bgr: np.ndarray, candidate_bgr: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) on uint8 BGR images."""
    if reference_bgr.shape != candidate_bgr.shape:
        raise ValueError("Reference and candidate images must have identical shapes.")
    diff = reference_bgr.astype(np.float64) - candidate_bgr.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def compute_ssim(reference_bgr: np.ndarray, candidate_bgr: np.ndarray) -> float:
    """Compute luminance SSIM (Wang et al., 2004) with 11x11 Gaussian window (sigma=1.5)."""
    if reference_bgr.shape != candidate_bgr.shape:
        raise ValueError("Reference and candidate images must have identical shapes.")
    ref_y = (
        cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
        if reference_bgr.ndim == 3
        else reference_bgr.astype(np.float64)
    )
    cand_y = (
        cv2.cvtColor(candidate_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
        if candidate_bgr.ndim == 3
        else candidate_bgr.astype(np.float64)
    )
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(ref_y, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(cand_y, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = np.maximum(cv2.GaussianBlur(ref_y * ref_y, (11, 11), 1.5) - mu1_sq, 0.0)
    sigma2_sq = np.maximum(cv2.GaussianBlur(cand_y * cand_y, (11, 11), 1.5) - mu2_sq, 0.0)
    sigma12 = cv2.GaussianBlur(ref_y * cand_y, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-12)
    return float(np.mean(ssim_map))


def bootstrap_delta_map_ci(
    baseline_detections: Iterable[Detection],
    candidate_detections: Iterable[Detection],
    ground_truths: Iterable[GroundTruth],
    *,
    group_by_image_id: Mapping[str, str] | None = None,
    confidence_threshold: float = 0.25,
    n_resamples: int = 200,
    confidence_level: float = 0.95,
    seed: int = 2027,
) -> BootstrapCI | None:
    """Paired cluster bootstrap CI for Delta mAP = mAP(candidate) - mAP(baseline).

    Resamples by source_id/scene (via group_by_image_id) so variants generated from
    the same source image stay coupled during resampling.
    """
    if n_resamples < 10:
        raise ValueError("n_resamples must be >= 10.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1).")

    gt_list = list(ground_truths)
    if not gt_list:
        return None

    base_by_img: dict[str, list[Detection]] = {}
    for det in baseline_detections:
        base_by_img.setdefault(det.image_id, []).append(det)

    cand_by_img: dict[str, list[Detection]] = {}
    for det in candidate_detections:
        cand_by_img.setdefault(det.image_id, []).append(det)

    gt_by_img: dict[str, list[GroundTruth]] = {}
    for gt in gt_list:
        gt_by_img.setdefault(gt.image_id, []).append(gt)

    images_by_group: dict[str, list[str]] = {}
    all_image_ids = sorted(set(gt_by_img) | set(base_by_img) | set(cand_by_img))
    for image_id in all_image_ids:
        group_id = group_by_image_id.get(image_id, image_id) if group_by_image_id else image_id
        images_by_group.setdefault(str(group_id), []).append(image_id)

    group_keys = sorted(images_by_group)
    if len(group_keys) < 2:
        return None

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=np.float64)
    n_groups = len(group_keys)

    for draw in range(n_resamples):
        sampled_indices = rng.integers(0, n_groups, size=n_groups)
        s_base: list[Detection] = []
        s_cand: list[Detection] = []
        s_gts: list[GroundTruth] = []
        for slot, g_idx in enumerate(sampled_indices):
            for img_id in images_by_group[group_keys[int(g_idx)]]:
                # Unique synthetic image_id per draw slot preserves multiplicity cleanly.
                tag = f"{slot}:{img_id}"
                for d in base_by_img.get(img_id, ()):
                    s_base.append(Detection(tag, d.category_id, d.bbox_xyxy, d.confidence))
                for d in cand_by_img.get(img_id, ()):
                    s_cand.append(Detection(tag, d.category_id, d.bbox_xyxy, d.confidence))
                for g in gt_by_img.get(img_id, ()):
                    s_gts.append(GroundTruth(tag, g.category_id, g.bbox_xyxy))

        b_map = evaluate_predictions(s_base, s_gts, confidence_threshold=confidence_threshold).map_50_95
        c_map = evaluate_predictions(s_cand, s_gts, confidence_threshold=confidence_threshold).map_50_95
        deltas[draw] = c_map - b_map

    alpha_tail = (1.0 - confidence_level) / 2.0
    lower = float(np.quantile(deltas, alpha_tail))
    upper = float(np.quantile(deltas, 1.0 - alpha_tail))
    return BootstrapCI(
        lower=round(lower, 6),
        upper=round(upper, 6),
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        n_groups=n_groups,
    )
