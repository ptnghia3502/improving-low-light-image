import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .benchmark import benchmark_pipeline_and_detector
from .config import ExperimentConfig
from .detection import Detection, Detector, GroundTruth, detection_to_dict
from .enhancers import PipelineConfig, build_experiment_pipelines
from .evaluation import (
    EvaluationResult,
    bootstrap_delta_map_ci,
    compute_psnr,
    compute_ssim,
    evaluate_predictions,
    summarize_brightness_curve,
)


@dataclass(frozen=True)
class ExperimentRunResult:
    config_id: str
    metrics: EvaluationResult
    delta_map_50_95: float
    preprocessing_median_ms: float
    preprocessing_p95_ms: float
    inference_median_ms: float
    inference_p95_ms: float
    end_to_end_median_ms: float
    end_to_end_p95_ms: float
    stage_timings_ms: tuple[dict[str, float], ...]
    delta_map_ci_95: dict[str, Any] | None = None
    mean_psnr_db: float | None = None
    mean_ssim: float | None = None


_ALPHA_RE = re.compile(r"^(?:alpha[=_]?|A_)?(\d+(?:\.\d+)?)$", re.IGNORECASE)


def _parse_alpha_scenario(scenario: str) -> float | None:
    match = _ALPHA_RE.match(scenario.strip())
    if not match:
        return None
    val = float(match.group(1))
    return val if 0.0 < val <= 1.0 else None


def _read_manifest(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as manifest_file:
        return [json.loads(line) for line in manifest_file if line.strip()]


def _ground_truths(record: dict[str, Any]) -> list[GroundTruth]:
    image_id = str(record["image_id"])
    return [
        GroundTruth(
            image_id=image_id,
            category_id=int(annotation["category_id"]),
            bbox_xyxy=tuple(float(value) for value in annotation["bbox_xyxy"]),
        )
        for annotation in record["annotations"]
    ]


def run_experiment(
    config: ExperimentConfig,
    manifest_path: str | Path,
    detector: Detector,
    output_dir: str | Path,
    *,
    splits: set[str] | None = None,
    bootstrap_resamples: int = 200,
) -> dict[str, Any]:
    records = _read_manifest(manifest_path)
    if splits is not None:
        records = [record for record in records if record["split"] in splits]
    if not records:
        raise ValueError("Manifest is empty.")
    detector.configure_categories(records[0].get("categories", []))

    pipeline_config = PipelineConfig(
        id=config.name,
        gamma=float(config.pipeline["gamma"]),
        clahe_clip_limit=float(config.pipeline["clahe_clip_limit"]),
        clahe_tile_grid=tuple(config.pipeline["clahe_tile_grid"]),
        denoise_method=str(config.pipeline.get("denoise_method", "median")),
        denoise_kernel=int(config.pipeline["denoise_kernel"]),
        bilateral_diameter=int(config.pipeline.get("bilateral_diameter", 7)),
        bilateral_sigma_color=float(config.pipeline.get("bilateral_sigma_color", 35.0)),
        bilateral_sigma_space=float(config.pipeline.get("bilateral_sigma_space", 35.0)),
        wiener_noise_var=config.pipeline.get("wiener_noise_var"),
        unsharp_sigma=float(config.pipeline["unsharp_sigma"]),
        unsharp_amount=float(config.pipeline["unsharp_amount"]),
    )
    pipelines = build_experiment_pipelines(pipeline_config)

    benchmark_images: list[np.ndarray] = []
    for record in records[:10]:
        img = cv2.imread(record["image_path"], cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot read benchmark image: {record['image_path']}")
        benchmark_images.append(img)

    group_by_image_id: dict[str, str] = {
        str(record["image_id"]): str(record.get("source_id", record["image_id"]))
        for record in records
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "experiment": config.name,
        "configs": {},
        "scenarios": {},
        "brightness_summary": {},
    }

    b0_map: float | None = None
    b0_detections: list[Detection] | None = None
    b0_scenario_maps: dict[str, float] = {}

    for config_id, pipeline in pipelines.items():
        detections: list[Detection] = []
        ground_truths: list[GroundTruth] = []
        detections_by_scenario: dict[str, list[Detection]] = {}
        ground_truths_by_scenario: dict[str, list[GroundTruth]] = {}
        psnr_values: list[float] = []
        ssim_values: list[float] = []
        for record in records:
            image_bgr = cv2.imread(record["image_path"], cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Cannot read image: {record['image_path']}")

            enhanced = pipeline.apply(image_bgr)
            ref_path = record.get("reference_image_path")
            if ref_path and Path(ref_path).is_file():
                ref_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
                if ref_bgr is not None and ref_bgr.shape == enhanced.shape:
                    psnr_val = compute_psnr(ref_bgr, enhanced)
                    if np.isfinite(psnr_val):
                        psnr_values.append(psnr_val)
                    ssim_values.append(compute_ssim(ref_bgr, enhanced))

            image_detections = detector.predict(
                enhanced,
                conf_override=config.detector.ap_confidence_threshold,
            )

            image_id = str(record["image_id"])
            for detection in image_detections:
                detections.append(
                    Detection(
                        image_id=image_id,
                        category_id=detection.category_id,
                        bbox_xyxy=detection.bbox_xyxy,
                        confidence=detection.confidence,
                    )
                )
            image_ground_truths = _ground_truths(record)
            ground_truths.extend(image_ground_truths)
            scenario = str(record.get("scenario", "default"))
            detections_by_scenario.setdefault(scenario, []).extend(
                Detection(
                    image_id=image_id,
                    category_id=detection.category_id,
                    bbox_xyxy=detection.bbox_xyxy,
                    confidence=detection.confidence,
                )
                for detection in image_detections
            )
            ground_truths_by_scenario.setdefault(scenario, []).extend(
                image_ground_truths
            )

        metrics = evaluate_predictions(
            detections,
            ground_truths,
            confidence_threshold=config.detector.confidence_threshold,
        )
        if b0_map is None:
            b0_map = metrics.map_50_95
            b0_detections = list(detections)
        delta_map = round(metrics.map_50_95 - b0_map, 6)

        ci_dict: dict[str, Any] | None = None
        if config_id != "B0" and b0_detections is not None and bootstrap_resamples >= 10:
            ci = bootstrap_delta_map_ci(
                b0_detections,
                detections,
                ground_truths,
                group_by_image_id=group_by_image_id,
                confidence_threshold=config.detector.confidence_threshold,
                n_resamples=bootstrap_resamples,
                seed=config.split.seed,
            )
            if ci is not None:
                ci_dict = asdict(ci)

        mean_psnr = round(float(np.mean(psnr_values)), 4) if psnr_values else None
        mean_ssim = round(float(np.mean(ssim_values)), 4) if ssim_values else None

        benchmark_result, _ = benchmark_pipeline_and_detector(
            pipeline,
            detector,
            benchmark_images,
            warmup_iterations=config.benchmark.warmup_iterations,
            iterations=config.benchmark.iterations,
        )
        run_result = ExperimentRunResult(
            config_id=config_id,
            metrics=metrics,
            delta_map_50_95=delta_map,
            preprocessing_median_ms=benchmark_result.preprocessing_median_ms,
            preprocessing_p95_ms=benchmark_result.preprocessing_p95_ms,
            inference_median_ms=benchmark_result.inference_median_ms,
            inference_p95_ms=benchmark_result.inference_p95_ms,
            end_to_end_median_ms=benchmark_result.end_to_end_median_ms,
            end_to_end_p95_ms=benchmark_result.end_to_end_p95_ms,
            stage_timings_ms=tuple(
                {"name": timing.name, "milliseconds": timing.milliseconds}
                for timing in benchmark_result.stage_timings_ms
            ),
            delta_map_ci_95=ci_dict,
            mean_psnr_db=mean_psnr,
            mean_ssim=mean_ssim,
        )
        results["configs"][config_id] = asdict(run_result)

        scenario_entries: dict[str, dict[str, Any]] = {}
        alpha_to_delta: dict[float, float] = {}
        for scenario, gt_list in ground_truths_by_scenario.items():
            sc_metrics = evaluate_predictions(
                detections_by_scenario.get(scenario, []),
                gt_list,
                confidence_threshold=config.detector.confidence_threshold,
            )
            if config_id == "B0" or scenario not in b0_scenario_maps:
                b0_scenario_maps[scenario] = sc_metrics.map_50_95
            sc_delta = round(sc_metrics.map_50_95 - b0_scenario_maps[scenario], 6)
            sc_dict = asdict(sc_metrics)
            sc_dict["delta_map_50_95"] = sc_delta
            scenario_entries[scenario] = sc_dict

            parsed_alpha = _parse_alpha_scenario(scenario)
            if parsed_alpha is not None:
                alpha_to_delta[parsed_alpha] = sc_delta

        results["scenarios"][config_id] = scenario_entries
        if len(alpha_to_delta) >= 2:
            results["brightness_summary"][config_id] = asdict(
                summarize_brightness_curve(alpha_to_delta)
            )

        with (output_path / f"predictions-{config_id}.jsonl").open(
            "w",
            encoding="utf-8",
        ) as prediction_file:
            for detection in detections:
                prediction_file.write(
                    json.dumps(detection_to_dict(detection), ensure_ascii=False) + "\n"
                )

    with (output_path / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(results, metrics_file, ensure_ascii=False, indent=2)
    return results
