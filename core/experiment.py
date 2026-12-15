import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2

from .benchmark import benchmark_pipeline_and_detector
from .config import ExperimentConfig
from .detection import Detection, Detector, GroundTruth, detection_to_dict
from .enhancers import PipelineConfig, build_experiment_pipelines
from .evaluation import EvaluationResult, evaluate_predictions


@dataclass(frozen=True)
class ExperimentRunResult:
    config_id: str
    metrics: EvaluationResult
    preprocessing_median_ms: float
    preprocessing_p95_ms: float
    inference_median_ms: float
    inference_p95_ms: float
    end_to_end_median_ms: float
    end_to_end_p95_ms: float
    stage_timings_ms: tuple[dict[str, float], ...]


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
        denoise_kernel=int(config.pipeline["denoise_kernel"]),
        unsharp_sigma=float(config.pipeline["unsharp_sigma"]),
        unsharp_amount=float(config.pipeline["unsharp_amount"]),
    )
    pipelines = build_experiment_pipelines(pipeline_config)
    benchmark_image = cv2.imread(records[0]["image_path"], cv2.IMREAD_COLOR)
    if benchmark_image is None:
        raise FileNotFoundError(f"Cannot read benchmark image: {records[0]['image_path']}")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "experiment": config.name,
        "configs": {},
        "scenarios": {},
    }

    for config_id, pipeline in pipelines.items():
        detections: list[Detection] = []
        ground_truths: list[GroundTruth] = []
        detections_by_scenario: dict[str, list[Detection]] = {}
        ground_truths_by_scenario: dict[str, list[GroundTruth]] = {}
        for record in records:
            image_bgr = cv2.imread(record["image_path"], cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Cannot read image: {record['image_path']}")

            enhanced = pipeline.apply(image_bgr)

            image_detections = detector.predict(enhanced)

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
        benchmark_result, _ = benchmark_pipeline_and_detector(
            pipeline,
            detector,
            benchmark_image,
            warmup_iterations=config.benchmark.warmup_iterations,
            iterations=config.benchmark.iterations,
        )
        run_result = ExperimentRunResult(
            config_id=config_id,
            metrics=metrics,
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
        )
        results["configs"][config_id] = asdict(run_result)
        results["scenarios"][config_id] = {
            scenario: asdict(
                evaluate_predictions(
                    scenario_detections,
                    ground_truths_by_scenario[scenario],
                    confidence_threshold=config.detector.confidence_threshold,
                )
            )
            for scenario, scenario_detections in detections_by_scenario.items()
        }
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
