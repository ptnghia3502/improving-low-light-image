from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .detection import Detection, Detector
from .enhancers import EnhancementPipeline, StageTiming


@dataclass(frozen=True)
class BenchmarkResult:
    preprocessing_median_ms: float
    preprocessing_p95_ms: float
    inference_median_ms: float
    inference_p95_ms: float
    end_to_end_median_ms: float
    end_to_end_p95_ms: float
    stage_timings_ms: tuple[StageTiming, ...]


def _percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(values, percentile))


def benchmark_pipeline_and_detector(
    pipeline: EnhancementPipeline,
    detector: Detector,
    image_bgr: np.ndarray | Sequence[np.ndarray],
    *,
    warmup_iterations: int,
    iterations: int,
) -> tuple[BenchmarkResult, list[Detection]]:
    if warmup_iterations < 0 or iterations < 1:
        raise ValueError("warmup_iterations must be non-negative and iterations positive.")

    images = [image_bgr] if isinstance(image_bgr, np.ndarray) else list(image_bgr)
    if not images:
        raise ValueError("image_bgr sequence cannot be empty.")

    for i in range(warmup_iterations):
        sample = images[i % len(images)]
        enhanced, _ = pipeline.apply_with_timing(sample)
        detector.predict(enhanced)
    detector.synchronize()

    preprocessing: list[float] = []
    inference: list[float] = []
    end_to_end: list[float] = []
    stage_totals: dict[str, float] = {}
    stage_counts: dict[str, int] = {}
    detections: list[Detection] = []

    for i in range(iterations):
        sample = images[i % len(images)]
        detector.synchronize()
        started = perf_counter()
        enhanced, timings = pipeline.apply_with_timing(sample)
        preprocessing_ms = (perf_counter() - started) * 1000.0

        inference_started = perf_counter()
        detections = detector.predict(enhanced)
        detector.synchronize()
        finished = perf_counter()
        inference_ms = (finished - inference_started) * 1000.0
        end_to_end_ms = (finished - started) * 1000.0

        preprocessing.append(preprocessing_ms)
        inference.append(inference_ms)
        end_to_end.append(end_to_end_ms)
        for timing in timings:
            stage_totals[timing.name] = stage_totals.get(timing.name, 0.0) + timing.milliseconds
            stage_counts[timing.name] = stage_counts.get(timing.name, 0) + 1

    stage_timings = tuple(
        StageTiming(name, total / stage_counts[name])
        for name, total in stage_totals.items()
    )
    return (
        BenchmarkResult(
            preprocessing_median_ms=_percentile(preprocessing, 50),
            preprocessing_p95_ms=_percentile(preprocessing, 95),
            inference_median_ms=_percentile(inference, 50),
            inference_p95_ms=_percentile(inference, 95),
            end_to_end_median_ms=_percentile(end_to_end, 50),
            end_to_end_p95_ms=_percentile(end_to_end, 95),
            stage_timings_ms=stage_timings,
        ),
        detections,
    )
