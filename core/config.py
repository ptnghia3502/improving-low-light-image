import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DetectorConfig:
    model: str
    imgsz: int
    confidence_threshold: float
    nms_iou: float
    device: str
    ap_confidence_threshold: float = 0.001


@dataclass(frozen=True)
class SimulationConfig:
    alphas: tuple[float, ...]
    fixed_sigma_read: float
    photon_scale: float
    seed: int
    combined_scenarios: tuple[dict[str, float | str], ...]


@dataclass(frozen=True)
class SplitConfig:
    train: float
    validation: float
    test: float
    seed: int


@dataclass(frozen=True)
class BenchmarkConfig:
    warmup_iterations: int
    iterations: int
    batch_size: int


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    version: int
    detector: DetectorConfig
    pipeline: dict[str, Any]
    simulation: SimulationConfig
    split: SplitConfig
    benchmark: BenchmarkConfig


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as config_file:
        raw = json.load(config_file)["experiment"]

    detector = raw["detector"]
    simulation = raw["simulation"]
    split = raw["split"]
    benchmark = raw["benchmark"]
    return ExperimentConfig(
        name=raw["name"],
        version=raw["version"],
        detector=DetectorConfig(**detector),
        pipeline=raw["pipeline"],
        simulation=SimulationConfig(
            alphas=tuple(simulation["alphas"]),
            fixed_sigma_read=simulation["fixed_sigma_read"],
            photon_scale=simulation["photon_scale"],
            seed=simulation["seed"],
            combined_scenarios=tuple(simulation["combined_scenarios"]),
        ),
        split=SplitConfig(**split),
        benchmark=BenchmarkConfig(**benchmark),
    )
