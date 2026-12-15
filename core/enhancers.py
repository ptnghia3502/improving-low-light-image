from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import cv2
import numpy as np


class Enhancer(Protocol):
    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        ...


@dataclass(frozen=True)
class PipelineConfig:
    id: str
    gamma: float = 0.6
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    denoise_kernel: int = 3
    unsharp_sigma: float = 1.0
    unsharp_amount: float = 0.5


@dataclass(frozen=True)
class StageTiming:
    name: str
    milliseconds: float


class GammaEnhancer:
    def __init__(self, gamma: float = 0.6):
        if gamma <= 0:
            raise ValueError("Gamma must be greater than 0.")
        self.gamma = gamma

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        y_channel, cr_channel, cb_channel = cv2.split(ycrcb)

        normalized_y = y_channel.astype(np.float32) / 255.0
        corrected_y = np.power(normalized_y, self.gamma)
        corrected_y = np.clip(corrected_y * 255.0, 0, 255).astype(np.uint8)

        result = cv2.merge((corrected_y, cr_channel, cb_channel))
        return cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)


class ClaheEnhancer:
    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid: tuple[int, int] = (8, 8),
    ):
        self.clip_limit = clip_limit
        self.tile_grid = tile_grid

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        y_channel, cr_channel, cb_channel = cv2.split(ycrcb)

        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid,
        )
        enhanced_y = clahe.apply(y_channel)

        result = cv2.merge((enhanced_y, cr_channel, cb_channel))
        return cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)


class BilateralDenoiser:
    def __init__(
        self,
        diameter: int = 7,
        sigma_color: float = 35.0,
        sigma_space: float = 35.0,
    ):
        if diameter <= 0:
            raise ValueError("Denoiser diameter must be greater than 0.")
        self.diameter = diameter
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(
            image_bgr,
            d=self.diameter,
            sigmaColor=self.sigma_color,
            sigmaSpace=self.sigma_space,
        )


class MedianDenoiser:
    def __init__(self, kernel_size: int = 3):
        if kernel_size <= 1 or kernel_size % 2 == 0:
            raise ValueError("Median kernel size must be an odd integer greater than 1.")
        self.kernel_size = kernel_size

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        return cv2.medianBlur(image_bgr, self.kernel_size)


class UnsharpMaskEnhancer:
    def __init__(self, sigma: float = 1.0, amount: float = 0.5):
        if sigma <= 0:
            raise ValueError("Unsharp sigma must be greater than 0.")
        if amount < 0:
            raise ValueError("Unsharp amount cannot be negative.")
        self.sigma = sigma
        self.amount = amount

    def apply(
        self,
        image_bgr: np.ndarray,
    ) -> np.ndarray:
        blurred = cv2.GaussianBlur(
            image_bgr,
            ksize=(0, 0),
            sigmaX=self.sigma,
            sigmaY=self.sigma,
        )
        image = image_bgr.astype(np.float32)
        sharpened = image + self.amount * (image - blurred.astype(np.float32))
        return np.clip(sharpened, 0, 255).astype(np.uint8)


class EnhancementPipeline:
    def __init__(self, stages: Sequence[tuple[str, Enhancer]]):
        self.stages = stages

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        result = image_bgr.copy()
        for _, stage in self.stages:
            result = stage.apply(result)
        return result

    def apply_with_timing(
        self,
        image_bgr: np.ndarray,
    ) -> tuple[np.ndarray, list[StageTiming]]:
        result = image_bgr.copy()
        timings = []
        for name, stage in self.stages:
            started = perf_counter()
            result = stage.apply(result)
            timings.append(StageTiming(name, (perf_counter() - started) * 1000.0))
        return result, timings

    def apply_with_stage_outputs(
        self,
        image_bgr: np.ndarray,
    ) -> tuple[np.ndarray, list[tuple[str, np.ndarray]], list[StageTiming]]:
        result = image_bgr.copy()
        outputs = [("B0", result.copy())]
        timings = []
        for name, stage in self.stages:
            started = perf_counter()
            result = stage.apply(result)
            timings.append(StageTiming(name, (perf_counter() - started) * 1000.0))
            outputs.append((name, result.copy()))
        return result, outputs, timings


def build_pipeline(config: PipelineConfig, include_denoise: bool, include_unsharp: bool) -> EnhancementPipeline:
    stages: list[tuple[str, Enhancer]] = [
        ("gamma", GammaEnhancer(config.gamma)),
        (
            "clahe_y",
            ClaheEnhancer(config.clahe_clip_limit, config.clahe_tile_grid),
        ),
    ]
    if include_denoise:
        stages.append(("median_denoise", MedianDenoiser(config.denoise_kernel)))
    if include_unsharp:
        stages.append(
            (
                "unsharp_mask",
                UnsharpMaskEnhancer(config.unsharp_sigma, config.unsharp_amount),
            )
        )
    return EnhancementPipeline(stages)


def build_experiment_pipelines(
    config: PipelineConfig,
) -> dict[str, EnhancementPipeline]:
    return {
        "B0": EnhancementPipeline(()),
        "B1": build_pipeline(config, include_denoise=False, include_unsharp=False),
        "B2": build_pipeline(config, include_denoise=True, include_unsharp=False),
        "B3": build_pipeline(config, include_denoise=True, include_unsharp=True),
    }


class ImageProcessor:
    MODES = (
        {"id": "gamma", "label": "Làm sáng (Gamma)"},
        {"id": "clahe", "label": "Tăng tương phản cục bộ (CLAHE)"},
        {"id": "gamma_clahe", "label": "Làm sáng + tăng tương phản"},
        {"id": "full", "label": "B3: Gamma + CLAHE + khử nhiễu + làm nét"},
    )

    def __init__(self):
        config = PipelineConfig(id="demo")
        gamma = GammaEnhancer(config.gamma)
        clahe = ClaheEnhancer(config.clahe_clip_limit, config.clahe_tile_grid)
        self._enhancers: dict[str, Enhancer] = {
            "gamma": gamma,
            "clahe": clahe,
            "gamma_clahe": EnhancementPipeline((("gamma", gamma), ("clahe_y", clahe))),
            "full": build_pipeline(config, include_denoise=True, include_unsharp=True),
        }

    def enhance(self, image_bgr: np.ndarray, mode: str) -> np.ndarray:
        enhancer = self._enhancers.get(mode)
        if enhancer is None:
            raise ValueError("Chế độ xử lý không hợp lệ.")
        return enhancer.apply(image_bgr)
