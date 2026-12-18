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
    id: str = "default"
    gamma: float = 0.6
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    denoise_method: str = "median"
    denoise_kernel: int = 3
    bilateral_diameter: int = 7
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 35.0
    wiener_noise_var: float | None = None
    unsharp_sigma: float = 1.0
    unsharp_amount: float = 0.5

    def __post_init__(self) -> None:
        if self.denoise_method not in ("median", "bilateral", "wiener"):
            raise ValueError(
                f"denoise_method must be median, bilateral, or wiener; got {self.denoise_method}"
            )
        if self.wiener_noise_var is not None and self.wiener_noise_var < 0.0:
            raise ValueError("wiener_noise_var must be >= 0 or None.")


@dataclass(frozen=True)
class StageTiming:
    name: str
    milliseconds: float


def _build_gamma_lut(gamma: float) -> np.ndarray:
    """Precompute 256-entry uint8 LUT for s = r^gamma on normalized [0, 1]."""
    normalized = np.arange(256, dtype=np.float32) / 255.0
    corrected = np.clip(np.power(normalized, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
    return corrected


class GammaEnhancer:
    def __init__(self, gamma: float = 0.6):
        if gamma <= 0:
            raise ValueError("Gamma must be greater than 0.")
        self.gamma = gamma
        self._lut = _build_gamma_lut(gamma)

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.LUT(ycrcb[:, :, 0], self._lut)
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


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
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid,
        )
        ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


class GammaClaheYEnhancer:
    """Fused B1 stage: Gamma (LUT) + CLAHE on Y channel in a single BGR<->YCrCb pass."""

    def __init__(
        self,
        gamma: float = 0.6,
        clip_limit: float = 2.0,
        tile_grid: tuple[int, int] = (8, 8),
    ):
        if gamma <= 0:
            raise ValueError("Gamma must be greater than 0.")
        self.gamma = gamma
        self.clip_limit = clip_limit
        self.tile_grid = tile_grid
        self._lut = _build_gamma_lut(gamma)

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        y_gamma = cv2.LUT(ycrcb[:, :, 0], self._lut)
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid,
        )
        ycrcb[:, :, 0] = clahe.apply(y_gamma)
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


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


class WienerDenoiser:
    """Local-statistics adaptive Wiener filter in normalized float32 intensity."""

    def __init__(self, kernel_size: int = 5, noise_var: float | None = None):
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("Wiener kernel size must be an odd integer >= 3.")
        if noise_var is not None and noise_var < 0.0:
            raise ValueError("Wiener noise_var must be >= 0 or None.")
        self.kernel_size = kernel_size
        self.noise_var = noise_var

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        img = image_bgr.astype(np.float32) / 255.0
        k = (self.kernel_size, self.kernel_size)
        local_mean = cv2.blur(img, k)
        local_sq_mean = cv2.blur(img * img, k)
        local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)

        if self.noise_var is None:
            est_noise = np.mean(local_var, axis=(0, 1), keepdims=True)
        else:
            est_noise = np.float32(self.noise_var)

        eps = np.float32(1e-8)
        gain = np.maximum(local_var - est_noise, 0.0) / np.maximum(local_var, est_noise + eps)
        out = local_mean + gain * (img - local_mean)
        return np.clip(out * 255.0, 0.0, 255.0).round().astype(np.uint8)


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
        if self.amount == 0:
            return image_bgr.copy()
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


def _build_denoiser(config: PipelineConfig) -> tuple[str, Enhancer]:
    if config.denoise_method == "median":
        return ("median_denoise", MedianDenoiser(config.denoise_kernel))
    if config.denoise_method == "bilateral":
        return (
            "bilateral_denoise",
            BilateralDenoiser(
                diameter=config.bilateral_diameter,
                sigma_color=config.bilateral_sigma_color,
                sigma_space=config.bilateral_sigma_space,
            ),
        )
    if config.denoise_method == "wiener":
        return (
            "wiener_denoise",
            WienerDenoiser(
                kernel_size=config.denoise_kernel,
                noise_var=config.wiener_noise_var,
            ),
        )
    raise ValueError(f"Unsupported denoise_method: {config.denoise_method}")


def build_pipeline(
    config: PipelineConfig,
    include_denoise: bool,
    include_unsharp: bool,
) -> EnhancementPipeline:
    stages: list[tuple[str, Enhancer]] = [
        (
            "gamma_clahe_y",
            GammaClaheYEnhancer(
                gamma=config.gamma,
                clip_limit=config.clahe_clip_limit,
                tile_grid=config.clahe_tile_grid,
            ),
        ),
    ]
    if include_denoise:
        stages.append(_build_denoiser(config))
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


def run_experiment_pipelines_sequential(
    image_bgr: np.ndarray,
    config: PipelineConfig,
) -> dict[str, tuple[np.ndarray, float, list[StageTiming]]]:
    """Run B0 -> B1 -> B2 -> B3 sequentially once, reusing intermediate results."""
    b1_stage = GammaClaheYEnhancer(
        gamma=config.gamma,
        clip_limit=config.clahe_clip_limit,
        tile_grid=config.clahe_tile_grid,
    )
    denoise_name, denoise_stage = _build_denoiser(config)
    unsharp_stage = UnsharpMaskEnhancer(config.unsharp_sigma, config.unsharp_amount)

    b0_img = image_bgr.copy()

    t0 = perf_counter()
    b1_img = b1_stage.apply(b0_img)
    b1_ms = (perf_counter() - t0) * 1000.0
    b1_timings = [StageTiming("gamma_clahe_y", b1_ms)]

    t1 = perf_counter()
    b2_img = denoise_stage.apply(b1_img)
    denoise_ms = (perf_counter() - t1) * 1000.0
    b2_timings = [*b1_timings, StageTiming(denoise_name, denoise_ms)]

    t2 = perf_counter()
    b3_img = unsharp_stage.apply(b2_img)
    unsharp_ms = (perf_counter() - t2) * 1000.0
    b3_timings = [*b2_timings, StageTiming("unsharp_mask", unsharp_ms)]

    return {
        "B0": (b0_img, 0.0, []),
        "B1": (b1_img, b1_ms, b1_timings),
        "B2": (b2_img, b1_ms + denoise_ms, b2_timings),
        "B3": (b3_img, b1_ms + denoise_ms + unsharp_ms, b3_timings),
    }
