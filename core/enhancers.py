from collections.abc import Sequence
from typing import Protocol

import cv2
import numpy as np


class Enhancer(Protocol):
    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        ...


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
    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(
            image_bgr,
            d=7,
            sigmaColor=35,
            sigmaSpace=35,
        )


class UnsharpMaskEnhancer:
    def apply(
        self,
        image_bgr: np.ndarray,
        sigma: float = 1.0,
        amount: float = 0.5,
    ) -> np.ndarray:
        blurred = cv2.GaussianBlur(
            image_bgr,
            ksize=(0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
        )
        image = image_bgr.astype(np.float32)
        sharpened = image + amount * (image - blurred.astype(np.float32))
        return np.clip(sharpened, 0, 255).astype(np.uint8)


class EnhancementPipeline:
    def __init__(self, stages: Sequence[Enhancer]):
        self.stages = stages

    def apply(self, image_bgr: np.ndarray) -> np.ndarray:
        result = image_bgr.copy()
        for stage in self.stages:
            result = stage.apply(result)
        return result


class ImageProcessor:
    MODES = (
        {"id": "gamma", "label": "Làm sáng (Gamma)"},
        {"id": "clahe", "label": "Tăng tương phản cục bộ (CLAHE)"},
        {"id": "gamma_clahe", "label": "Làm sáng + tăng tương phản"},
        {"id": "full", "label": "Toàn bộ pipeline (khử nhiễu + làm nét)"},
    )

    def __init__(self):
        gamma = GammaEnhancer()
        clahe = ClaheEnhancer()
        self._enhancers: dict[str, Enhancer] = {
            "gamma": gamma,
            "clahe": clahe,
            "gamma_clahe": EnhancementPipeline((gamma, clahe)),
            "full": EnhancementPipeline(
                (
                    gamma,
                    clahe,
                    BilateralDenoiser(),
                    UnsharpMaskEnhancer(),
                )
            ),
        }

    def enhance(self, image_bgr: np.ndarray, mode: str) -> np.ndarray:
        enhancer = self._enhancers.get(mode)
        if enhancer is None:
            raise ValueError("Chế độ xử lý không hợp lệ.")
        return enhancer.apply(image_bgr)
