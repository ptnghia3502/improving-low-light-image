from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class SimulationMetadata:
    alpha: float
    sigma_read: float
    photon_scale: float
    seed: int
    illumination_mean: float
    illumination_min: float
    illumination_max: float


def srgb_to_linear(image_srgb: np.ndarray) -> np.ndarray:
    normalized = image_srgb.astype(np.float32) / 255.0
    linear = np.where(
        normalized <= 0.04045,
        normalized / 12.92,
        np.power((normalized + 0.055) / 1.055, 2.4),
    )
    return linear.astype(np.float32)


def linear_to_srgb(image_linear: np.ndarray) -> np.ndarray:
    clipped = np.clip(image_linear, 0.0, 1.0)
    encoded = np.where(
        clipped <= 0.0031308,
        12.92 * clipped,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    )
    return np.clip(encoded * 255.0, 0.0, 255.0).astype(np.uint8)


def create_illumination_field(
    height: int,
    width: int,
    *,
    light_count: int = 5,
    seed: int = 2027,
) -> np.ndarray:
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")
    if light_count < 1:
        raise ValueError("light_count must be at least 1.")

    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    field = np.zeros((height, width), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for index in range(light_count):
        center_x = rng.uniform(0.1, 0.9) * width
        center_y = rng.uniform(0.1, 0.9) * height
        sigma_x = rng.uniform(0.12, 0.28) * width
        sigma_y = rng.uniform(0.12, 0.28) * height
        strength = rng.uniform(0.18, 0.38)
        field += strength * np.exp(
            -(
                ((x - center_x) / sigma_x) ** 2
                + ((y - center_y) / sigma_y) ** 2
            )
            / 2.0
        )

    depth_falloff = np.linspace(1.0, 0.38, height, dtype=np.float32)[:, None]
    field += depth_falloff
    field = np.clip(field, 0.38, 1.0)
    field = field / float(field.mean())
    return field.astype(np.float32)


def simulate_low_light(
    image_bgr: np.ndarray,
    *,
    alpha: float,
    sigma_read: float,
    photon_scale: float,
    seed: int,
    illumination_field: np.ndarray | None = None,
) -> tuple[np.ndarray, SimulationMetadata]:
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image with three channels.")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in the interval (0, 1].")
    if sigma_read < 0:
        raise ValueError("sigma_read cannot be negative.")
    if photon_scale <= 0:
        raise ValueError("photon_scale must be greater than 0.")

    height, width = image_bgr.shape[:2]
    if illumination_field is None:
        illumination_field = create_illumination_field(height, width, seed=seed)
    if illumination_field.shape != (height, width):
        raise ValueError("illumination_field dimensions must match the image.")

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    linear_rgb = srgb_to_linear(rgb)
    signal = linear_rgb * (alpha * illumination_field[:, :, None])

    rng = np.random.default_rng(seed)
    poisson_samples = rng.poisson(np.clip(signal * photon_scale, 0.0, None))
    observed = poisson_samples.astype(np.float32) / photon_scale
    observed += rng.normal(0.0, sigma_read, observed.shape).astype(np.float32)
    observed = np.clip(observed, 0.0, 1.0)

    dark_rgb = linear_to_srgb(observed)
    dark_bgr = cv2.cvtColor(dark_rgb, cv2.COLOR_RGB2BGR)
    metadata = SimulationMetadata(
        alpha=alpha,
        sigma_read=sigma_read,
        photon_scale=photon_scale,
        seed=seed,
        illumination_mean=float(illumination_field.mean()),
        illumination_min=float(illumination_field.min()),
        illumination_max=float(illumination_field.max()),
    )
    return dark_bgr, metadata


def metadata_to_dict(metadata: SimulationMetadata) -> dict[str, Any]:
    return {
        "alpha": metadata.alpha,
        "sigma_read": metadata.sigma_read,
        "photon_scale": metadata.photon_scale,
        "seed": metadata.seed,
        "illumination_mean": metadata.illumination_mean,
        "illumination_min": metadata.illumination_min,
        "illumination_max": metadata.illumination_max,
    }
