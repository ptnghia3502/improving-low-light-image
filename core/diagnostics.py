"""2D Fourier amplitude spectrum & frequency-domain diagnostics."""

from __future__ import annotations

import cv2
import numpy as np


def _to_luma_float(image_bgr: np.ndarray, max_side: int | None = None) -> np.ndarray:
    target = image_bgr
    if max_side is not None and max_side > 0:
        h, w = target.shape[:2]
        longest = max(h, w)
        if longest > max_side:
            scale = max_side / float(longest)
            new_w = max(2, int(round(w * scale)))
            new_h = max(2, int(round(h * scale)))
            target = cv2.resize(target, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if target.ndim == 2:
        return target.astype(np.float32) / 255.0
    ycrcb = cv2.cvtColor(target, cv2.COLOR_BGR2YCrCb)
    return ycrcb[:, :, 0].astype(np.float32) / 255.0


def compute_fft2_and_hf_ratio(
    image_bgr: np.ndarray,
    *,
    max_side: int | None = 512,
    apply_hann: bool = True,
    cutoff_ratio: float = 0.25,
    colormap: int | None = cv2.COLORMAP_INFERNO,
) -> tuple[np.ndarray, float]:
    """Compute centered 2D Fourier log-magnitude spectrum AND HF energy ratio in ONE pass."""
    luma = _to_luma_float(image_bgr, max_side=max_side)
    luma = luma - float(np.mean(luma))

    if apply_hann and luma.shape[0] > 1 and luma.shape[1] > 1:
        wy = np.hanning(luma.shape[0]).astype(np.float32)
        wx = np.hanning(luma.shape[1]).astype(np.float32)
        windowed = luma * np.outer(wy, wx)
    else:
        windowed = luma

    spectrum = np.fft.fftshift(np.fft.fft2(windowed))
    abs_spec = np.abs(spectrum).astype(np.float32)
    mag = np.log1p(abs_spec)

    max_val = float(np.max(mag))
    if max_val > 1e-8:
        norm = np.clip((mag / max_val) * 255.0, 0.0, 255.0).round().astype(np.uint8)
    else:
        norm = np.zeros_like(mag, dtype=np.uint8)

    spec_img = cv2.applyColorMap(norm, colormap) if colormap is not None else norm

    power = abs_spec * abs_spec
    total_energy = float(np.sum(power))
    if total_energy <= 1e-12:
        hf_ratio = 0.0
    else:
        h, w = abs_spec.shape
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        dist_norm = np.sqrt(
            ((yy - cy) / max(h / 2.0, 1.0)) ** 2 + ((xx - cx) / max(w / 2.0, 1.0)) ** 2
        )
        hf_ratio = round(float(np.sum(power[dist_norm >= cutoff_ratio])) / total_energy, 4)

    return spec_img, hf_ratio


def compute_fft2_spectrum(
    image_bgr: np.ndarray,
    apply_hann: bool = True,
    colormap: int | None = cv2.COLORMAP_INFERNO,
    max_side: int | None = None,
) -> np.ndarray:
    """Compute centered log(1 + |FFT2(Y - mean(Y))|) normalized to uint8."""
    spec_img, _ = compute_fft2_and_hf_ratio(
        image_bgr,
        max_side=max_side,
        apply_hann=apply_hann,
        colormap=colormap,
    )
    return spec_img


def compute_high_freq_energy_ratio(
    image_bgr: np.ndarray,
    cutoff_ratio: float = 0.25,
    max_side: int | None = None,
) -> float:
    """Fraction of 2D spectral energy outside the central low-frequency disk."""
    _, hf_ratio = compute_fft2_and_hf_ratio(
        image_bgr,
        max_side=max_side,
        apply_hann=False,
        cutoff_ratio=cutoff_ratio,
        colormap=None,
    )
    return hf_ratio
