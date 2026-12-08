"""Camera sensor realism post-processing (white-balance drift, noise, blur, JPEG)."""

from __future__ import annotations

import cv2
import numpy as np

from syngen.config.schemas import PostProcessConfig
from syngen.environments.lighting import kelvin_to_rgb


def apply_camera_postprocess(
    rgb: np.ndarray,
    cfg: PostProcessConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply realistic retail camera sensor degradations without shifting geometry."""
    if not cfg.enabled:
        return rgb

    img = rgb.astype(np.float32)

    # 1. White-balance drift (critical for white-and-blue boxes under mixed retail lighting)
    if rng.random() < cfg.white_balance_shift_prob:
        delta_k = float(rng.uniform(*cfg.white_balance_kelvin_delta))
        ref = np.array(kelvin_to_rgb(5500.0), dtype=np.float32)
        shifted = np.array(kelvin_to_rgb(5500.0 + delta_k), dtype=np.float32)
        gains = np.clip(shifted / np.maximum(ref, 1e-4), 0.85, 1.15)
        img *= gains[None, None, :]

    # 2. Brightness & contrast jitter
    alpha = float(rng.uniform(*cfg.contrast_jitter))
    beta = float(rng.uniform(*cfg.brightness_jitter))
    img = (img - 127.5) * alpha + 127.5 * beta

    # 3. Mild motion blur (simulating handheld or aisle-mounted camera vibration)
    if rng.random() < cfg.motion_blur_prob:
        k_min, k_max = cfg.motion_blur_kernel_range
        k = int(rng.integers(k_min, k_max + 1))
        if k % 2 == 0:
            k += 1
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)

    # 4. Gaussian sensor noise
    sigma = float(rng.uniform(*cfg.gaussian_noise_sigma_range))
    if sigma > 0.05:
        noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        img += noise

    out = np.clip(img, 0, 255).astype(np.uint8)

    # 5. JPEG compression artifacts
    if rng.random() < cfg.jpeg_compression_prob:
        q = int(rng.integers(cfg.jpeg_quality_range[0], cfg.jpeg_quality_range[1] + 1))
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return out
