"""Retail lighting sampler with physically inspired Kelvin color temperatures."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from syngen.config.schemas import EnvironmentPresetConfig, LightingRandomizationConfig


@dataclass
class LightSource:
    position: Tuple[float, float, float]
    direction: Tuple[float, float, float]
    color_rgb: Tuple[float, float, float]
    intensity: float
    kind: str  # "area_overhead", "strip_undershelf", "fill"


@dataclass
class SceneLighting:
    kelvin: float
    ambient_rgb: Tuple[float, float, float]
    ambient_strength: float
    lights: List[LightSource]
    hdri_path: Optional[str] = None


def kelvin_to_rgb(kelvin: float) -> Tuple[float, float, float]:
    """Convert color temperature in Kelvin (1000K-12000K) to normalized linear RGB."""
    temp = max(1000.0, min(12000.0, float(kelvin))) / 100.0
    if temp <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(max(temp, 1.0)) - 161.1195681661
        b = 0.0 if temp <= 19.0 else 138.5177312231 * math.log(temp - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((temp - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((temp - 60.0) ** -0.0755148492)
        b = 255.0
    return (
        max(0.0, min(1.0, r / 255.0)),
        max(0.0, min(1.0, g / 255.0)),
        max(0.0, min(1.0, b / 255.0)),
    )


def sample_scene_lighting(
    env_preset: EnvironmentPresetConfig,
    lighting_cfg: LightingRandomizationConfig,
    tier_heights: List[float],
    rng: np.random.Generator,
) -> SceneLighting:
    """Sample overhead, under-shelf, and ambient lighting for a shelf scene."""
    ov = env_preset.lighting_override
    k_range = ov.color_temp_kelvin_range if (ov and ov.color_temp_kelvin_range) else lighting_cfg.color_temp_kelvin_range
    i_range = ov.overhead_intensity_range if (ov and ov.overhead_intensity_range) else lighting_cfg.overhead_intensity_range
    strip_prob = ov.under_shelf_strip_prob if (ov and ov.under_shelf_strip_prob is not None) else lighting_cfg.under_shelf_strip_prob

    kelvin = float(rng.uniform(k_range[0], k_range[1]))
    base_rgb = kelvin_to_rgb(kelvin)
    overhead_intensity = float(rng.uniform(i_range[0], i_range[1]))
    ambient_strength = float(rng.uniform(*lighting_cfg.ambient_strength_range))

    top_z = max(tier_heights) + env_preset.shelf.tier_spacing_m + 0.65
    lights: List[LightSource] = [
        # Main overhead aisle fluorescent / LED panel
        LightSource(
            position=(float(rng.uniform(-0.35, 0.35)), float(rng.uniform(0.35, 0.85)), top_z),
            direction=(0.0, -0.35, -0.94),
            color_rgb=base_rgb,
            intensity=overhead_intensity,
            kind="area_overhead",
        ),
        # Soft side fill representing adjacent aisle bounce light
        LightSource(
            position=(float(rng.choice([-1.2, 1.2])), 0.9, float(np.mean(tier_heights)) + 0.2),
            direction=(0.0, -0.8, -0.3),
            color_rgb=kelvin_to_rgb(kelvin + float(rng.uniform(-400, 400))),
            intensity=overhead_intensity * 0.35,
            kind="fill",
        ),
    ]

    # Optional under-shelf LED strip lighting directly above each tier
    if rng.random() < strip_prob:
        strip_intensity = float(rng.uniform(*lighting_cfg.under_shelf_intensity_range))
        strip_rgb = kelvin_to_rgb(kelvin + float(rng.uniform(-250, 350)))
        for tz in tier_heights:
            lights.append(
                LightSource(
                    position=(0.0, env_preset.shelf.depth_m * 0.32, tz + env_preset.shelf.tier_spacing_m - 0.03),
                    direction=(0.0, -0.15, -0.98),
                    color_rgb=strip_rgb,
                    intensity=strip_intensity,
                    kind="strip_undershelf",
                )
            )

    # Optional HDRI selection for BlenderProc
    hdri_path: Optional[str] = None
    if lighting_cfg.hdri_dir:
        hdir = Path(lighting_cfg.hdri_dir)
        if hdir.is_dir():
            hdris = sorted(list(hdir.glob("*.hdr")) + list(hdir.glob("*.exr")))
            if hdris:
                hdri_path = str(hdris[int(rng.integers(0, len(hdris)))])

    return SceneLighting(
        kelvin=kelvin,
        ambient_rgb=base_rgb,
        ambient_strength=ambient_strength,
        lights=lights,
        hdri_path=hdri_path,
    )
