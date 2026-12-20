"""Renderer-neutral scenario contract produced before scene compilation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class ScenarioObject:
    instance_id: int
    class_id: Optional[int]
    asset_id: Optional[str]
    position_m: Tuple[float, float, float]
    rotation_rpy_rad: Tuple[float, float, float]
    scale: float
    is_annotated_target: bool


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    seed: int
    environment_id: str
    split: str
    objects: Tuple[ScenarioObject, ...]
    camera_position_m: Optional[Tuple[float, float, float]] = None
    camera_look_at_m: Optional[Tuple[float, float, float]] = None
    camera_fov_deg: Optional[float] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
