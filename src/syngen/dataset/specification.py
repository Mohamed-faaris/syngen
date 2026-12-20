"""Renderer-independent dataset requirements and sampling constraints."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Tuple


@dataclass(frozen=True)
class ClassSpec:
    class_id: int
    name: str
    min_visible_area_px: int = 1
    min_visibility_ratio: float = 0.0

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ValueError("class_id must be non-negative")
        if not self.name.strip():
            raise ValueError("class name must not be empty")
        if self.min_visible_area_px < 1:
            raise ValueError("min_visible_area_px must be positive")
        if not 0.0 <= self.min_visibility_ratio <= 1.0:
            raise ValueError("min_visibility_ratio must be between 0 and 1")


@dataclass(frozen=True)
class ImageSpec:
    width: int
    height: int
    color_space: str = "RGB"

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image dimensions must be positive")
        if self.color_space != "RGB":
            raise ValueError("Only RGB input images are currently supported")


@dataclass(frozen=True)
class ScenarioDistributions:
    """Requested scenario distributions, captured with each dataset revision."""
    environment_weights: Tuple[Tuple[str, float], ...] = ()
    object_count_ranges: Tuple[Tuple[int, int, int], ...] = ()
    camera_ranges: Mapping[str, Tuple[float, float]] = field(default_factory=dict)
    lighting_ranges: Mapping[str, Tuple[float, float]] = field(default_factory=dict)
    placement_ranges: Mapping[str, Tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(weight <= 0 for _, weight in self.environment_weights):
            raise ValueError("Environment weights must be positive")
        if any(minimum < 0 or maximum < minimum for _, minimum, maximum in self.object_count_ranges):
            raise ValueError("Invalid object-count distribution")
        for group in (self.camera_ranges, self.lighting_ranges, self.placement_ranges):
            if any(bounds[1] < bounds[0] for bounds in group.values()):
                raise ValueError("Distribution range maximum must be >= minimum")


@dataclass(frozen=True)
class InstanceAnnotationSpec:
    background_id: int = 0
    canonical_id_dtype: str = "uint32"
    min_mask_pixels: int = 1
    require_registry_match: bool = True

    def __post_init__(self) -> None:
        if self.background_id != 0:
            raise ValueError("The current instance-mask contract reserves ID 0 for background")
        if self.canonical_id_dtype != "uint32":
            raise ValueError("Canonical instance IDs must use uint32")
        if self.min_mask_pixels < 1:
            raise ValueError("min_mask_pixels must be positive")


@dataclass(frozen=True)
class DatasetSpec:
    """Portable dataset intent; independent of renderer and model framework."""
    name: str
    classes: Tuple[ClassSpec, ...]
    image: ImageSpec
    annotation: InstanceAnnotationSpec = field(default_factory=InstanceAnnotationSpec)
    distributions: ScenarioDistributions = field(default_factory=ScenarioDistributions)
    output_formats: Tuple[str, ...] = ("coco", "yolo")
    split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)
    seed: int = 42
    camera_calibration: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Dataset name must not be empty")
        if not self.classes:
            raise ValueError("At least one class is required")
        ids = [item.class_id for item in self.classes]
        names = [item.name for item in self.classes]
        if len(ids) != len(set(ids)):
            raise ValueError("Class IDs must be unique")
        if len(names) != len(set(names)):
            raise ValueError("Class names must be unique")
        unknown = set(self.output_formats) - {"coco", "yolo", "instance_mask"}
        if unknown:
            raise ValueError("Unsupported output formats: {}".format(sorted(unknown)))
        if not self.output_formats:
            raise ValueError("At least one dataset output format is required")
        if any(value < 0.0 for value in self.split_ratios) or abs(sum(self.split_ratios) - 1.0) > 1e-6:
            raise ValueError("Dataset split ratios must be non-negative and sum to 1")
        if self.camera_calibration:
            required = {"fx", "fy", "cx", "cy", "width", "height"}
            if set(self.camera_calibration) != required:
                raise ValueError("Camera calibration must contain fx, fy, cx, cy, width and height")
            if min(self.camera_calibration["fx"], self.camera_calibration["fy"]) <= 0:
                raise ValueError("Camera focal lengths must be positive")
            if min(self.camera_calibration["width"], self.camera_calibration["height"]) <= 0:
                raise ValueError("Camera calibration dimensions must be positive")

    @property
    def class_map(self) -> dict[int, str]:
        return {item.class_id: item.name for item in self.classes}
