"""Quality gates for generated RGB and instance annotations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from syngen.ground_truth.instances import validate_instance_pass


@dataclass(frozen=True)
class QualityReport:
    accepted: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...] = ()


def validate_render_sample(rgb: np.ndarray, instance_mask: np.ndarray,
                           instance_to_class: Mapping[int, int],
                           depth_m: np.ndarray | None = None,
                           valid_class_ids: set[int] | None = None) -> QualityReport:
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        errors.append("RGB must have shape HxWx3")
    elif rgb.dtype != np.uint8:
        errors.append("RGB must use uint8 values")
    if not errors:
        try:
            validate_instance_pass(instance_mask, instance_to_class, rgb.shape[:2])
        except ValueError as exc:
            errors.append(str(exc))
        if valid_class_ids is not None:
            unknown_classes = set(int(v) for v in instance_to_class.values()) - set(valid_class_ids)
            if unknown_classes:
                errors.append("Instance registry contains unknown class IDs: {}".format(sorted(unknown_classes)))
    if depth_m is not None:
        if not isinstance(instance_mask, np.ndarray) or not isinstance(depth_m, np.ndarray) or depth_m.shape != instance_mask.shape:
            errors.append("Depth dimensions do not match instance pass")
        elif not np.issubdtype(depth_m.dtype, np.number):
            errors.append("Depth pass must be numeric")
        elif np.any(np.isfinite(depth_m) & (depth_m < 0)):
            errors.append("Depth pass contains negative metric values")
    if instance_mask.size and not np.any(instance_mask):
        warnings.append("Sample contains no visible annotated instances")
    return QualityReport(not errors, tuple(errors), tuple(warnings))
