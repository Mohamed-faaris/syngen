"""Canonical instance-mask decoding and annotation derivation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class InstanceRecord:
    instance_id: int
    class_id: int
    bbox_xywh: Tuple[int, int, int, int]
    area_px: int
    visibility_ratio: float


def validate_instance_pass(mask: np.ndarray, instance_to_class: Mapping[int, int],
                           expected_shape: Optional[Tuple[int, int]] = None) -> None:
    """Fail fast on malformed or unregistered visible instance IDs."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("Instance-ID pass must be a two-dimensional NumPy array")
    if mask.dtype.kind not in "ui":
        raise ValueError("Instance-ID pass must use an integer dtype")
    if expected_shape is not None and tuple(mask.shape) != tuple(expected_shape):
        raise ValueError("Instance-ID pass dimensions do not match RGB")
    if np.any(mask < 0):
        raise ValueError("Instance IDs cannot be negative")
    if int(mask.max(initial=0)) > np.iinfo(np.uint32).max:
        raise ValueError("Instance ID exceeds the canonical uint32 range")
    registry = {int(iid): int(cid) for iid, cid in instance_to_class.items()}
    if any(iid <= 0 for iid in registry):
        raise ValueError("Instance registry IDs must be positive; zero is background")
    visible = {int(v) for v in np.unique(mask) if int(v) != 0}
    missing = visible - set(registry)
    if missing:
        raise ValueError("Visible instance IDs missing from registry: {}".format(sorted(missing)))


def derive_instances(mask: np.ndarray, instance_to_class: Mapping[int, int],
                     unoccluded_areas: Optional[Mapping[int, int]] = None,
                     min_area_px: int = 1,
                     min_visibility_ratio: float = 0.0) -> tuple[list[InstanceRecord], np.ndarray]:
    """Derive visible boxes/areas from exact IDs; retain uint32 canonical masks."""
    validate_instance_pass(mask, instance_to_class)
    if min_area_px < 1 or not 0.0 <= min_visibility_ratio <= 1.0:
        raise ValueError("Invalid annotation filtering thresholds")
    source = mask.astype(np.uint32, copy=False)
    clean = np.zeros(source.shape, dtype=np.uint32)
    records: list[InstanceRecord] = []
    for iid, class_id in sorted((int(k), int(v)) for k, v in instance_to_class.items()):
        ys, xs = np.nonzero(source == iid)
        area = int(xs.size)
        if area == 0 or area < min_area_px:
            continue
        full_area = int((unoccluded_areas or {}).get(iid, 0))
        visibility = min(1.0, area / full_area) if full_area > 0 else 1.0
        if visibility < min_visibility_ratio:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        clean[source == iid] = iid
        records.append(InstanceRecord(iid, class_id,
                                      (x0, y0, x1 - x0 + 1, y1 - y0 + 1),
                                      area, visibility))
    return records, clean
