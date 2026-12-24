"""Renderer-neutral dataset records and exporter contracts."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
import numpy as np

@dataclass
class CameraAnnotation:
    frame_id: str
    position: Sequence[float]
    orientation_xyzw: Sequence[float]
    intrinsics: Mapping[str, float]
    distortion: Mapping[str, Any] = field(default_factory=lambda: {"model": "none", "coefficients": []})

    def __post_init__(self):
        if not self.frame_id or len(self.position) != 3 or len(self.orientation_xyzw) != 4:
            raise ValueError("Camera requires frame_id, xyz position and xyzw orientation")
        if not np.all(np.isfinite(np.asarray(self.position, dtype=float))):
            raise ValueError("Camera position must be finite")
        quaternion = np.asarray(self.orientation_xyzw, dtype=float)
        if not np.all(np.isfinite(quaternion)) or np.linalg.norm(quaternion) < 1e-12:
            raise ValueError("Camera quaternion must be finite and non-zero")
        required = {"fx", "fy", "cx", "cy"}
        if not required.issubset(self.intrinsics):
            raise ValueError("Camera intrinsics must include fx, fy, cx and cy")
        if min(float(self.intrinsics["fx"]), float(self.intrinsics["fy"])) <= 0:
            raise ValueError("Camera focal lengths must be positive")

@dataclass
class ObjectAnnotation:
    object_id: int
    class_id: int
    name: str
    position: Sequence[float]
    orientation_xyzw: Sequence[float]
    dimensions: Sequence[float]
    bbox_3d_min: Optional[Sequence[float]] = None
    bbox_3d_max: Optional[Sequence[float]] = None
    bbox_2d: Optional[Sequence[int]] = None
    keypoints_3d: Mapping[str, Sequence[float]] = field(default_factory=dict)
    visibility: Optional[float] = None
    visible_mask: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    symmetry: Mapping[str, Any] = field(default_factory=dict)
    model_path: Optional[str] = None
    model_id: Optional[int] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if int(self.object_id) <= 0:
            raise ValueError("object_id must be positive")
        if len(self.position) != 3 or len(self.orientation_xyzw) != 4 or len(self.dimensions) != 3:
            raise ValueError("Object pose/dimensions must be xyz, xyzw, xyz")
        if not np.all(np.isfinite(np.asarray(self.position, dtype=float))):
            raise ValueError("Object position must be finite")
        quaternion = np.asarray(self.orientation_xyzw, dtype=float)
        if not np.all(np.isfinite(quaternion)) or np.linalg.norm(quaternion) < 1e-12:
            raise ValueError("Object quaternion must be finite and non-zero")
        dimensions = np.asarray(self.dimensions, dtype=float)
        if not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0):
            raise ValueError("Object dimensions must be finite and positive")
        if self.visibility is not None and not 0.0 <= float(self.visibility) <= 1.0:
            raise ValueError("visibility must be between 0 and 1")

@dataclass
class DatasetFrame:
    image_id: int
    split: str
    rgb: np.ndarray
    camera: CameraAnnotation
    objects: Sequence[ObjectAnnotation]
    depth_m: Optional[np.ndarray] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    coordinate_frame: str = "base_link"

    def __post_init__(self):
        if self.image_id < 0:
            raise ValueError("image_id must be non-negative")
        if self.split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if not isinstance(self.camera, CameraAnnotation):
            raise TypeError("camera must be a CameraAnnotation")
        self.rgb = np.asarray(self.rgb)
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8:
            raise ValueError("rgb must be HxWx3 uint8 RGB")
        if self.coordinate_frame != "base_link":
            raise ValueError("DatasetFrame poses must use base_link")
        if self.depth_m is not None:
            self.depth_m = np.asarray(self.depth_m)
            if self.depth_m.shape != self.rgb.shape[:2]:
                raise ValueError("depth_m dimensions must match RGB")

@dataclass
class DatasetBundle:
    name: str
    frames: Sequence[DatasetFrame]
    models: Mapping[int, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self):
        ids = set()
        for frame in self.frames:
            key = (frame.split, frame.image_id)
            if key in ids:
                raise ValueError("Duplicate frame id within split: {}".format(key))
            ids.add(key)
            object_ids = set()
            for obj in frame.objects:
                if obj.object_id in object_ids:
                    raise ValueError("Duplicate object id {} in frame".format(obj.object_id))
                object_ids.add(obj.object_id)
                for label, mask in (("mask", obj.mask), ("visible_mask", obj.visible_mask)):
                    if mask is not None and np.asarray(mask).shape != frame.rgb.shape[:2]:
                        raise ValueError("{} shape does not match RGB".format(label))
        if not self.frames:
            raise ValueError("DatasetBundle must contain at least one frame")

class BaseExporter:
    name = "base"
    version = "1.0"
    def validate(self, data):
        if not isinstance(data, DatasetBundle):
            raise TypeError("Exporter input must be a DatasetBundle")
        data.validate()
    def export(self, data, output):
        raise NotImplementedError
    def get_format_info(self):
        return {"name": self.name, "version": self.version}

class ExporterRegistry:
    def __init__(self):
        self._exporters = {}
    def register(self, exporter, *, name=None, replace=False):
        if isinstance(exporter, type):
            exporter = exporter()
        if not all(hasattr(exporter, attr) for attr in ("name", "validate", "export")):
            raise TypeError("Exporter must implement name, validate() and export()")
        key = str(name or exporter.name).strip().lower()
        if not key:
            raise ValueError("Exporter name must not be empty")
        if key in self._exporters and not replace:
            raise ValueError("Exporter already registered: {}".format(key))
        self._exporters[key] = exporter
        return exporter
    def get(self, name):
        try:
            return self._exporters[name.lower()]
        except KeyError as exc:
            raise KeyError("Unknown exporter {!r}; available: {}".format(name, ", ".join(self.names()))) from exc
    def names(self):
        return tuple(sorted(self._exporters))

    def discover(self, group="syngen.exporters"):
        """Discover third-party exporter classes/factories from package entry points."""
        from importlib import metadata
        import inspect
        try:
            entries = metadata.entry_points(group=group)
        except TypeError:
            entries = metadata.entry_points().get(group, ())
        loaded = []
        for entry in entries:
            candidate = entry.load()
            exporter = candidate() if inspect.isclass(candidate) or (
                callable(candidate) and not hasattr(candidate, "export")) else candidate
            if not all(hasattr(exporter, attr) for attr in ("name", "validate", "export")):
                raise TypeError("Exporter entry point {} must implement name, validate() and export()".format(entry.name))
            if exporter.name not in self._exporters:
                self.register(exporter)
                loaded.append(exporter.name)
        return tuple(loaded)
    def __getitem__(self, name):
        return self.get(name)
    def __contains__(self, name):
        return name.lower() in self._exporters
    def __iter__(self):
        return iter(self.names())
    def __len__(self):
        return len(self._exporters)

class ExportAPI:
    def __init__(self, registry=None):
        self.registry = registry if registry is not None else ExporterRegistry()
    def register(self, exporter, **kwargs):
        return self.registry.register(exporter, **kwargs)
    def export(self, data, formats, output):
        from pathlib import Path
        root = Path(output)
        results = {}
        if isinstance(formats, str):
            formats = [formats]
        if not formats:
            raise ValueError("At least one export format must be selected")
        names = [str(name).lower() for name in formats]
        if len(names) != len(set(names)):
            raise ValueError("Export formats must be unique")
        selected = [(name, self.registry.get(name)) for name in names]
        # Validate every requested format before writing any files. This avoids
        # half-exported datasets when (for example) BOP requires full masks.
        for _, exporter in selected:
            exporter.validate(data)
        for name, exporter in selected:
            results[name] = exporter.export(data, root / name)
        return results
