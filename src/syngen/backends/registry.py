"""Central backend factory; adding a renderer only requires one registration."""

from __future__ import annotations

from typing import Dict, Type

from syngen.assets.gltf_loader import LoadedMesh
from syngen.backends.base import RenderBackend
from syngen.backends.blenderproc_backend import BlenderProcBackend
from syngen.backends.eevee_backend import EeveeBackend
from syngen.backends.lightweight import LightweightBackend
from syngen.backends.moderngl import ModernGLBackend
from syngen.backends.mitsuba import MitsubaBackend
from syngen.config.schemas import PipelineConfig


BACKENDS: Dict[str, Type[RenderBackend]] = {
    "lightweight": LightweightBackend,
    "blenderproc": BlenderProcBackend,
    "cycles": BlenderProcBackend,  # direct name for BlenderProc's Cycles renderer
    "moderngl": ModernGLBackend,
    "mitsuba": MitsubaBackend,
    "eevee": EeveeBackend,
}


def build_backend(
    cfg: PipelineConfig,
    loaded_targets: Dict[str, LoadedMesh],
    loaded_distractors: Dict[str, LoadedMesh],
) -> RenderBackend:
    backend_name = cfg.runtime.backend
    try:
        backend_type = BACKENDS[backend_name]
    except KeyError as exc:
        supported = ", ".join(sorted(BACKENDS))
        raise ValueError(f"Unsupported backend '{backend_name}'. Available: {supported}") from exc
    return backend_type(cfg, loaded_targets, loaded_distractors)


def engine_descriptors():
    """Return renderer capability descriptors without changing legacy loading."""
    from syngen.render_engine.legacy_adapter import legacy_descriptors
    return legacy_descriptors()
