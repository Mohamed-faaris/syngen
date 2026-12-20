"""Rendering backend implementations and shared contracts."""

from syngen.backends.base import RenderBackend, RenderFrame
from syngen.backends.blenderproc_backend import BlenderProcBackend
from syngen.backends.lightweight import LightweightBackend
from syngen.backends.moderngl import ModernGLBackend
from syngen.backends.mitsuba import MitsubaBackend
from syngen.backends.eevee_backend import EeveeBackend

__all__ = [
    "BlenderProcBackend",
    "LightweightBackend",
    "ModernGLBackend",
    "MitsubaBackend",
    "EeveeBackend",
    "RenderBackend",
    "RenderFrame",
]
