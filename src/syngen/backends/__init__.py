"""Rendering backend implementations and shared contracts."""

from syngen.backends.base import RenderBackend, RenderFrame
from syngen.backends.blenderproc_backend import BlenderProcBackend
from syngen.backends.lightweight import LightweightBackend
from syngen.backends.moderngl import ModernGLBackend

__all__ = [
    "BlenderProcBackend",
    "LightweightBackend",
    "ModernGLBackend",
    "RenderBackend",
    "RenderFrame",
]
