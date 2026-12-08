"""Dual rendering backends: Lightweight Rasterizer and BlenderProc2 + Cycles."""

from syngen.backends.base import RenderBackend, RenderFrame
from syngen.backends.blenderproc_backend import BlenderProcBackend
from syngen.backends.lightweight import LightweightBackend

__all__ = ["BlenderProcBackend", "LightweightBackend", "RenderBackend", "RenderFrame"]
