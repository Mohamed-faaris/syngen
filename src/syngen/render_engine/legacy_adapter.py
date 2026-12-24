"""Bridge existing RenderBackend implementations into the Render Engine contract."""
from __future__ import annotations

import hashlib
import json
import numpy as np
from dataclasses import asdict, is_dataclass
from typing import Dict, Iterable, Sequence

from syngen.backends.base import RenderBackend
from syngen.placement.layout import ScenePlan
from .contracts import EngineCapabilities, EngineDescriptor, PassResult, RenderJob, RenderPass


class LegacyBackendAdapter:
    """Adapter for the current batch-oriented backend API.

    This bridge makes old backends consumable through RenderJob/PassResult
    without changing their implementation. It rejects unsupported passes and
    never fabricates depth or semantic outputs.
    """

    def __init__(self, descriptor: EngineDescriptor, backend: RenderBackend) -> None:
        self.descriptor = descriptor
        self.backend = backend

    def _convert_frame(self, job: RenderJob, frame) -> Sequence[PassResult]:
        if frame.rgb.ndim != 3 or frame.rgb.shape[2] != 3:
            raise ValueError("Backend RGB output must have shape HxWx3")
        if frame.rgb.dtype != np.uint8:
            raise ValueError("Backend RGB output must use uint8 RGB values")
        height, width = frame.rgb.shape[:2]
        if frame.instance_mask.shape != (height, width):
            raise ValueError("Instance-ID output dimensions do not match RGB")
        if frame.depth_m is not None and frame.depth_m.shape != (height, width):
            raise ValueError("Depth output dimensions do not match RGB")
        if (width, height) != (job.width, job.height):
            raise ValueError("Backend returned {}x{}; job requested {}x{}".format(
                width, height, job.width, job.height))
        fingerprint_payload = asdict(job.scene.plan) if is_dataclass(job.scene.plan) else repr(job.scene.plan)
        scene_fingerprint = hashlib.sha256(json.dumps(
            fingerprint_payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        camera_payload = asdict(job.scene.plan.camera) if job.scene.plan.camera is not None else None
        camera_fingerprint = hashlib.sha256(json.dumps(
            camera_payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        snapshot_hash = (
            job.scene.snapshot.snapshot_id if job.scene.snapshot is not None
            else str(job.scene.metadata.get("snapshot_hash", "legacy:" + job.scene.scene_id))
        )
        available = {RenderPass.RGB: frame.rgb, RenderPass.INSTANCE_ID: frame.instance_mask}
        if frame.depth_m is not None:
            available[RenderPass.DEPTH] = frame.depth_m
        results = []
        for requested in sorted(job.requested_passes, key=lambda item: item.value):
            if requested not in available:
                raise ValueError("Backend {} cannot provide requested pass {}".format(
                    self.descriptor.name, requested.value))
            results.append(PassResult(
                pass_type=requested, data=available[requested],
                snapshot_hash=snapshot_hash, scene_fingerprint=scene_fingerprint,
                camera_fingerprint=camera_fingerprint, width=width, height=height,
                engine=self.descriptor.name,
                metadata={"instance_to_class": dict(frame.instance_to_class),
                          "unoccluded_areas": frame.unoccluded_areas,
                          "unoccluded_masks": frame.unoccluded_masks,
                          "backend_metadata": dict(frame.metadata)},
            ))
        return tuple(results)

    def render(self, job: RenderJob) -> Sequence[PassResult]:
        if job.engine and job.engine != self.descriptor.name:
            raise ValueError("Render job engine does not match adapter")
        frames = list(self.backend.render_batch([job.scene.plan]))
        if len(frames) != 1:
            raise RuntimeError("Legacy backend did not return exactly one frame")
        return self._convert_frame(job, frames[0])

    def render_batch_jobs(self, jobs: Sequence[RenderJob]):
        """Stream pass results while preserving the backend's batch execution."""
        if any(job.engine and job.engine != self.descriptor.name for job in jobs):
            raise ValueError("Render job engine does not match adapter")
        frames = iter(self.backend.render_batch(job.scene.plan for job in jobs))
        for job in jobs:
            try:
                frame = next(frames)
            except StopIteration as exc:
                raise RuntimeError("Legacy backend returned fewer frames than jobs") from exc
            yield self._convert_frame(job, frame)
        try:
            next(frames)
        except StopIteration:
            return
        raise RuntimeError("Legacy backend returned more frames than jobs")

    def render_batch(self, plans: Iterable[ScenePlan]):
        return self.backend.render_batch(plans)

    def close(self) -> None:
        close = getattr(self.backend, "close", None)
        if callable(close):
            close()



class LegacyBackendPlugin:
    """Plugin wrapper that constructs a compatibility adapter from a backend factory."""

    def __init__(self, descriptor: EngineDescriptor, backend_factory):
        self.descriptor = descriptor
        self._backend_factory = backend_factory

    def create_adapter(self, config):
        return LegacyBackendAdapter(self.descriptor, self._backend_factory(config))


def legacy_descriptors():
    rgb_mask = frozenset({RenderPass.RGB, RenderPass.INSTANCE_ID})
    return (
        EngineDescriptor("lightweight", "legacy", EngineCapabilities(rgb_mask | {RenderPass.DEPTH},
            devices=("cpu", "gpu"), architectures=("x86_64", "aarch64")),
            "syngen.backends.lightweight"),
        EngineDescriptor("moderngl", "legacy", EngineCapabilities(rgb_mask | {RenderPass.DEPTH},
            devices=("gpu",), architectures=("x86_64", "aarch64")), "syngen.backends.moderngl"),
        EngineDescriptor("eevee", "legacy", EngineCapabilities(rgb_mask,
            pbr=True, devices=("gpu", "cpu")), "syngen.backends.eevee"),
        EngineDescriptor("blenderproc", "legacy", EngineCapabilities(rgb_mask,
            pbr=True, path_tracing=True, physics=True, devices=("cpu", "gpu")),
            "syngen.backends.blenderproc"),
        EngineDescriptor("cycles", "legacy", EngineCapabilities(rgb_mask,
            pbr=True, path_tracing=True, physics=True, devices=("cpu", "gpu")),
            "syngen.backends.blenderproc"),
        EngineDescriptor("mitsuba", "legacy", EngineCapabilities(frozenset({
            RenderPass.RGB, RenderPass.INSTANCE_ID}), pbr=True,
            path_tracing=True, devices=("cpu", "gpu")), "syngen.backends.mitsuba"),
    )
