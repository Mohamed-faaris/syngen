"""Renderer-neutral render jobs, pass outputs and capability declarations."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Mapping, Optional, Protocol, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from syngen.scene_generator.contracts import SceneArtifact


class RenderPass(str, Enum):
    RGB = "rgb"
    DEPTH = "depth"
    INSTANCE_ID = "instance_id"
    SEMANTIC_ID = "semantic_id"
    NORMAL = "normal"


@dataclass(frozen=True)
class EngineCapabilities:
    passes: FrozenSet[RenderPass]
    pbr: bool = False
    path_tracing: bool = False
    headless: bool = True
    batching: bool = False
    physics: bool = False
    platforms: Tuple[str, ...] = ("linux",)
    architectures: Tuple[str, ...] = ("x86_64", "aarch64")
    devices: Tuple[str, ...] = ("cpu",)


@dataclass(frozen=True)
class EngineDescriptor:
    name: str
    version: str
    capabilities: EngineCapabilities
    adapter: str
    optional_dependency: Optional[str] = None


@dataclass(frozen=True)
class RenderJob:
    scene: SceneArtifact
    requested_passes: FrozenSet[RenderPass]
    width: int
    height: int
    engine: Optional[str] = None
    engine_config: Mapping[str, Any] = field(default_factory=dict)
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Render dimensions must be positive")
        if not self.requested_passes:
            raise ValueError("At least one render pass must be requested")


@dataclass(frozen=True)
class PassResult:
    pass_type: RenderPass
    data: Any
    snapshot_hash: str
    scene_fingerprint: str
    camera_fingerprint: str
    width: int
    height: int
    engine: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


class RenderAdapter(Protocol):
    descriptor: EngineDescriptor

    def render(self, job: RenderJob) -> Sequence[PassResult]:
        """Render requested passes and return independently identified outputs."""


class RenderPlugin(Protocol):
    descriptor: EngineDescriptor

    def create_adapter(self, config: Mapping[str, Any]) -> RenderAdapter:
        """Create an adapter instance for this engine."""
