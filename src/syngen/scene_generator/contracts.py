"""Contracts owned by the Scene Generator bounded context.

Scene generation owns scene meaning and deterministic authoring. It does not
know about renderer APIs or GPU resources.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence, Tuple

from syngen.placement.layout import ScenePlan
from syngen.scenario.contracts import Scenario
from syngen.scene_snapshot import SceneSnapshot


@dataclass(frozen=True)
class SceneArtifact:
    """A deterministic generated scene plus the assets used to construct it."""
    plan: ScenePlan
    target_asset_names: Tuple[str, ...] = ()
    distractor_asset_names: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    scenario: Optional[Scenario] = None
    snapshot: Optional[SceneSnapshot] = None

    @property
    def scene_id(self) -> str:
        return "scene-{}-{:08x}".format(self.plan.frame_index, int(self.plan.seed) & 0xffffffff)


class SceneGeneratorPlugin(Protocol):
    name: str
    version: str

    def generate(self, *args: Any, **kwargs: Any) -> SceneArtifact:
        """Generate a renderer-neutral scene artifact."""
