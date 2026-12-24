"""Abstract base interface for SynGen rendering backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, Optional

import numpy as np

from syngen.assets.gltf_loader import LoadedMesh
from syngen.config.schemas import PipelineConfig
from syngen.placement.layout import ScenePlan


@dataclass
class RenderFrame:
    """Standardized output returned by every rendering backend."""

    plan: ScenePlan
    rgb: np.ndarray                                         # (H, W, 3) uint8 RGB
    instance_mask: np.ndarray                               # (H, W) integer IDs; 0 = background, >0 = instance_id
    instance_to_class: Dict[int, int] = field(default_factory=dict)
    unoccluded_areas: Optional[Dict[int, int]] = None       # Optional pixel counts without occlusion
    depth_m: Optional[np.ndarray] = None                    # Optional HxW float32 metric depth
    metadata: Dict[str, object] = field(default_factory=dict)
    unoccluded_masks: Optional[Dict[int, np.ndarray]] = None  # Per-instance masks before inter-object occlusion


class RenderBackend(ABC):
    """Shared frame contract implemented by all rendering backends."""

    def __init__(
        self,
        cfg: PipelineConfig,
        loaded_targets: Dict[str, LoadedMesh],
        loaded_distractors: Dict[str, LoadedMesh],
    ) -> None:
        self.cfg = cfg
        self.loaded_targets = loaded_targets
        self.loaded_distractors = loaded_distractors

    @abstractmethod
    def render_batch(self, plans: Iterable[ScenePlan]) -> Iterator[RenderFrame]:
        """Yield RenderFrame objects for all ScenePlans in the batch."""
