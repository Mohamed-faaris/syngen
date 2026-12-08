"""Main SynGen pipeline orchestrator."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from syngen.annotations.exporters import DatasetExporter
from syngen.assets.gltf_loader import LoadedMesh, load_gltf_mesh
from syngen.backends.base import RenderBackend
from syngen.backends.blenderproc_backend import BlenderProcBackend
from syngen.backends.lightweight import LightweightBackend
from syngen.config.schemas import PipelineConfig
from syngen.placement.layout import ScenePlan, plan_scene
from syngen.postprocess.augment import apply_camera_postprocess


def _assign_splits(num_images: int, train_r: float, val_r: float, rng: np.random.Generator) -> List[str]:
    n_train = int(round(num_images * train_r))
    n_val = int(round(num_images * val_r))
    n_test = max(0, num_images - n_train - n_val)
    while n_train + n_val + n_test > num_images:
        if n_train > 1:
            n_train -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            n_test -= 1
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    rng.shuffle(splits)
    return splits


def _build_backend(
    cfg: PipelineConfig,
    loaded_targets: Dict[str, LoadedMesh],
    loaded_distractors: Dict[str, LoadedMesh],
) -> RenderBackend:
    if cfg.runtime.backend == "lightweight":
        return LightweightBackend(cfg, loaded_targets, loaded_distractors)
    if cfg.runtime.backend == "blenderproc":
        return BlenderProcBackend(cfg, loaded_targets, loaded_distractors)
    raise ValueError(f"Unsupported backend: {cfg.runtime.backend}")


def run_pipeline(cfg: PipelineConfig) -> Dict[str, Any]:
    """Execute the full config-driven synthetic data generation pipeline."""
    master_rng = np.random.default_rng(cfg.runtime.seed)

    # 1. Load & normalize all configured .glb/.gltf models
    loaded_targets: Dict[str, LoadedMesh] = {}
    for t_cfg in cfg.models.target_models:
        loaded_targets[t_cfg.name] = load_gltf_mesh(
            path=t_cfg.path,
            name=t_cfg.name,
            up_axis=t_cfg.up_axis,
            scale=t_cfg.scale,
            target_height_m=t_cfg.target_height_m,
        )

    loaded_distractors: Dict[str, LoadedMesh] = {}
    for d_cfg in cfg.models.distractors.custom_models:
        loaded_distractors[d_cfg.name] = load_gltf_mesh(
            path=d_cfg.path,
            name=d_cfg.name,
            up_axis=d_cfg.up_axis,
            scale=d_cfg.scale,
            target_height_m=d_cfg.target_height_m,
        )

    # 2. Build deterministic ScenePlans across weighted white-shelf environments
    weights = np.array([e.weight for e in cfg.environments], dtype=np.float64)
    probs = weights / weights.sum()
    splits = _assign_splits(
        cfg.runtime.num_images,
        cfg.runtime.splits.train,
        cfg.runtime.splits.val,
        master_rng,
    )

    plans: List[ScenePlan] = []
    for idx, split in enumerate(splits):
        env_idx = int(master_rng.choice(len(cfg.environments), p=probs))
        env_preset = cfg.environments[env_idx].preset
        frame_seed = int(master_rng.integers(0, 2**31 - 1))
        plans.append(
            plan_scene(
                frame_index=idx,
                split=split,
                seed=frame_seed,
                cfg=cfg,
                env_preset=env_preset,
                loaded_targets=loaded_targets,
                loaded_distractors=loaded_distractors,
            )
        )

    # 3. Render via selected backend & export YOLO, COCO JSON, Instance PNGs, and QC overlays
    backend = _build_backend(cfg, loaded_targets, loaded_distractors)
    exporter = DatasetExporter(cfg)

    for frame in backend.render_batch(plans):
        post_rng = np.random.default_rng(frame.plan.seed + 997)
        rgb_final = apply_camera_postprocess(frame.rgb, cfg.randomization.postprocess, post_rng)
        exporter.add_frame(frame, rgb_final)

    return exporter.finalize()
