"""Main SynGen pipeline orchestrator."""

from __future__ import annotations

from typing import Any, Dict, List
from dataclasses import replace
from pathlib import Path
import platform

import numpy as np

from syngen.annotations.exporters import DatasetExporter
from syngen.assets.gltf_loader import LoadedMesh, load_gltf_mesh
from syngen.assets.catalog import AssetCatalog
from syngen.assets.metadata import build_asset_metadata
from syngen.backends.base import RenderBackend, RenderFrame
from syngen.backends.registry import build_backend
from syngen.config.schemas import PipelineConfig
from syngen.scene_generator import SceneArtifact, SceneGenerator
from syngen.scene_generator.usd_compiler import compile_scene_plan
from syngen.scene_snapshot import SnapshotManager
from syngen.render_engine import EngineRegistry, RenderPluginRegistry, RenderJob, RenderPass, assemble_passes
from syngen.render_engine.legacy_adapter import LegacyBackendPlugin, legacy_descriptors
from syngen.postprocess.augment import apply_camera_postprocess
from syngen.quality.validation import validate_render_sample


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
    return build_backend(cfg, loaded_targets, loaded_distractors)


def run_pipeline(cfg: PipelineConfig) -> Dict[str, Any]:
    """Execute the full config-driven synthetic data generation pipeline."""
    master_rng = np.random.default_rng(cfg.runtime.seed)

    # 1. Load & normalize all configured .glb/.gltf models
    asset_catalog = AssetCatalog()
    loaded_targets: Dict[str, LoadedMesh] = {}
    for t_cfg in cfg.models.target_models:
        loaded = load_gltf_mesh(
            path=t_cfg.path,
            name=t_cfg.name,
            up_axis=t_cfg.up_axis,
            scale=t_cfg.scale,
            target_height_m=t_cfg.target_height_m,
        )
        loaded_targets[t_cfg.name] = loaded
        asset_catalog.register(build_asset_metadata(
            t_cfg.name, loaded.source_path, loaded.extents, t_cfg.class_id, "target"))

    loaded_distractors: Dict[str, LoadedMesh] = {}
    for d_cfg in cfg.models.distractors.custom_models:
        loaded = load_gltf_mesh(
            path=d_cfg.path,
            name=d_cfg.name,
            up_axis=d_cfg.up_axis,
            scale=d_cfg.scale,
            target_height_m=d_cfg.target_height_m,
        )
        loaded_distractors[d_cfg.name] = loaded
        asset_catalog.register(build_asset_metadata(
            d_cfg.name, loaded.source_path, loaded.extents, None, "distractor"))

    # 2. Build deterministic ScenePlans across weighted white-shelf environments
    weights = np.array([e.weight for e in cfg.environments], dtype=np.float64)
    probs = weights / weights.sum()
    splits = _assign_splits(
        cfg.runtime.num_images,
        cfg.runtime.splits.train,
        cfg.runtime.splits.val,
        master_rng,
    )

    scenes: List[SceneArtifact] = []
    scene_generator = SceneGenerator()
    snapshot_manager = (
        SnapshotManager(Path(cfg.output_dir) / "snapshots")
        if cfg.runtime.scene_artifact_format == "usd_snapshot" else None
    )
    pending_snapshots = []
    for idx, split in enumerate(splits):
        env_idx = int(master_rng.choice(len(cfg.environments), p=probs))
        env_preset = cfg.environments[env_idx].preset
        frame_seed = int(master_rng.integers(0, 2**31 - 1))
        artifact = scene_generator.generate(
            frame_index=idx, split=split, seed=frame_seed, cfg=cfg,
            env_preset=env_preset, loaded_targets=loaded_targets,
            loaded_distractors=loaded_distractors,
        )
        if cfg.runtime.scene_artifact_format == "usd_snapshot":
            scene_stem = "{}_{:06d}".format(artifact.plan.environment_name, artifact.plan.frame_index)
            usd_path = Path(cfg.output_dir) / "scenes" / split / (scene_stem + ".usda")
            snapshot_store = Path(cfg.output_dir) / "snapshots"
            compile_scene_plan(
                artifact.plan, loaded_targets, loaded_distractors, usd_path, overwrite=False,
                texture_root=Path(cfg.output_dir) / "scenes" / "_textures",
            )
            snapshot = snapshot_manager.create(
                usd_path,
                random_seed=frame_seed,
                metadata={
                    "scene_id": artifact.scene_id,
                    "frame_index": int(idx),
                    "split": split,
                    "environment": artifact.plan.environment_name,
                    "generator": "syngen.scene-generator",
                },
            )
            pending_snapshots.append(snapshot)
            artifact = replace(
                artifact,
                snapshot=snapshot,
                metadata={
                    **dict(artifact.metadata),
                    "snapshot_hash": snapshot.snapshot_id,
                    "usd_path": snapshot.usd_path,
                    "snapshot_manifest": str(snapshot_store / snapshot.snapshot_id / "manifest.json"),
                },
            )
        scenes.append(artifact)

    if snapshot_manager is not None:
        snapshot_manager.verify_many(pending_snapshots)

    # 3. Render via the selected Render Engine plugin and export the dataset.
    exporter = DatasetExporter(cfg)
    exporter.set_asset_manifest(asset_catalog.to_list())
    # Native plugins are discovered first. The old ScenePlan backend bridge is
    # instantiated only when no native plugin owns the selected engine name.
    plugin_registry = RenderPluginRegistry()
    plugin_registry.discover()
    native_descriptors = {item.name: item for item in plugin_registry.descriptors()}
    backend = None
    if cfg.runtime.backend in native_descriptors:
        engine_descriptor = native_descriptors[cfg.runtime.backend]
    else:
        engine_descriptor = next(
            item for item in legacy_descriptors() if item.name == cfg.runtime.backend
        )
        backend = _build_backend(cfg, loaded_targets, loaded_distractors)
        plugin_registry.register(LegacyBackendPlugin(engine_descriptor, lambda _config: backend))

    engine_registry = EngineRegistry()
    engine_registry.register(engine_descriptor)
    engine_descriptor = engine_registry.get(cfg.runtime.backend)
    requested_passes = {RenderPass.RGB, RenderPass.INSTANCE_ID}
    capabilities = engine_descriptor.capabilities
    architecture = platform.machine().lower()
    if architecture not in capabilities.architectures:
        raise RuntimeError("Render engine {} does not declare support for {}".format(
            engine_descriptor.name, architecture))
    requested_device = ("cpu" if cfg.runtime.device == "cpu" else
                        "gpu" if cfg.runtime.device in {"cuda", "optix"} else None)
    if requested_device and requested_device not in capabilities.devices:
        raise RuntimeError("Render engine {} does not declare {} device support".format(
            engine_descriptor.name, requested_device))
    if not requested_passes.issubset(capabilities.passes):
        raise RuntimeError("Render engine {} cannot provide all requested passes".format(
            engine_descriptor.name))
    if RenderPass.DEPTH in capabilities.passes:
        requested_passes.add(RenderPass.DEPTH)

    adapter = plugin_registry.create_adapter(cfg.runtime.backend, config={
        "pipeline_config": cfg,
        "loaded_targets": loaded_targets,
        "loaded_distractors": loaded_distractors,
    })
    jobs = [
        RenderJob(
            scene=artifact,
            requested_passes=frozenset(requested_passes),
            width=int(cfg.runtime.resolution.width),
            height=int(cfg.runtime.resolution.height),
            engine=cfg.runtime.backend,
            device=cfg.runtime.device,
        )
        for artifact in scenes
    ]

    try:
        if callable(getattr(adapter, "render_batch_jobs", None)):
            pass_iterator = iter(adapter.render_batch_jobs(jobs))
        else:
            pass_iterator = (adapter.render(job) for job in jobs)
        for job in jobs:
            pass_results = next(pass_iterator)
            passes = assemble_passes(pass_results)
            rgb_result = passes[RenderPass.RGB]
            mask_result = passes[RenderPass.INSTANCE_ID]
            frame = RenderFrame(
                plan=job.scene.plan,
                rgb=rgb_result.data,
                instance_mask=mask_result.data,
                instance_to_class=dict(mask_result.metadata.get("instance_to_class", {})),
                unoccluded_areas=mask_result.metadata.get("unoccluded_areas"),
                unoccluded_masks=mask_result.metadata.get("unoccluded_masks"),
                depth_m=passes[RenderPass.DEPTH].data if RenderPass.DEPTH in passes else None,
                metadata=dict(rgb_result.metadata.get("backend_metadata", {})),
            )
            quality = validate_render_sample(
                frame.rgb, frame.instance_mask, frame.instance_to_class, frame.depth_m,
                valid_class_ids=set(cfg.class_map()),
            )
            sample_id = "{}_{:06d}".format(frame.plan.environment_name, frame.plan.frame_index)
            exporter.record_quality(sample_id, quality)
            if not quality.accepted:
                raise RuntimeError("Generated sample {} failed ground-truth quality checks: {}".format(
                    sample_id, "; ".join(quality.errors)))
            post_rng = np.random.default_rng(frame.plan.seed + 997)
            rgb_final = apply_camera_postprocess(frame.rgb, cfg.randomization.postprocess, post_rng)
            exporter.add_frame(frame, rgb_final, scene_artifact=job.scene)
        try:
            next(pass_iterator)
        except StopIteration:
            pass
        else:
            raise RuntimeError("Render adapter yielded more frames than requested jobs")
        return exporter.finalize()
    finally:
        close = getattr(adapter, "close", None)
        if callable(close):
            close()
        elif backend is not None:
            backend_close = getattr(backend, "close", None)
            if callable(backend_close):
                backend_close()
