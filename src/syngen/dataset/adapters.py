"""Adapters from legacy runtime configuration to the public DatasetSpec."""
from __future__ import annotations

from syngen.config.schemas import PipelineConfig
from .specification import ClassSpec, DatasetSpec, ImageSpec, ScenarioDistributions


def dataset_spec_from_pipeline_config(cfg: PipelineConfig) -> DatasetSpec:
    formats = []
    if cfg.annotations.formats.coco:
        formats.append("coco")
    if cfg.annotations.formats.yolo:
        formats.append("yolo")
    if cfg.annotations.formats.instance_masks:
        formats.append("instance_mask")
    classes = tuple(
        ClassSpec(
            class_id=int(model.class_id),
            name=model.name,
            min_visible_area_px=int(cfg.annotations.filtering.min_bbox_area_px),
            min_visibility_ratio=float(cfg.annotations.filtering.min_visibility_ratio),
        )
        for model in cfg.models.target_models
    )
    distributions = ScenarioDistributions(
        environment_weights=tuple((item.preset.name, float(item.weight)) for item in cfg.environments),
        object_count_ranges=tuple(
            (int(model.class_id), int(model.instances_per_scene.min), int(model.instances_per_scene.max))
            for model in cfg.models.target_models
        ),
        camera_ranges={
            "fov_deg": tuple(float(v) for v in cfg.randomization.camera.fov_deg_range),
            "distance_m": tuple(float(v) for v in cfg.randomization.camera.distance_m_range),
            "azimuth_deg": tuple(float(v) for v in cfg.randomization.camera.azimuth_deg_range),
            "elevation_deg": tuple(float(v) for v in cfg.randomization.camera.elevation_deg_range),
            "roll_deg": tuple(float(v) for v in cfg.randomization.camera.roll_deg_range),
        },
        lighting_ranges={
            "color_temp_kelvin": tuple(float(v) for v in cfg.randomization.lighting.color_temp_kelvin_range),
            "overhead_intensity": tuple(float(v) for v in cfg.randomization.lighting.overhead_intensity_range),
        },
        placement_ranges={
            "yaw_jitter_deg": tuple(float(v) for v in cfg.randomization.placement.yaw_jitter_deg_range),
        },
    )
    return DatasetSpec(
        name=cfg.project_name,
        classes=classes,
        image=ImageSpec(int(cfg.runtime.resolution.width), int(cfg.runtime.resolution.height)),
        distributions=distributions,
        output_formats=tuple(formats),
        split_ratios=(float(cfg.runtime.splits.train), float(cfg.runtime.splits.val), float(cfg.runtime.splits.test)),
        seed=int(cfg.runtime.seed),
        camera_calibration=(
            {"fx": float(cfg.camera_calibration.fx), "fy": float(cfg.camera_calibration.fy),
             "cx": float(cfg.camera_calibration.cx), "cy": float(cfg.camera_calibration.cy),
             "width": int(cfg.camera_calibration.width), "height": int(cfg.camera_calibration.height)}
            if cfg.camera_calibration else {}
        ),
    )
