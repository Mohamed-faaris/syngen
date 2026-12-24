"""Pydantic configuration schemas (compatible with both Pydantic v1 and v2)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, validator


class ResolutionConfig(BaseModel):
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class SplitsConfig(BaseModel):
    train: float = Field(..., ge=0.0, le=1.0)
    val: float = Field(..., ge=0.0, le=1.0)
    test: float = Field(..., ge=0.0, le=1.0)

    @validator("test")
    def _validate_sum(cls, v: float, values: dict) -> float:
        total = values.get("train", 0.0) + values.get("val", 0.0) + v
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")
        return v


class LightweightBackendConfig(BaseModel):
    engine: Literal["auto", "pyrender_egl", "pyrender_osmesa", "software"] = "auto"
    ambient_occlusion_strength: float = Field(0.35, ge=0.0, le=1.0)
    contact_shadow_strength: float = Field(0.45, ge=0.0, le=1.0)
    contact_shadow_radius_px: int = Field(14, ge=1, le=128)
    supersample_factor: int = Field(1, ge=1, le=4)


class ModernGLBackendConfig(BaseModel):
    backend: Literal["egl"] = "egl"
    require_hardware: bool = False


class MitsubaBackendConfig(BaseModel):
    variant: Literal["llvm_ad_rgb", "scalar_rgb", "cuda_ad_rgb"] = "llvm_ad_rgb"
    sample_count: int = Field(16, ge=1, le=4096)
    max_depth: int = Field(8, ge=1, le=64)




class EeveeBackendConfig(BaseModel):
    blender_executable: str = "blender"
    mask_backend: Literal["moderngl", "software", "eevee_aov", "eevee_reference"] = "moderngl"
    mask_require_hardware: bool = True
    taa_render_samples: int = Field(64, ge=1, le=4096)
    ambient_occlusion: bool = True
    ao_distance: float = Field(3.0, gt=0.0)
    ao_factor: float = Field(1.15, ge=0.0, le=10.0)
    worker_timeout_sec: int = Field(1800, ge=30)


class BlenderProcBackendConfig(BaseModel):
    blender_executable: str = "blenderproc"
    cycles_samples: int = Field(64, ge=1)
    use_denoiser: bool = True
    denoiser_type: str = "INTEL"
    max_bounces: int = Field(6, ge=1)
    use_physics_drop: bool = True
    physics_simulation_steps: int = Field(40, ge=1)
    worker_timeout_sec: int = Field(1800, ge=30)


class RuntimeConfig(BaseModel):
    backend: Literal["lightweight", "blenderproc", "cycles", "moderngl", "mitsuba", "eevee"] = "lightweight"
    scene_artifact_format: Literal["usd_snapshot", "scene_plan_compat"] = "usd_snapshot"
    device: Literal["auto", "cuda", "optix", "cpu"] = "auto"
    seed: int = 42
    num_images: int = Field(..., gt=0)
    resolution: ResolutionConfig
    splits: SplitsConfig
    lightweight: LightweightBackendConfig = Field(default_factory=LightweightBackendConfig)
    moderngl: ModernGLBackendConfig = Field(default_factory=ModernGLBackendConfig)
    mitsuba: MitsubaBackendConfig = Field(default_factory=MitsubaBackendConfig)
    blenderproc: BlenderProcBackendConfig = Field(default_factory=BlenderProcBackendConfig)
    eevee: EeveeBackendConfig = Field(default_factory=EeveeBackendConfig)


class IntRangeConfig(BaseModel):
    min: int = Field(..., ge=0)
    max: int = Field(..., ge=0)

    @validator("max")
    def _validate_order(cls, v: int, values: dict) -> int:
        if "min" in values and v < values["min"]:
            raise ValueError(f"max ({v}) must be >= min ({values['min']})")
        return v


class PBRJitterConfig(BaseModel):
    roughness_delta: Tuple[float, float] = (-0.08, 0.12)
    metallic_delta: Tuple[float, float] = (0.0, 0.04)
    base_color_value_scale: Tuple[float, float] = (0.92, 1.05)


class TargetModelConfig(BaseModel):
    name: str
    class_id: int = Field(..., ge=0)
    path: str
    scale: float = Field(1.0, gt=0.0)
    target_height_m: Optional[float] = Field(None, gt=0.0)
    up_axis: Literal["Y", "Z"] = "Y"
    instances_per_scene: IntRangeConfig
    allow_stacking: bool = True
    max_stack_height: int = Field(2, ge=1)
    pbr_jitter: PBRJitterConfig = Field(default_factory=PBRJitterConfig)

    @validator("path")
    def _validate_gltf_extension(cls, v: str) -> str:
        ext = Path(v).suffix.lower()
        if ext not in {".glb", ".gltf"}:
            raise ValueError(f"Only .glb/.gltf models are supported, got '{v}'")
        return v


class SizeRangeMetersConfig(BaseModel):
    width: Tuple[float, float]
    height: Tuple[float, float]
    depth: Tuple[float, float]


class ProceduralHardNegativesConfig(BaseModel):
    enabled: bool = True
    count_range: Tuple[int, int] = (0, 4)
    size_range_m: SizeRangeMetersConfig
    color_palette_rgb: List[Tuple[float, float, float]]


class DistractorModelConfig(BaseModel):
    name: str
    path: str
    scale: float = Field(1.0, gt=0.0)
    target_height_m: Optional[float] = Field(None, gt=0.0)
    up_axis: Literal["Y", "Z"] = "Y"
    instances_per_scene: IntRangeConfig = Field(default_factory=lambda: IntRangeConfig(min=0, max=2))


class DistractorsConfig(BaseModel):
    enabled: bool = True
    procedural_hard_negatives: ProceduralHardNegativesConfig
    custom_models: List[DistractorModelConfig] = Field(default_factory=list)


class ModelsConfig(BaseModel):
    target_models: List[TargetModelConfig] = Field(..., min_items=1)
    distractors: DistractorsConfig


class MaterialSpecConfig(BaseModel):
    base_color_rgb: Tuple[float, float, float]
    color_jitter: float = Field(0.03, ge=0.0, le=0.5)
    roughness_range: Tuple[float, float]
    metallic_range: Tuple[float, float]


class ShelfGeometryConfig(BaseModel):
    width_m: float = Field(..., gt=0.1)
    depth_m: float = Field(..., gt=0.1)
    board_thickness_m: float = Field(..., gt=0.005)
    num_tiers: int = Field(..., ge=1, le=8)
    tier_spacing_m: float = Field(..., gt=0.1)
    base_height_m: float = Field(..., ge=0.0)
    has_back_panel: bool = True
    back_panel_style: Literal["solid", "pegboard", "open"] = "solid"
    has_side_uprights: bool = True
    has_price_rail: bool = True
    price_rail_color_rgb: Tuple[float, float, float] = (0.85, 0.87, 0.90)
    has_dividers: bool = False
    divider_count: int = Field(0, ge=0)
    structure_style: Literal["gondola", "wire", "industrial", "wood_cabinet"] = "gondola"


class EnvironmentMaterialsConfig(BaseModel):
    shelf_surface: MaterialSpecConfig
    back_panel: MaterialSpecConfig
    uprights: MaterialSpecConfig
    background_wall: MaterialSpecConfig


class EnvironmentPropConfig(BaseModel):
    name: str
    # String rather than a closed enum so external fixture plugins can add types.
    kind: str = "box"
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]
    color_rgb: Tuple[float, float, float]
    roughness: float = Field(0.65, ge=0.0, le=1.0)
    metallic: float = Field(0.0, ge=0.0, le=1.0)
    tier_count: int = Field(5, ge=1, le=12)
    back_panel: bool = False
    front_beams: bool = True
    frame_color_rgb: Optional[Tuple[float, float, float]] = None
    deck_color_rgb: Optional[Tuple[float, float, float]] = None
    back_color_rgb: Optional[Tuple[float, float, float]] = None
    belt_color_rgb: Optional[Tuple[float, float, float]] = None
    pallet_color_rgb: Optional[Tuple[float, float, float]] = None
    cargo_color_rgb: Optional[Tuple[float, float, float]] = None
    top_color_rgb: Optional[Tuple[float, float, float]] = None
    glass_color_rgb: Optional[Tuple[float, float, float]] = None
    display_items: bool = False
    item_colors_rgb: Optional[List[Tuple[float, float, float]]] = None
    object_count: int = Field(78, ge=1, le=300)
    layer_count: int = Field(3, ge=1, le=6)

    @validator("kind")
    def _validate_kind(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Environment fixture kind must not be empty")
        return value


class EnvironmentRoomConfig(BaseModel):
    # Layout IDs are descriptive/plugin-owned, not a closed list in the core schema.
    layout: str = "retail_aisle"
    surface_type: Literal["shelf", "table", "ground"] = "shelf"
    surface_width_m: float = Field(1.2, gt=0.1)
    surface_depth_m: float = Field(0.45, gt=0.1)
    surface_top_z_m: float = Field(0.0, ge=0.0)
    surface_clearance_m: float = Field(2.0, gt=0.3)
    walls_enabled: bool = True
    reference_datasets: List[str] = Field(default_factory=list)
    width_m: float = Field(8.0, gt=2.0)
    depth_m: float = Field(8.0, gt=2.0)
    height_m: float = Field(3.0, gt=2.0)
    floor_width_m: Optional[float] = Field(None, gt=2.0)
    floor_depth_m: Optional[float] = Field(None, gt=2.0)
    floor_color_rgb: Tuple[float, float, float] = (0.76, 0.77, 0.79)
    floor_roughness: float = Field(0.72, ge=0.0, le=1.0)
    floor_metallic: float = Field(0.0, ge=0.0, le=1.0)
    floor_pattern: Literal["solid", "tile_grid", "safety_grid"] = "solid"
    floor_grid_spacing_m: float = Field(0.6, gt=0.1)
    floor_grid_color_rgb: Tuple[float, float, float] = (0.62, 0.64, 0.66)
    wall_color_rgb: Tuple[float, float, float] = (0.88, 0.89, 0.90)
    back_wall_color_rgb: Tuple[float, float, float] = (0.90, 0.91, 0.92)
    wall_roughness: float = Field(0.82, ge=0.0, le=1.0)
    ceiling_color_rgb: Tuple[float, float, float] = (0.95, 0.95, 0.95)
    ceiling_roughness: float = Field(0.88, ge=0.0, le=1.0)
    ceiling_enabled: bool = True
    props: List[EnvironmentPropConfig] = Field(default_factory=list)

    @validator("layout")
    def _validate_layout(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Environment layout must not be empty")
        return value


class LightingOverrideConfig(BaseModel):
    color_temp_kelvin_range: Optional[Tuple[float, float]] = None
    overhead_intensity_range: Optional[Tuple[float, float]] = None
    under_shelf_strip_prob: Optional[float] = None


class EnvironmentPresetConfig(BaseModel):
    name: str
    environment_name: str = "default"
    description: str = ""
    room: EnvironmentRoomConfig = Field(default_factory=EnvironmentRoomConfig)
    shelf: ShelfGeometryConfig
    materials: EnvironmentMaterialsConfig
    lighting_override: Optional[LightingOverrideConfig] = None
    clutter_multiplier: float = Field(1.0, ge=0.0)


class WeightedEnvironmentConfig(BaseModel):
    environment_name: str = "default"
    shelf_name: str = "default"
    preset_name: str = "default"
    preset: EnvironmentPresetConfig
    weight: float = Field(..., gt=0.0)


class CameraRandomizationConfig(BaseModel):
    fov_deg_range: Tuple[float, float]
    distance_m_range: Tuple[float, float]
    azimuth_deg_range: Tuple[float, float]
    elevation_deg_range: Tuple[float, float]
    roll_deg_range: Tuple[float, float]
    look_at_jitter_m: Tuple[float, float, float]


class LightingRandomizationConfig(BaseModel):
    color_temp_kelvin_range: Tuple[float, float]
    overhead_intensity_range: Tuple[float, float]
    under_shelf_strip_prob: float = Field(..., ge=0.0, le=1.0)
    under_shelf_intensity_range: Tuple[float, float]
    ambient_strength_range: Tuple[float, float]
    hdri_dir: Optional[str] = None


class PlacementRandomizationConfig(BaseModel):
    row_alignment_prob: float = Field(..., ge=0.0, le=1.0)
    yaw_jitter_deg_range: Tuple[float, float]
    full_rotation_prob: float = Field(..., ge=0.0, le=1.0)
    lying_flat_prob: float = Field(0.20, ge=0.0, le=1.0)
    side_lying_prob: float = Field(0.15, ge=0.0, le=1.0)
    min_spacing_m: float = Field(..., ge=0.0)
    edge_margin_m: float = Field(..., ge=0.0)
    front_bias: float = Field(..., ge=0.0, le=1.0)


class PostProcessConfig(BaseModel):
    enabled: bool = True
    white_balance_shift_prob: float = Field(0.5, ge=0.0, le=1.0)
    white_balance_kelvin_delta: Tuple[float, float] = (-500.0, 500.0)
    gaussian_noise_sigma_range: Tuple[float, float] = (0.0, 6.0)
    motion_blur_prob: float = Field(0.15, ge=0.0, le=1.0)
    motion_blur_kernel_range: Tuple[int, int] = (3, 5)
    jpeg_compression_prob: float = Field(0.45, ge=0.0, le=1.0)
    jpeg_quality_range: Tuple[int, int] = (72, 96)
    brightness_jitter: Tuple[float, float] = (0.9, 1.12)
    contrast_jitter: Tuple[float, float] = (0.9, 1.15)


class RandomizationConfig(BaseModel):
    camera: CameraRandomizationConfig
    lighting: LightingRandomizationConfig
    placement: PlacementRandomizationConfig
    postprocess: PostProcessConfig


class AnnotationFormatsConfig(BaseModel):
    yolo: bool = True
    coco: bool = True
    instance_masks: bool = True


class AnnotationFilteringConfig(BaseModel):
    min_visibility_ratio: float = Field(0.15, ge=0.0, le=1.0)
    min_bbox_area_px: int = Field(144, ge=1)
    min_bbox_side_px: int = Field(8, ge=1)
    clip_boxes_to_image: bool = True


class CocoExportConfig(BaseModel):
    # RLE preserves exact pixels, holes and thin structures. Polygon export is
    # retained for consumers that explicitly require vector contours.
    segmentation_mode: Literal["rle", "polygon"] = "rle"
    include_polygons: bool = True
    polygon_simplify_epsilon: float = Field(1.5, ge=0.0)


class MaskExportConfig(BaseModel):
    save_color_preview: bool = True


class QCOverlayConfig(BaseModel):
    enabled: bool = True
    max_samples_per_split: int = Field(12, ge=0)
    draw_masks: bool = True
    draw_bboxes: bool = True
    draw_labels: bool = True


class AnnotationsConfig(BaseModel):
    formats: AnnotationFormatsConfig
    filtering: AnnotationFilteringConfig
    coco: CocoExportConfig = Field(default_factory=CocoExportConfig)
    masks: MaskExportConfig = Field(default_factory=MaskExportConfig)
    qc_overlays: QCOverlayConfig = Field(default_factory=QCOverlayConfig)


class CameraCalibrationConfig(BaseModel):
    """Pinhole camera intrinsics at a declared calibration resolution."""
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fx: float = Field(..., gt=0.0)
    fy: float = Field(..., gt=0.0)
    cx: float = Field(..., ge=0.0)
    cy: float = Field(..., ge=0.0)

    @validator("cx")
    def _cx_within_image(cls, value: float, values: dict) -> float:
        if "width" in values and value > values["width"]:
            raise ValueError("cx must not exceed calibration width")
        return value

    @validator("cy")
    def _cy_within_image(cls, value: float, values: dict) -> float:
        if "height" in values and value > values["height"]:
            raise ValueError("cy must not exceed calibration height")
        return value


class PipelineConfig(BaseModel):
    project_name: str
    output_dir: str
    config_root: str
    runtime: RuntimeConfig
    models: ModelsConfig
    randomization: RandomizationConfig
    annotations: AnnotationsConfig
    environments: List[WeightedEnvironmentConfig] = Field(..., min_items=1)
    camera_calibration: Optional[CameraCalibrationConfig] = None

    def class_map(self) -> Dict[int, str]:
        return {m.class_id: m.name for m in self.models.target_models}
