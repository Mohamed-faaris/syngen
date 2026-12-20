"""Compile existing ScenePlan + normalized meshes into the SynGen USD profile."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from syngen.assets.gltf_loader import LoadedMesh
from syngen.placement.layout import ScenePlan


class USDCompileError(RuntimeError):
    pass


def _usd():
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
    except ImportError as exc:
        raise USDCompileError(
            "USD compilation requires OpenUSD Python bindings (pxr). "
            "Install a platform-compatible OpenUSD runtime."
        ) from exc
    return Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade


def compile_scene_plan(plan: ScenePlan, loaded_targets: Dict[str, LoadedMesh],
                       loaded_distractors: Dict[str, LoadedMesh], output_path: Path,
                       *, overwrite: bool = False) -> Path:
    """Write one renderer-neutral USD stage; source assets remain externally referenced
    only by provenance metadata because the current compiler expands normalized meshes.
    """
    Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade = _usd()
    from syngen.backends.scene import collect_drawables

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise USDCompileError("Refusing to overwrite existing USD file: {}".format(destination))

    stage = Usd.Stage.CreateNew(str(destination))
    if stage is None:
        raise USDCompileError("OpenUSD could not create {}".format(destination))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/SynGen")
    stage.SetDefaultPrim(root.GetPrim())

    instance_classes = {obj.instance_id: obj.class_id for obj in plan.objects
                        if obj.class_id is not None}
    instance_sources = {obj.instance_id: (obj.model_path or obj.name) for obj in plan.objects}
    drawables = collect_drawables(plan, loaded_targets, loaded_distractors)
    material_cache = {}

    for index, item in enumerate(drawables):
        primitive = item.primitive
        if primitive.texture_rgb is not None:
            raise USDCompileError(
                "USD compiler currently rejects embedded texture pixels rather than "
                "silently dropping them; textured-material authoring is not implemented."
            )
        mesh_path = Sdf.Path("/SynGen/Geometry/Mesh_{:05d}".format(index))
        mesh = UsdGeom.Mesh.Define(stage, mesh_path)
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in primitive.vertices])
        counts = [3] * int(len(primitive.faces))
        indices = [int(v) for face in primitive.faces for v in face]
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        if primitive.normals is not None and len(primitive.normals) == len(primitive.vertices):
            mesh.CreateNormalsAttr([Gf.Vec3f(*map(float, n)) for n in primitive.normals])
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        instance_id = int(item.instance_id)
        mesh.GetPrim().CreateAttribute("syngen:instanceId", Sdf.ValueTypeNames.UInt).Set(instance_id)
        class_id = instance_classes.get(instance_id, 0)
        mesh.GetPrim().CreateAttribute("syngen:classId", Sdf.ValueTypeNames.UInt).Set(int(class_id))
        source_asset = instance_sources.get(instance_id)
        if source_asset:
            mesh.GetPrim().CreateAttribute("syngen:sourceAsset", Sdf.ValueTypeNames.String).Set(str(source_asset))

        key = (tuple(float(v) for v in primitive.base_color_rgb),
               float(primitive.roughness), float(primitive.metallic))
        if key not in material_cache:
            material_path = Sdf.Path("/SynGen/Materials/Material_{:04d}".format(len(material_cache)))
            material = UsdShade.Material.Define(stage, material_path)
            shader = UsdShade.Shader.Define(stage, material_path.AppendPath("PreviewSurface"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*key[0]))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(key[1])
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(key[2])
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            material_cache[key] = material
        UsdShade.MaterialBindingAPI(mesh).Bind(material_cache[key])

    if plan.camera is not None:
        camera = UsdGeom.Camera.Define(stage, "/SynGen/Camera")
        import math
        camera.CreateVerticalApertureAttr(24.0)
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateFocalLengthAttr(12.0 / max(1e-5, math.tan(
            math.radians(float(plan.camera.fov_deg)) * 0.5)))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
        position = Gf.Vec3d(*map(float, plan.camera.position))
        target = Gf.Vec3d(*map(float, plan.camera.look_at))
        view = Gf.Matrix4d(1.0).SetLookAt(position, target, Gf.Vec3d(0.0, 0.0, 1.0))
        camera_xform = UsdGeom.Xformable(camera.GetPrim())
        camera_xform.AddTransformOp().Set(view.GetInverse())

    # Ambient environment illumination and sampled direct light sources.
    dome = UsdLux.DomeLight.Define(stage, "/SynGen/Lighting/Ambient")
    dome.CreateColorAttr(Gf.Vec3f(*map(float, plan.lighting.ambient_rgb)))
    dome.CreateIntensityAttr(float(plan.lighting.ambient_strength))
    if plan.lighting.hdri_path:
        hdri = Path(plan.lighting.hdri_path).expanduser().resolve()
        if not hdri.is_file():
            raise USDCompileError("Configured HDRI does not exist: {}".format(hdri))
        dome.CreateTextureFileAttr(Sdf.AssetPath(str(hdri)))

    for light_index, source in enumerate(plan.lighting.lights):
        light_path = "/SynGen/Lighting/Light_{:03d}".format(light_index)
        if source.kind in {"area_overhead", "strip_undershelf"}:
            light = UsdLux.RectLight.Define(stage, light_path)
            light.CreateWidthAttr(0.65 if source.kind == "area_overhead" else 0.8)
            light.CreateHeightAttr(0.35 if source.kind == "area_overhead" else 0.035)
        else:
            light = UsdLux.SphereLight.Define(stage, light_path)
            light.CreateRadiusAttr(0.08)
        light.CreateColorAttr(Gf.Vec3f(*map(float, source.color_rgb)))
        light.CreateIntensityAttr(float(source.intensity))
        light_xform = UsdGeom.Xformable(light.GetPrim())
        light_xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, source.position)))
        light.GetPrim().CreateAttribute(
            "syngen:direction", Sdf.ValueTypeNames.Vector3f
        ).Set(Gf.Vec3f(*map(float, source.direction)))

    stage.GetRootLayer().customLayerData = {
        "syngen:profileVersion": "1.0",
        "syngen:frameIndex": int(plan.frame_index),
        "syngen:split": str(plan.split),
        "syngen:seed": int(plan.seed),
        "syngen:environment": str(plan.environment_name),
    }
    stage.GetRootLayer().Save()
    return destination



def compile_and_snapshot(plan: ScenePlan, loaded_targets: Dict[str, LoadedMesh],
                         loaded_distractors: Dict[str, LoadedMesh], output_path: Path,
                         snapshot_store: Path, *, overwrite: bool = False):
    """Compile a plan to USD and persist its immutable dependency manifest."""
    from syngen.scene_snapshot import SnapshotManager

    usd_path = compile_scene_plan(
        plan, loaded_targets, loaded_distractors, output_path, overwrite=overwrite
    )
    manager = SnapshotManager(snapshot_store)
    return manager.create(
        usd_path,
        random_seed=int(plan.seed),
        metadata={
            "frame_index": int(plan.frame_index),
            "split": str(plan.split),
            "environment": str(plan.environment_name),
        },
    )
