"""Compile existing ScenePlan + normalized meshes into the SynGen USD profile."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional
import hashlib

import numpy as np
from PIL import Image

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
    texture_dir = destination.parent / (destination.stem + ".textures")

    for index, item in enumerate(drawables):
        primitive = item.primitive
        texture_path = None
        texture_hash = None
        if primitive.texture_rgb is not None:
            if primitive.uvs is None:
                raise USDCompileError("A textured primitive must provide per-vertex UV coordinates")
            texture = np.asarray(primitive.texture_rgb)
            if texture.ndim != 3 or texture.shape[2] not in (3, 4) or texture.dtype != np.uint8:
                raise USDCompileError("USD base-color textures must be uint8 HxWx3 or HxWx4 images")
            if len(primitive.uvs) != len(primitive.vertices):
                raise USDCompileError("Texture UV count must match mesh vertex count")
            if not np.isfinite(np.asarray(primitive.uvs, dtype=np.float32)).all():
                raise USDCompileError("Texture UV coordinates must be finite")
            texture = texture[:, :, :3]
            # glTF baseColorFactor multiplies in linear light, not directly in sRGB.
            srgb = texture.astype(np.float32) / 255.0
            low = srgb <= 0.04045
            linear = np.where(low, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
            factor = np.asarray(primitive.base_color_rgb, dtype=np.float32).reshape(1, 1, 3)
            linear *= factor
            linear = np.maximum(linear, 0.0)
            srgb_out = np.where(
                linear <= 0.0031308,
                linear * 12.92,
                1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
            )
            texture = np.clip(np.rint(srgb_out * 255.0), 0, 255).astype(np.uint8)
            digest = hashlib.sha256()
            digest.update(np.asarray(texture.shape, dtype=np.uint32).tobytes())
            digest.update(texture.tobytes())
            texture_hash = digest.hexdigest()
            texture_dir.mkdir(parents=True, exist_ok=True)
            texture_path = texture_dir / (texture_hash + ".png")
            if not texture_path.exists():
                Image.fromarray(texture, mode="RGB").save(texture_path)
        mesh_path = Sdf.Path("/SynGen/Geometry/Mesh_{:05d}".format(index))
        mesh = UsdGeom.Mesh.Define(stage, mesh_path)
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in primitive.vertices])
        counts = [3] * int(len(primitive.faces))
        indices = [int(v) for face in primitive.faces for v in face]
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        UsdGeom.Gprim(mesh).CreateDoubleSidedAttr(bool(primitive.double_sided))
        if primitive.normals is not None and len(primitive.normals) == len(primitive.vertices):
            mesh.CreateNormalsAttr([Gf.Vec3f(*map(float, n)) for n in primitive.normals])
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        if primitive.texture_rgb is not None:
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            )
            st.Set([Gf.Vec2f(float(uv[0]), float(uv[1])) for uv in primitive.uvs])

        instance_id = int(item.instance_id)
        mesh.GetPrim().CreateAttribute("syngen:instanceId", Sdf.ValueTypeNames.UInt).Set(instance_id)
        class_id = instance_classes.get(instance_id, 0)
        mesh.GetPrim().CreateAttribute("syngen:classId", Sdf.ValueTypeNames.UInt).Set(int(class_id))
        source_asset = instance_sources.get(instance_id)
        if source_asset:
            mesh.GetPrim().CreateAttribute("syngen:sourceAsset", Sdf.ValueTypeNames.String).Set(str(source_asset))

        wrap_s = int(primitive.texture_wrap_s) if texture_path is not None else None
        wrap_t = int(primitive.texture_wrap_t) if texture_path is not None else None
        key = (tuple(float(v) for v in primitive.base_color_rgb),
               float(primitive.roughness), float(primitive.metallic), texture_hash, wrap_s, wrap_t)
        if key not in material_cache:
            material_path = Sdf.Path("/SynGen/Materials/Material_{:04d}".format(len(material_cache)))
            material = UsdShade.Material.Define(stage, material_path)
            shader = UsdShade.Shader.Define(stage, material_path.AppendPath("PreviewSurface"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*key[0]))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(key[1])
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(key[2])
            if texture_path is not None:
                reader = UsdShade.Shader.Define(stage, material_path.AppendPath("PrimvarReader"))
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                reader.CreateOutput("result", Sdf.ValueTypeNames.TexCoord2f)
                texture_shader = UsdShade.Shader.Define(stage, material_path.AppendPath("BaseColorTexture"))
                texture_shader.CreateIdAttr("UsdUVTexture")
                texture_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                    Sdf.AssetPath(texture_path.relative_to(destination.parent).as_posix())
                )
                texture_shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                wrap = {10497: "repeat", 33071: "clamp", 33648: "mirror"}
                texture_shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(
                    wrap.get(key[4], "repeat"))
                texture_shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(
                    wrap.get(key[5], "repeat"))
                texture_shader.CreateInput("st", Sdf.ValueTypeNames.TexCoord2f).ConnectToSource(
                    reader.ConnectableAPI(), "result")
                texture_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                shader.GetInput("diffuseColor").ConnectToSource(
                    texture_shader.ConnectableAPI(), "rgb")
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            material_cache[key] = material
        UsdShade.MaterialBindingAPI(mesh).Bind(material_cache[key])

    if plan.camera is not None:
        camera = UsdGeom.Camera.Define(stage, "/SynGen/Camera")
        import math
        if any(value is not None for value in (plan.camera.fx, plan.camera.fy, plan.camera.cx, plan.camera.cy)):
            if not plan.camera.calibration_width or not plan.camera.calibration_height:
                raise USDCompileError("Calibrated USD camera requires calibration_width and calibration_height")
            fx, fy, cx, cy = plan.camera.intrinsics(
                int(plan.camera.calibration_width), int(plan.camera.calibration_height))
            sensor_width_mm = 36.0
            focal_length_mm = fx * sensor_width_mm / float(plan.camera.calibration_width)
            sensor_height_mm = focal_length_mm * float(plan.camera.calibration_height) / fy
            camera.CreateHorizontalApertureAttr(sensor_width_mm)
            camera.CreateVerticalApertureAttr(sensor_height_mm)
            camera.CreateFocalLengthAttr(focal_length_mm)
            camera.CreateHorizontalApertureOffsetAttr((cx - plan.camera.calibration_width * 0.5) * sensor_width_mm / plan.camera.calibration_width)
            camera.CreateVerticalApertureOffsetAttr((plan.camera.calibration_height * 0.5 - cy) * sensor_height_mm / plan.camera.calibration_height)
        else:
            camera.CreateVerticalApertureAttr(24.0)
            camera.CreateHorizontalApertureAttr(36.0)
            camera.CreateFocalLengthAttr(12.0 / max(1e-5, math.tan(
                math.radians(float(plan.camera.fov_deg)) * 0.5)))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
        position = Gf.Vec3d(*map(float, plan.camera.position))
        target = Gf.Vec3d(*map(float, plan.camera.look_at))
        forward = np.asarray(plan.camera.look_at, dtype=np.float64) - np.asarray(plan.camera.position, dtype=np.float64)
        forward /= max(float(np.linalg.norm(forward)), 1e-12)
        world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-8:
            right = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        right /= max(float(np.linalg.norm(right)), 1e-12)
        up = np.cross(right, forward)
        up /= max(float(np.linalg.norm(up)), 1e-12)
        roll = math.radians(float(plan.camera.roll_deg))
        up = -right * math.sin(roll) + up * math.cos(roll)
        view = Gf.Matrix4d(1.0).SetLookAt(
            position, target, Gf.Vec3d(*map(float, up))
        )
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
