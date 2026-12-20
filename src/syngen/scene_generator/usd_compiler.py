"""Compile existing ScenePlan + normalized meshes into the SynGen USD profile."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional
import hashlib
import os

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
                       *, overwrite: bool = False,
                       texture_root: Optional[Path] = None) -> Path:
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
    texture_dir = (Path(texture_root).expanduser().resolve() if texture_root is not None
                   else destination.parent / (destination.stem + ".textures"))

    def save_texture(data, label):
        if data is None:
            return None, None
        array = np.asarray(data)
        if array.dtype != np.uint8 or array.ndim not in (2, 3):
            raise USDCompileError("{} texture must be uint8 HxW or HxWxC".format(label))
        digest = hashlib.sha256()
        digest.update(np.asarray(array.shape, dtype=np.uint32).tobytes())
        digest.update(array.tobytes())
        hexdigest = digest.hexdigest()
        texture_dir.mkdir(parents=True, exist_ok=True)
        texture_path = texture_dir / (hexdigest + ".png")
        if not texture_path.exists():
            Image.fromarray(array).save(texture_path)
        return texture_path, hexdigest

    for index, item in enumerate(drawables):
        primitive = item.primitive
        texture_path = None
        texture_hash = None
        alpha_path = None
        alpha_hash = None
        normal_path = None
        normal_hash = None
        mr_path = None
        mr_hash = None
        occlusion_path = None
        occlusion_hash = None
        emissive_path = None
        emissive_hash = None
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
            srgb = texture.astype(np.float32) / 255.0
            low = srgb <= 0.04045
            linear = np.where(low, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
            factor = np.asarray(primitive.base_color_rgb, dtype=np.float32).reshape(1, 1, 3)
            linear *= factor
            srgb_out = np.where(linear <= 0.0031308, linear * 12.92,
                                1.055 * np.power(np.maximum(linear, 0.0), 1.0 / 2.4) - 0.055)
            texture = np.clip(np.rint(srgb_out * 255.0), 0, 255).astype(np.uint8)
            texture_path, texture_hash = save_texture(texture, "base color")
        if primitive.texture_alpha is not None:
            alpha = np.asarray(primitive.texture_alpha, dtype=np.float32)
            alpha = np.clip(np.rint(alpha * float(primitive.base_color_alpha)), 0, 255).astype(np.uint8)
            alpha_path, alpha_hash = save_texture(alpha, "base color alpha")
        if primitive.normal_texture_rgb is not None:
            if primitive.uvs is None:
                raise USDCompileError("Normal map requires per-vertex UV coordinates")
            normal = np.asarray(primitive.normal_texture_rgb, dtype=np.float32) / 127.5 - 1.0
            normal[:, :, :2] *= float(primitive.normal_texture_scale)
            normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-8)
            normal_encoded = np.clip(np.rint((normal + 1.0) * 127.5), 0, 255).astype(np.uint8)
            normal_path, normal_hash = save_texture(normal_encoded, "normal")
        if primitive.metallic_roughness_texture_rgb is not None:
            if primitive.uvs is None:
                raise USDCompileError("Metallic-roughness map requires per-vertex UV coordinates")
            mr = np.asarray(primitive.metallic_roughness_texture_rgb, dtype=np.float32).copy()
            mr[:, :, 1] = np.clip(mr[:, :, 1] * float(primitive.roughness), 0, 255)
            mr[:, :, 2] = np.clip(mr[:, :, 2] * float(primitive.metallic), 0, 255)
            mr_path, mr_hash = save_texture(np.rint(mr).astype(np.uint8), "metallic roughness")
        if primitive.occlusion_texture_rgb is not None:
            if primitive.uvs is None:
                raise USDCompileError("Occlusion map requires per-vertex UV coordinates")
            occ = np.asarray(primitive.occlusion_texture_rgb, dtype=np.float32).copy()
            strength = float(primitive.occlusion_strength)
            occ[:, :, 0] = 255.0 * (1.0 - strength) + occ[:, :, 0] * strength
            occlusion_path, occlusion_hash = save_texture(np.rint(np.clip(occ, 0, 255)).astype(np.uint8), "occlusion")
        if primitive.emissive_texture_rgb is not None:
            if primitive.uvs is None:
                raise USDCompileError("Emissive map requires per-vertex UV coordinates")
            em = np.asarray(primitive.emissive_texture_rgb, dtype=np.float32) / 255.0
            low = em <= 0.04045
            em_linear = np.where(low, em / 12.92, ((em + 0.055) / 1.055) ** 2.4)
            em_linear *= np.asarray(primitive.emissive_factor, dtype=np.float32).reshape(1, 1, 3)
            em_srgb = np.where(em_linear <= 0.0031308, em_linear * 12.92,
                               1.055 * np.power(np.maximum(em_linear, 0.0), 1.0 / 2.4) - 0.055)
            emissive_path, emissive_hash = save_texture(
                np.clip(np.rint(em_srgb * 255.0), 0, 255).astype(np.uint8), "emissive")
        if primitive.texture_rgb is not None or any((normal_path, mr_path, occlusion_path, emissive_path)):
            if primitive.uvs is None or len(primitive.uvs) != len(primitive.vertices):
                raise USDCompileError("All USD material maps require one UV coordinate per mesh vertex")
            if not np.isfinite(np.asarray(primitive.uvs, dtype=np.float32)).all():
                raise USDCompileError("Texture UV coordinates must be finite")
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

        wrap_s = int(primitive.texture_wrap_s) if texture_path is not None else 10497
        wrap_t = int(primitive.texture_wrap_t) if texture_path is not None else 10497
        key = (
            tuple(float(v) for v in primitive.base_color_rgb),
            float(primitive.roughness), float(primitive.metallic),
            texture_hash, alpha_hash, normal_hash, mr_hash, occlusion_hash, emissive_hash,
            wrap_s, wrap_t, float(primitive.base_color_alpha), str(primitive.alpha_mode),
            float(primitive.alpha_cutoff), float(primitive.normal_texture_scale),
            float(primitive.occlusion_strength), tuple(float(v) for v in primitive.emissive_factor),
        )
        if key not in material_cache:
            material_path = Sdf.Path("/SynGen/Materials/Material_{:04d}".format(len(material_cache)))
            material = UsdShade.Material.Define(stage, material_path)
            shader = UsdShade.Shader.Define(stage, material_path.AppendPath("PreviewSurface"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(1.0, 1.0, 1.0) if texture_path is not None else Gf.Vec3f(*key[0]))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(key[1])
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(key[2])
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*key[16]))
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(
                1.0 if key[12] == "OPAQUE" else key[11])
            shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(
                key[13] if key[12] == "MASK" else 0.0)

            reader = None
            if any((texture_path, alpha_path, normal_path, mr_path, occlusion_path, emissive_path)):
                reader = UsdShade.Shader.Define(stage, material_path.AppendPath("PrimvarReader"))
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                reader.CreateOutput("result", Sdf.ValueTypeNames.TexCoord2f)

            def texture_node(label, path, color_space="raw"):
                node = UsdShade.Shader.Define(stage, material_path.AppendPath(label))
                node.CreateIdAttr("UsdUVTexture")
                node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                    Sdf.AssetPath(Path(os.path.relpath(path, destination.parent)).as_posix()))
                node.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
                wrap = {10497: "repeat", 33071: "clamp", 33648: "mirror"}
                node.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap.get(key[9], "repeat"))
                node.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap.get(key[10], "repeat"))
                node.CreateInput("st", Sdf.ValueTypeNames.TexCoord2f).ConnectToSource(
                    reader.ConnectableAPI(), "result")
                for output_name, output_type in (("rgb", Sdf.ValueTypeNames.Float3),
                                                 ("r", Sdf.ValueTypeNames.Float),
                                                 ("g", Sdf.ValueTypeNames.Float),
                                                 ("b", Sdf.ValueTypeNames.Float),
                                                 ("a", Sdf.ValueTypeNames.Float)):
                    node.CreateOutput(output_name, output_type)
                return node

            if texture_path is not None:
                base = texture_node("BaseColorTexture", texture_path, "sRGB")
                shader.GetInput("diffuseColor").ConnectToSource(base.ConnectableAPI(), "rgb")
            if alpha_path is not None and key[12] != "OPAQUE":
                alpha = texture_node("AlphaTexture", alpha_path, "raw")
                shader.GetInput("opacity").ConnectToSource(alpha.ConnectableAPI(), "r")
            elif key[12] != "OPAQUE":
                shader.GetInput("opacity").Set(key[11])
            if mr_path is not None:
                mr_node = texture_node("MetallicRoughnessTexture", mr_path, "raw")
                shader.GetInput("roughness").ConnectToSource(mr_node.ConnectableAPI(), "g")
                shader.GetInput("metallic").ConnectToSource(mr_node.ConnectableAPI(), "b")
            if normal_path is not None:
                normal_node = texture_node("NormalTexture", normal_path, "raw")
                shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                    normal_node.ConnectableAPI(), "rgb")
                shader.GetPrim().CreateAttribute(
                    "syngen:normalTextureScale", Sdf.ValueTypeNames.Float).Set(key[14])
            if occlusion_path is not None:
                occlusion_node = texture_node("OcclusionTexture", occlusion_path, "raw")
                shader.CreateInput("occlusion", Sdf.ValueTypeNames.Float).ConnectToSource(
                    occlusion_node.ConnectableAPI(), "r")
                shader.GetPrim().CreateAttribute(
                    "syngen:occlusionStrength", Sdf.ValueTypeNames.Float).Set(key[15])
            if emissive_path is not None:
                emissive_node = texture_node("EmissiveTexture", emissive_path, "sRGB")
                shader.GetInput("emissiveColor").ConnectToSource(
                    emissive_node.ConnectableAPI(), "rgb")
            shader.GetPrim().CreateAttribute(
                "syngen:alphaMode", Sdf.ValueTypeNames.Token).Set(key[12])
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            material_cache[key] = material
        mesh.GetPrim().CreateAttribute(
            "syngen:alphaMode", Sdf.ValueTypeNames.Token).Set(str(primitive.alpha_mode))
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
                         snapshot_store: Path, *, overwrite: bool = False,
                         texture_root: Optional[Path] = None):
    """Compile a plan to USD and persist its immutable dependency manifest."""
    from syngen.scene_snapshot import SnapshotManager

    usd_path = compile_scene_plan(
        plan, loaded_targets, loaded_distractors, output_path,
        overwrite=overwrite, texture_root=texture_root,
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
