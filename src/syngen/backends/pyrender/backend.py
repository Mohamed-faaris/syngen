"""PyRender off-screen renderer, isolated from backend selection and scene preparation."""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from syngen.backends.base import RenderFrame
from syngen.backends.software.rasterizer import _DrawableItem, _SoftwareRasterizer, _camera_matrices
from syngen.config.schemas import PipelineConfig
from syngen.placement.layout import ScenePlan


class PyRenderBackendRenderer:
    """Owns PyRender scene construction and GPU resource lifetime."""

    def __init__(self, cfg: PipelineConfig, software: _SoftwareRasterizer) -> None:
        self.cfg = cfg
        self._software = software

    def render(self, items: List[_DrawableItem], plan: ScenePlan) -> RenderFrame:
        import pyrender
        import trimesh

        assert plan.camera is not None
        w = self.cfg.runtime.resolution.width
        h = self.cfg.runtime.resolution.height
        _w2c, c2w_gl, _intr = _camera_matrices(plan.camera, w, h)

        # Pyrender exposes a metallic/roughness PBR shader, but does not provide
        # a Cycles-style world shader. Keep a neutral bright retail-world fill and
        # let a shadowed key light provide most of the directional contrast.
        bg = np.array([0.78, 0.80, 0.83, 1.0], dtype=np.float32)
        amb = (
            np.array(plan.lighting.ambient_rgb, dtype=np.float32)
            * max(float(plan.lighting.ambient_strength), 0.08)
            * 0.55
        )
        scene = pyrender.Scene(bg_color=bg, ambient_light=amb)

        fx, fy, cx, cy = plan.camera.intrinsics(w, h)
        camera = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy)
        scene.add(camera, pose=c2w_gl)

        shadow_key_added = False
        for light in plan.lighting.lights:
            light_position = np.asarray(light.position, dtype=np.float32)
            light_color = np.asarray(light.color_rgb, dtype=np.float32)
            if light.kind == "area_overhead" and not shadow_key_added:
                # Approximate the large overhead panel with one broad spot source.
                # PyRender supports spot-light shadow maps; PointLight shadows are
                # not implemented in PyRender 0.1.45.
                direction = np.asarray(light.direction, dtype=np.float32)
                direction /= max(float(np.linalg.norm(direction)), 1e-8)
                up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                right = np.cross(direction, up)
                if np.linalg.norm(right) < 1e-6:
                    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                    right = np.cross(direction, up)
                right /= max(float(np.linalg.norm(right)), 1e-8)
                light_up = np.cross(right, direction)
                light_up /= max(float(np.linalg.norm(light_up)), 1e-8)
                l_pose = np.eye(4, dtype=np.float32)
                l_pose[:3, 0] = right
                l_pose[:3, 1] = light_up
                l_pose[:3, 2] = -direction
                l_pose[:3, 3] = light_position
                scene.add(
                    pyrender.SpotLight(
                        color=light_color,
                        intensity=max(60.0, float(light.intensity) * 95.0),
                        innerConeAngle=0.42,
                        outerConeAngle=0.88,
                        range=6.0,
                    ),
                    pose=l_pose,
                )
                shadow_key_added = True
            else:
                l_pose = np.eye(4, dtype=np.float32)
                l_pose[:3, 3] = light_position
                scale = 18.0 if light.kind == "fill" else 9.0
                scene.add(
                    pyrender.PointLight(
                        color=light_color,
                        intensity=max(2.0, float(light.intensity) * scale),
                        range=5.0,
                    ),
                    pose=l_pose,
                )

        id_to_node = {}
        for idx, item in enumerate(items):
            p = item.primitive
            tmesh = trimesh.Trimesh(vertices=p.vertices, faces=p.faces, vertex_normals=p.normals, process=False)
            if p.texture_rgb is not None and p.uvs is not None:
                # Preserve the original glTF sampler. Passing a PIL image alone
                # silently replaced min/mag filtering and wrapping with PyRender
                # defaults, even when the GLB explicitly requested mipmapped filtering.
                sampler = pyrender.Sampler(
                    magFilter=p.texture_mag_filter,
                    minFilter=p.texture_min_filter,
                    wrapS=p.texture_wrap_s,
                    wrapT=p.texture_wrap_t,
                )
                base_texture = pyrender.Texture(
                    source=p.texture_rgb,
                    source_channels="RGB",
                    sampler=sampler,
                )
                mat = pyrender.MetallicRoughnessMaterial(
                    baseColorTexture=base_texture,
                    baseColorFactor=[*p.base_color_rgb, 1.0],
                    roughnessFactor=p.roughness,
                    metallicFactor=p.metallic,
                    doubleSided=p.double_sided,
                )
                tmesh.visual = trimesh.visual.TextureVisuals(uv=p.uvs)
            else:
                mat = pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[*p.base_color_rgb, 1.0],
                    roughnessFactor=p.roughness,
                    metallicFactor=p.metallic,
                    doubleSided=p.double_sided,
                )
            # Preserve interpolated vertex normals for curved packaging and fruit.
            pmesh = pyrender.Mesh.from_trimesh(tmesh, material=mat, smooth=True)
            node = scene.add(pmesh, name=f"item_{idx}")
            if item.instance_id > 0:
                id_to_node[node] = item.instance_id

        renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
        try:
            render_flags = (
                pyrender.RenderFlags.SHADOWS_SPOT
                if shadow_key_added
                else pyrender.RenderFlags.NONE
            )
            rgb, depth = renderer.render(scene, flags=render_flags)
            # Render exact instance ID segmentation using flat colors per node
            color_map = {}
            for node, iid in id_to_node.items():
                r_c = (iid >> 8) & 0xFF
                g_c = iid & 0xFF
                color_map[node] = np.array([r_c, g_c, 0], dtype=np.uint8)
            seg_rgb, _ = renderer.render(
                scene,
                flags=pyrender.RenderFlags.SEG,
                seg_node_map=color_map,
            )
            instance_mask = (seg_rgb[:, :, 0].astype(np.uint16) << 8) | seg_rgb[:, :, 1].astype(np.uint16)
        finally:
            renderer.delete()

        lw = self.cfg.runtime.lightweight
        rgb = self._software._apply_contact_shadows_and_ao(
            rgb,
            np.where(depth > 0, depth, np.inf),
            instance_mask,
            min(0.55, lw.ambient_occlusion_strength * 0.75),
            lw.contact_shadow_strength * 0.20,
            lw.contact_shadow_radius_px,
        )
        inst_to_cls = {o.instance_id: o.class_id for o in plan.objects if o.is_target and o.class_id is not None}
        return RenderFrame(
            plan=plan, rgb=rgb, instance_mask=instance_mask, instance_to_class=inst_to_cls,
            depth_m=np.where(depth > 0, depth, np.inf).astype(np.float32),
        )
