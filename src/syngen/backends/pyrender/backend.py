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

        bg = np.array([*plan.lighting.ambient_rgb, 1.0], dtype=np.float32) * 0.92
        amb = np.array(plan.lighting.ambient_rgb, dtype=np.float32) * plan.lighting.ambient_strength
        scene = pyrender.Scene(bg_color=bg, ambient_light=amb)

        camera = pyrender.PerspectiveCamera(yfov=math.radians(plan.camera.fov_deg), aspectRatio=w / h)
        scene.add(camera, pose=c2w_gl)

        for light in plan.lighting.lights:
            l_pose = np.eye(4, dtype=np.float32)
            l_pose[:3, 3] = np.array(light.position, dtype=np.float32)
            scene.add(
                pyrender.PointLight(color=np.array(light.color_rgb), intensity=light.intensity * 4.5),
                pose=l_pose,
            )

        id_to_node = {}
        for idx, item in enumerate(items):
            p = item.primitive
            tmesh = trimesh.Trimesh(vertices=p.vertices, faces=p.faces, vertex_normals=p.normals, process=False)
            if p.texture_rgb is not None and p.uvs is not None:
                from PIL import Image

                mat = pyrender.MetallicRoughnessMaterial(
                    baseColorTexture=Image.fromarray(p.texture_rgb),
                    baseColorFactor=[*p.base_color_rgb, 1.0],
                    roughnessFactor=p.roughness,
                    metallicFactor=p.metallic,
                )
                tmesh.visual = trimesh.visual.TextureVisuals(uv=p.uvs)
            else:
                mat = pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[*p.base_color_rgb, 1.0],
                    roughnessFactor=p.roughness,
                    metallicFactor=p.metallic,
                )
            pmesh = pyrender.Mesh.from_trimesh(tmesh, material=mat, smooth=False)
            node = scene.add(pmesh, name=f"item_{idx}")
            if item.instance_id > 0:
                id_to_node[node] = item.instance_id

        renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
        try:
            rgb, depth = renderer.render(scene)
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
            lw.ambient_occlusion_strength,
            lw.contact_shadow_strength,
            lw.contact_shadow_radius_px,
        )
        inst_to_cls = {o.instance_id: o.class_id for o in plan.objects if o.is_target and o.class_id is not None}
        return RenderFrame(plan=plan, rgb=rgb, instance_mask=instance_mask, instance_to_class=inst_to_cls)
