"""Compatibility facade for the lightweight renderer (PyRender + software fallback)."""

from __future__ import annotations

import os
import cv2
from typing import Dict, Iterable, Iterator, List

from syngen.assets.gltf_loader import LoadedMesh
from syngen.backends.base import RenderBackend, RenderFrame
from syngen.backends.pyrender import PyRenderBackendRenderer
from syngen.backends.software import _DrawableItem, _SoftwareRasterizer, _box_mesh, _transform_primitive
from syngen.config.schemas import PipelineConfig
from syngen.placement.layout import ScenePlan


class LightweightBackend(RenderBackend):
    """Dual-engine lightweight rasterizer (PyRender EGL/OSMesa + pure-NumPy fallback)."""

    def __init__(
        self,
        cfg: PipelineConfig,
        loaded_targets: Dict[str, LoadedMesh],
        loaded_distractors: Dict[str, LoadedMesh],
    ) -> None:
        super().__init__(cfg, loaded_targets, loaded_distractors)
        self._software = _SoftwareRasterizer()
        self._active_engine = self._select_engine()
        self._pyrender = PyRenderBackendRenderer(cfg, self._software)

    def _select_engine(self) -> str:
        req = self.cfg.runtime.lightweight.engine
        if req == "software":
            return "software"

        # Try PyRender only if trimesh + pyrender are installed and an offscreen GL context works
        if req in ("auto", "pyrender_egl", "pyrender_osmesa"):
            try:
                if req == "pyrender_egl" or (req == "auto" and self.cfg.runtime.device != "cpu"):
                    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
                elif req == "pyrender_osmesa":
                    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
                import pyrender  # noqa: F401
                import trimesh  # noqa: F401

                # Verify offscreen renderer actually initializes on this machine
                r = pyrender.OffscreenRenderer(viewport_width=64, viewport_height=64)
                r.delete()
                return "pyrender"
            except Exception:
                if req in ("pyrender_egl", "pyrender_osmesa"):
                    # Fall back gracefully rather than crashing headless environments
                    return "software"
                return "software"
        return "software"

    def _collect_drawables(self, plan: ScenePlan) -> List[_DrawableItem]:
        items: List[_DrawableItem] = []

        # Shelf structure (instance_id = 0)
        for part in plan.shelf.parts:
            items.append(
                _DrawableItem(
                    primitive=_box_mesh(
                        center=part.center,
                        size=part.size,
                        color_rgb=part.color_rgb,
                        roughness=part.roughness,
                        metallic=part.metallic,
                    ),
                    instance_id=0,
                )
            )

        # Target 3D models & distractors
        for obj in plan.objects:
            if obj.model_path is None and obj.procedural_size is not None:
                sx, sy, sz = obj.procedural_size
                prim = _box_mesh(
                    center=(0.0, 0.0, 0.5 * sz),
                    size=(sx, sy, sz),
                    color_rgb=obj.procedural_color_rgb or (0.9, 0.9, 0.9),
                    roughness=0.55,
                    metallic=0.0,
                )
                items.append(
                    _DrawableItem(
                        primitive=_transform_primitive(prim, obj.position, obj.yaw_rad, 1.0),
                        instance_id=obj.instance_id,
                    )
                )
            else:
                mesh = (
                    self.loaded_targets.get(obj.name)
                    if obj.is_target
                    else self.loaded_distractors.get(obj.name)
                )
                if mesh is None:
                    continue
                for prim in mesh.primitives:
                    items.append(
                        _DrawableItem(
                            primitive=_transform_primitive(
                                prim, obj.position, obj.yaw_rad, obj.pbr_value_scale
                            ),
                            instance_id=obj.instance_id,
                        )
                    )
        return items

    def render_batch(self, plans: Iterable[ScenePlan]) -> Iterator[RenderFrame]:
        lw = self.cfg.runtime.lightweight
        ss = lw.supersample_factor
        w = self.cfg.runtime.resolution.width
        h = self.cfg.runtime.resolution.height

        for plan in plans:
            items = self._collect_drawables(plan)
            if self._active_engine == "pyrender":
                try:
                    yield self._pyrender.render(items, plan)
                    continue
                except Exception:
                    # Graceful fallback when PyOpenGL / EGL fails at texture upload time
                    self._active_engine = "software"

            rgb, mask, unocc = self._software.render(
                items=items,
                plan=plan,
                width=w * ss,
                height=h * ss,
                ao_strength=lw.ambient_occlusion_strength,
                shadow_strength=lw.contact_shadow_strength,
                shadow_radius_px=lw.contact_shadow_radius_px * ss,
            )
            if ss > 1:
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                unocc = {k: max(1, v // (ss * ss)) for k, v in unocc.items()}

            inst_to_cls = {
                o.instance_id: o.class_id
                for o in plan.objects
                if o.is_target and o.class_id is not None
            }
            yield RenderFrame(
                plan=plan,
                rgb=rgb,
                instance_mask=mask,
                instance_to_class=inst_to_cls,
                unoccluded_areas=unocc,
            )
