"""Headless ModernGL renderer with RGB, metric depth, and integer instance IDs."""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, Optional, Tuple

import numpy as np

from syngen.assets.gltf_loader import LoadedMesh, MeshPrimitive
from syngen.backends.base import RenderBackend, RenderFrame
from syngen.backends.scene import collect_drawables
from syngen.backends.software.rasterizer import _DrawableItem, _SoftwareRasterizer, _camera_matrices
from syngen.config.schemas import PipelineConfig
from syngen.placement.layout import ScenePlan


_VERTEX_SHADER = """#version 330
in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;
uniform mat4 u_mvp;
uniform mat4 u_model;
out vec3 v_world_position;
out vec3 v_world_normal;
out vec2 v_uv;
void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world_position = world.xyz;
    v_world_normal = normalize(mat3(u_model) * in_normal);
    v_uv = in_uv;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

_FRAGMENT_SHADER = """#version 330
#define MAX_LIGHTS 8
in vec3 v_world_position;
in vec3 v_world_normal;
in vec2 v_uv;
uniform vec3 u_camera_position;
uniform vec3 u_ambient;
uniform int u_light_count;
uniform vec3 u_light_position[MAX_LIGHTS];
uniform vec3 u_light_color[MAX_LIGHTS];
uniform float u_light_intensity[MAX_LIGHTS];
uniform vec3 u_base_color;
uniform float u_roughness;
uniform float u_metallic;
uniform int u_use_texture;
uniform sampler2D u_texture;
uniform uint u_instance_id;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uvec4 out_instance;
void main() {
    vec3 n = normalize(v_world_normal);
    vec3 view_dir = normalize(u_camera_position - v_world_position);
    vec3 albedo = u_base_color;
    if (u_use_texture == 1) {
        albedo *= texture(u_texture, v_uv).rgb;
    }
    vec3 lit = albedo * u_ambient;
    float spec_power = mix(48.0, 4.0, clamp(u_roughness, 0.0, 1.0));
    float spec_scale = (1.0 - u_roughness) * (0.25 + 0.55 * u_metallic);
    for (int i = 0; i < u_light_count; ++i) {
        vec3 delta = u_light_position[i] - v_world_position;
        float dist = max(length(delta), 0.0001);
        vec3 l = delta / dist;
        float attenuation = 1.0 / (1.0 + 0.18 * dist * dist);
        float ndotl = max(dot(n, l), 0.0);
        vec3 half_dir = normalize(l + view_dir);
        float spec = pow(max(dot(n, half_dir), 0.0), spec_power) * spec_scale;
        lit += albedo * u_light_color[i] * u_light_intensity[i] *
               attenuation * (ndotl * 0.65 + spec);
    }
    out_color = vec4(clamp(lit, 0.0, 1.0), 1.0);
    out_instance = uvec4(u_instance_id, 0u, 0u, 1u);
}
"""


def _projection_matrix(camera, width: int, height: int, near: float, far: float) -> np.ndarray:
    """Build an OpenGL projection matrix matching the software renderer's centered FOV camera."""
    fy = 0.5 * height / np.tan(np.deg2rad(camera.fov_deg) * 0.5)
    fx = fy
    cx, cy = width * 0.5, height * 0.5
    projection = np.zeros((4, 4), dtype=np.float32)
    projection[0, 0] = 2.0 * fx / width
    projection[0, 2] = 1.0 - 2.0 * cx / width
    projection[1, 1] = 2.0 * fy / height
    projection[1, 2] = 2.0 * cy / height - 1.0
    projection[2, 2] = -(far + near) / (far - near)
    projection[2, 3] = -(2.0 * far * near) / (far - near)
    projection[3, 2] = -1.0
    return projection


def _depth_to_meters(depth_buffer: np.ndarray, near: float, far: float) -> np.ndarray:
    z_ndc = depth_buffer * 2.0 - 1.0
    denom = far + near - z_ndc * (far - near)
    depth = (2.0 * near * far) / np.maximum(denom, 1e-8)
    depth[depth_buffer >= 1.0] = np.inf
    return depth.astype(np.float32)


class ModernGLBackend(RenderBackend):
    """ModernGL/EGL backend. GPU context and framebuffer are reused across frames."""

    def __init__(
        self,
        cfg: PipelineConfig,
        loaded_targets: Dict[str, LoadedMesh],
        loaded_distractors: Dict[str, LoadedMesh],
    ) -> None:
        super().__init__(cfg, loaded_targets, loaded_distractors)
        try:
            import moderngl
        except ImportError as exc:
            raise RuntimeError(
                "ModernGL backend requested but dependencies are missing. "
                "Install with: pip install -e '.[moderngl]'"
            ) from exc

        self._moderngl = moderngl
        self._ctx = moderngl.create_standalone_context(
            require=330,
            backend=cfg.runtime.moderngl.backend,
        )
        self.renderer_info = {
            "vendor": self._ctx.info.get("GL_VENDOR", "unknown"),
            "renderer": self._ctx.info.get("GL_RENDERER", "unknown"),
            "version": self._ctx.info.get("GL_VERSION", "unknown"),
        }
        if cfg.runtime.moderngl.require_hardware:
            renderer = str(self.renderer_info["renderer"]).lower()
            software_renderers = (
                "llvmpipe",
                "softpipe",
                "swrast",
                "lavapipe",
                "software rasterizer",
            )
            if any(token in renderer for token in software_renderers):
                self._ctx.release()
                raise RuntimeError(f"Hardware renderer required; EGL selected software renderer: {renderer}")

        self._program = self._ctx.program(
            vertex_shader=_VERTEX_SHADER,
            fragment_shader=_FRAGMENT_SHADER,
        )
        self._software_post = _SoftwareRasterizer()
        self._framebuffer = None
        self._color = None
        self._instance_ids = None
        self._depth = None
        self._size: Optional[Tuple[int, int]] = None

    def _ensure_framebuffer(self, width: int, height: int) -> None:
        if self._size == (width, height):
            return
        self._release_framebuffer()
        self._color = self._ctx.texture((width, height), 4, dtype="f1")
        self._instance_ids = self._ctx.texture((width, height), 4, dtype="u4")
        self._depth = self._ctx.depth_texture((width, height))
        self._framebuffer = self._ctx.framebuffer(
            color_attachments=[self._color, self._instance_ids],
            depth_attachment=self._depth,
        )
        self._size = (width, height)

    def _release_framebuffer(self) -> None:
        for resource in (self._framebuffer, self._color, self._instance_ids, self._depth):
            if resource is not None:
                resource.release()
        self._framebuffer = self._color = self._instance_ids = self._depth = None
        self._size = None

    def _draw_primitive(
        self,
        item: _DrawableItem,
        camera_position: np.ndarray,
        mvp: np.ndarray,
        lighting,
    ) -> None:
        prim: MeshPrimitive = item.primitive
        vertices = prim.vertices.astype(np.float32, copy=False)
        normals = prim.normals.astype(np.float32, copy=False)
        if prim.uvs is None:
            uvs = np.zeros((len(vertices), 2), dtype=np.float32)
        else:
            uvs = prim.uvs.astype(np.float32, copy=False)
        indices = prim.faces.astype(np.uint32, copy=False).reshape(-1)
        interleaved = np.concatenate([vertices, normals, uvs], axis=1).astype("f4", copy=False)
        vbo = self._ctx.buffer(interleaved.tobytes())
        ibo = self._ctx.buffer(indices.tobytes())
        vao = self._ctx.vertex_array(
            self._program,
            [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_uv")],
            index_buffer=ibo,
            index_element_size=4,
        )
        texture = None
        try:
            self._program["u_mvp"].write(mvp.T.astype("f4").tobytes())
            self._program["u_model"].write(np.eye(4, dtype=np.float32).T.tobytes())
            self._program["u_camera_position"].value = tuple(float(v) for v in camera_position)
            self._program["u_ambient"].value = tuple(
                float(v) for v in np.asarray(lighting.ambient_rgb, dtype=np.float32) * lighting.ambient_strength
            )
            lights = lighting.lights[:8]
            light_positions = np.zeros((8, 3), dtype=np.float32)
            light_colors = np.zeros((8, 3), dtype=np.float32)
            light_intensities = np.zeros(8, dtype=np.float32)
            for idx, light in enumerate(lights):
                light_positions[idx] = light.position
                light_colors[idx] = light.color_rgb
                light_intensities[idx] = light.intensity
            self._program["u_light_count"].value = len(lights)
            self._program["u_light_position"].write(light_positions.tobytes())
            self._program["u_light_color"].write(light_colors.tobytes())
            self._program["u_light_intensity"].write(light_intensities.tobytes())

            self._program["u_base_color"].value = tuple(float(v) for v in prim.base_color_rgb)
            self._program["u_roughness"].value = float(prim.roughness)
            self._program["u_metallic"].value = float(prim.metallic)
            self._program["u_instance_id"].value = int(item.instance_id)
            self._program["u_use_texture"].value = 0
            if prim.texture_rgb is not None and prim.uvs is not None:
                tex_data = np.flipud(prim.texture_rgb).astype(np.uint8, copy=False)
                texture = self._ctx.texture(
                    (tex_data.shape[1], tex_data.shape[0]),
                    3,
                    tex_data.tobytes(),
                    dtype="f1",
                )
                texture.filter = (self._moderngl.LINEAR, self._moderngl.LINEAR)
                texture.repeat_x = True
                texture.repeat_y = True
                texture.use(location=0)
                self._program["u_texture"].value = 0
                self._program["u_use_texture"].value = 1
            vao.render(mode=self._moderngl.TRIANGLES)
        finally:
            vao.release()
            vbo.release()
            ibo.release()
            if texture is not None:
                texture.release()

    def _render_one(self, plan: ScenePlan) -> RenderFrame:
        if plan.camera is None:
            raise ValueError("ScenePlan camera is required for ModernGL rendering")
        width = self.cfg.runtime.resolution.width
        height = self.cfg.runtime.resolution.height
        near, far = 0.05, 100.0
        self._ensure_framebuffer(width, height)
        self._framebuffer.use()
        self._ctx.viewport = (0, 0, width, height)
        self._ctx.enable(self._moderngl.DEPTH_TEST | self._moderngl.CULL_FACE)
        self._ctx.front_face = "ccw"
        self._ctx.cull_face = "back"
        bg = np.clip(np.asarray(plan.lighting.ambient_rgb) * 0.92, 0.0, 1.0)
        self._framebuffer.clear(float(bg[0]), float(bg[1]), float(bg[2]), 1.0, depth=1.0)
        # Integer color attachments require an explicit integer-format clear.
        self._instance_ids.write(bytes(width * height * 4 * np.dtype(np.uint32).itemsize), alignment=1)

        _w2c, camera_to_world, _intrinsics = _camera_matrices(plan.camera, width, height)
        view = np.linalg.inv(camera_to_world).astype(np.float32)
        projection = _projection_matrix(plan.camera, width, height, near, far)
        mvp = projection @ view
        camera_position = np.asarray(plan.camera.position, dtype=np.float32)

        items = collect_drawables(plan, self.loaded_targets, self.loaded_distractors)
        for item in items:
            self._draw_primitive(item, camera_position, mvp, plan.lighting)

        self._ctx.finish()
        rgb = np.frombuffer(
            self._framebuffer.read(attachment=0, components=3, dtype="f1", alignment=1),
            dtype=np.uint8,
        ).reshape(height, width, 3)
        raw_ids = self._framebuffer.read(attachment=1, components=4, dtype="u4", alignment=1)
        ids_rgba = np.frombuffer(raw_ids, dtype=np.uint32).reshape(height, width, 4)
        instance_mask = ids_rgba[:, :, 0].copy()
        depth_raw = np.frombuffer(self._depth.read(alignment=1), dtype=np.float32).reshape(height, width)
        # OpenGL framebuffer origin is bottom-left; SynGen arrays use top-left.
        rgb = np.flipud(rgb).copy()
        instance_mask = np.flipud(instance_mask).copy()
        depth_m = _depth_to_meters(np.flipud(depth_raw).copy(), near, far)
        if int(instance_mask.max(initial=0)) > np.iinfo(np.uint16).max:
            raise ValueError("Instance IDs exceed the current uint16 annotation export limit (65535)")

        lw = self.cfg.runtime.lightweight
        rgb = self._software_post._apply_contact_shadows_and_ao(
            rgb,
            depth_m,
            instance_mask,
            lw.ambient_occlusion_strength,
            lw.contact_shadow_strength,
            lw.contact_shadow_radius_px,
        )
        instance_to_class = {
            obj.instance_id: obj.class_id
            for obj in plan.objects
            if obj.is_target and obj.class_id is not None
        }
        return RenderFrame(
            plan=plan,
            rgb=rgb.copy(),
            instance_mask=instance_mask.astype(np.uint16, copy=False),
            instance_to_class=instance_to_class,
            unoccluded_areas=None,
        )

    def render_batch(self, plans: Iterable[ScenePlan]) -> Iterator[RenderFrame]:
        for plan in plans:
            yield self._render_one(plan)

    def close(self) -> None:
        self._release_framebuffer()
        if getattr(self, "_program", None) is not None:
            self._program.release()
            self._program = None
        if getattr(self, "_ctx", None) is not None:
            self._ctx.release()
            self._ctx = None
