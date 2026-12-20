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
uniform mat4 u_shadow_mvp;
out vec3 v_world_position;
out vec3 v_world_normal;
out vec2 v_uv;
out vec4 v_shadow_clip;
void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world_position = world.xyz;
    v_world_normal = normalize(mat3(u_model) * in_normal);
    v_uv = in_uv;
    v_shadow_clip = u_shadow_mvp * world;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

_FRAGMENT_SHADER = """#version 330
#define MAX_LIGHTS 16
const float PI = 3.14159265359;
in vec3 v_world_position;
in vec3 v_world_normal;
in vec2 v_uv;
in vec4 v_shadow_clip;
uniform vec3 u_camera_position;
uniform vec3 u_ambient;
uniform int u_light_count;
uniform vec3 u_light_position[MAX_LIGHTS];
uniform vec3 u_light_color[MAX_LIGHTS];
uniform float u_light_intensity[MAX_LIGHTS];
uniform vec3 u_base_color;
uniform float u_roughness;
uniform float u_metallic;
uniform int u_double_sided;
uniform int u_use_texture;
uniform int u_wrap_s;
uniform int u_wrap_t;
uniform sampler2D u_texture;
uniform sampler2D u_env_map;
uniform int u_use_env;
uniform float u_env_strength;
uniform sampler2D u_shadow_map;
uniform int u_shadow_enabled;
uniform vec2 u_shadow_texel;
uniform uint u_instance_id;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uvec4 out_instance;

vec3 srgb_to_linear(vec3 c) {
    vec3 low = c / 12.92;
    vec3 high = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(low, high, step(vec3(0.04045), c));
}

float apply_sampler_wrap(float coord, int mode) {
    if (mode == 33071) return clamp(coord, 0.0, 1.0); // CLAMP_TO_EDGE
    if (mode == 33648) return 1.0 - abs(mod(coord, 2.0) - 1.0); // MIRRORED_REPEAT
    return coord; // REPEAT is handled by the texture wrap state
}

vec2 environment_uv(vec3 d) {
    d = normalize(d);
    return vec2(atan(d.z, d.x) / (2.0 * PI) + 0.5,
                asin(clamp(d.y, -1.0, 1.0)) / PI + 0.5);
}

float distribution_ggx(vec3 n, vec3 h, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndoth = max(dot(n, h), 0.0);
    float ndoth2 = ndoth * ndoth;
    float denom = ndoth2 * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometry_schlick_ggx(float ndotv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-6);
}

float geometry_smith(vec3 n, vec3 v, vec3 l, float roughness) {
    return geometry_schlick_ggx(max(dot(n, v), 0.0), roughness) *
           geometry_schlick_ggx(max(dot(n, l), 0.0), roughness);
}

vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float shadow_visibility(vec3 n, vec3 l) {
    if (u_shadow_enabled == 0 || v_shadow_clip.w <= 0.0) return 1.0;
    vec3 proj = v_shadow_clip.xyz / v_shadow_clip.w;
    proj = proj * 0.5 + 0.5;
    if (proj.x <= 0.0 || proj.x >= 1.0 ||
        proj.y <= 0.0 || proj.y >= 1.0 ||
        proj.z <= 0.0 || proj.z >= 1.0) return 1.0;
    float bias = max(0.0006 * (1.0 - dot(n, l)), 0.00018);
    float visibility = 0.0;
    for (int x = -2; x <= 2; ++x) {
        for (int y = -2; y <= 2; ++y) {
            float closest = texture(u_shadow_map, proj.xy + vec2(x, y) * u_shadow_texel).r;
            visibility += (proj.z - bias <= closest) ? 1.0 : 0.0;
        }
    }
    return visibility / 25.0;
}

vec3 aces_fitted(vec3 x) {
    x = max(x, vec3(0.0));
    return clamp((x * (2.51 * x + 0.03)) /
                 (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 n = normalize(v_world_normal);
    if (u_double_sided == 1 && !gl_FrontFacing) n = -n;
    vec3 v = normalize(u_camera_position - v_world_position);
    vec3 albedo = u_base_color;
    if (u_use_texture == 1) {
        vec2 uv = vec2(
            apply_sampler_wrap(v_uv.x, u_wrap_s),
            apply_sampler_wrap(v_uv.y, u_wrap_t)
        );
        albedo *= srgb_to_linear(texture(u_texture, uv).rgb);
    }

    float roughness = clamp(u_roughness, 0.045, 1.0);
    float metallic = clamp(u_metallic, 0.0, 1.0);
    float ndotv = max(dot(n, v), 0.001);
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    vec3 direct = vec3(0.0);

    for (int i = 0; i < u_light_count; ++i) {
        vec3 delta = u_light_position[i] - v_world_position;
        float distance2 = max(dot(delta, delta), 0.025);
        vec3 l = normalize(delta);
        vec3 h = normalize(v + l);
        float ndotl = max(dot(n, l), 0.0);
        if (ndotl <= 0.0) continue;

        vec3 radiance = u_light_color[i] * (u_light_intensity[i] / distance2);
        float d = distribution_ggx(n, h, roughness);
        float g = geometry_smith(n, v, l, roughness);
        vec3 f = fresnel_schlick(max(dot(h, v), 0.0), f0);
        vec3 specular = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-5);
        vec3 kd = (vec3(1.0) - f) * (1.0 - metallic);
        vec3 diffuse = kd * albedo / PI;

        float visibility = (i == 0) ? shadow_visibility(n, l) : 1.0;
        direct += (diffuse + specular) * radiance * ndotl * visibility;
    }

    vec3 ambient = albedo * u_ambient;
    if (u_use_env == 1) {
        vec3 irradiance = textureLod(u_env_map, environment_uv(n), 4.0).rgb;
        vec3 reflected = reflect(-v, n);
        vec3 env_specular = textureLod(
            u_env_map, environment_uv(reflected), roughness * 5.0
        ).rgb;
        vec3 f_ambient = fresnel_schlick(ndotv, f0);
        ambient = albedo * irradiance * (1.0 - metallic) * (u_env_strength * 0.55);
        ambient += env_specular * f_ambient * (u_env_strength * 0.38);
        ambient += albedo * u_ambient * 0.18;
    }

    vec3 linear_color = direct + ambient;
    vec3 mapped = aces_fitted(linear_color);
    vec3 display_color = pow(mapped, vec3(1.0 / 2.2));
    out_color = vec4(display_color, 1.0);
    out_instance = uvec4(u_instance_id, 0u, 0u, 1u);
}
"""

_DEPTH_VERTEX_SHADER = """#version 330
in vec3 in_position;
uniform mat4 u_light_mvp;
void main() {
    gl_Position = u_light_mvp * vec4(in_position, 1.0);
}
"""

_DEPTH_FRAGMENT_SHADER = """#version 330
void main() { }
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


def _light_view_matrix(position, direction) -> np.ndarray:
    """OpenGL view matrix for a spotlight aimed along a world-space direction."""
    pos = np.asarray(position, dtype=np.float32)
    forward = np.asarray(direction, dtype=np.float32)
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, up)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    true_up = np.cross(right, forward)
    true_up /= max(float(np.linalg.norm(true_up)), 1e-8)

    view = np.eye(4, dtype=np.float32)
    view[0, :3] = right
    view[1, :3] = true_up
    view[2, :3] = -forward
    view[:3, 3] = -view[:3, :3] @ pos
    return view


def _moderngl_texture_filters(moderngl, min_filter: int, mag_filter: int):
    """Map glTF/OpenGL sampler enums to ModernGL minification/magnification filters."""
    min_map = {
        9728: moderngl.NEAREST,
        9729: moderngl.LINEAR,
        9984: moderngl.NEAREST_MIPMAP_NEAREST,
        9985: moderngl.LINEAR_MIPMAP_NEAREST,
        9986: moderngl.NEAREST_MIPMAP_LINEAR,
        9987: moderngl.LINEAR_MIPMAP_LINEAR,
    }
    mag_map = {
        9728: moderngl.NEAREST,
        9729: moderngl.LINEAR,
    }
    if min_filter not in min_map:
        raise ValueError(f"Unsupported glTF minification filter enum: {min_filter}")
    if mag_filter not in mag_map:
        raise ValueError(f"Unsupported glTF magnification filter enum: {mag_filter}")
    return min_map[min_filter], mag_map[mag_filter]


def _perspective_shadow_matrix(fov_deg: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.deg2rad(fov_deg) * 0.5)
    projection = np.zeros((4, 4), dtype=np.float32)
    projection[0, 0] = f
    projection[1, 1] = f
    projection[2, 2] = -(far + near) / (far - near)
    projection[2, 3] = -(2.0 * far * near) / (far - near)
    projection[3, 2] = -1.0
    return projection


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
        self._depth_program = self._ctx.program(
            vertex_shader=_DEPTH_VERTEX_SHADER,
            fragment_shader=_DEPTH_FRAGMENT_SHADER,
        )
        self._shadow_size = 1024
        self._shadow_depth = self._ctx.depth_texture((self._shadow_size, self._shadow_size))
        self._shadow_depth.filter = (self._moderngl.NEAREST, self._moderngl.NEAREST)
        self._shadow_depth.repeat_x = False
        self._shadow_depth.repeat_y = False
        self._shadow_framebuffer = self._ctx.framebuffer(depth_attachment=self._shadow_depth)
        self._environment_cache = {}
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

    def _load_environment_texture(self, path: Optional[str]):
        """Upload a linear HDR equirectangular environment and cache its mip chain."""
        if not path:
            return None
        if path in self._environment_cache:
            return self._environment_cache[path]
        import cv2

        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f"Could not load HDR environment map: {path}")
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        image = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)
        image = np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=32.0, neginf=0.0)
        image = np.maximum(image, 0.0)
        image = np.flipud(image).astype(np.float16, copy=False)
        texture = self._ctx.texture(
            (image.shape[1], image.shape[0]),
            3,
            image.tobytes(),
            dtype="f2",
            alignment=1,
        )
        texture.repeat_x = True
        texture.repeat_y = False
        texture.build_mipmaps()
        texture.filter = (
            self._moderngl.LINEAR_MIPMAP_LINEAR,
            self._moderngl.LINEAR,
        )
        self._environment_cache[path] = texture
        return texture

    @staticmethod
    def _expand_lights(lighting):
        """Sample broad sources as multiple points to soften their PBR response."""
        positions, colors, intensities = [], [], []
        for light in lighting.lights:
            x, y, z = [float(v) for v in light.position]
            color = tuple(float(v) for v in light.color_rgb)
            if light.kind == "area_overhead":
                for dx, dy in (
                    (-0.22, -0.12),
                    (0.22, -0.12),
                    (-0.22, 0.12),
                    (0.22, 0.12),
                ):
                    positions.append((x + dx, y + dy, z))
                    colors.append(color)
                    intensities.append(float(light.intensity) * 4.0 / 4.0)
            elif light.kind == "strip_undershelf":
                for dx in (-0.34, 0.0, 0.34):
                    positions.append((x + dx, y, z))
                    colors.append(color)
                    intensities.append(float(light.intensity) * 2.0 / 3.0)
            else:
                positions.append((x, y, z))
                colors.append(color)
                intensities.append(float(light.intensity) * 2.0)

        return (
            np.asarray(positions[:16], dtype=np.float32).reshape((-1, 3)),
            np.asarray(colors[:16], dtype=np.float32).reshape((-1, 3)),
            np.asarray(intensities[:16], dtype=np.float32),
        )

    def _draw_shadow_primitive(self, item: _DrawableItem, light_mvp: np.ndarray) -> None:
        prim: MeshPrimitive = item.primitive
        vertices = prim.vertices.astype(np.float32, copy=False)
        indices = prim.faces.astype(np.uint32, copy=False).reshape(-1)
        vbo = self._ctx.buffer(vertices.tobytes())
        ibo = self._ctx.buffer(indices.tobytes())
        vao = self._ctx.vertex_array(
            self._depth_program,
            [(vbo, "3f", "in_position")],
            index_buffer=ibo,
            index_element_size=4,
        )
        try:
            self._depth_program["u_light_mvp"].write(light_mvp.T.astype("f4").tobytes())
            vao.render(mode=self._moderngl.TRIANGLES)
        finally:
            vao.release()
            vbo.release()
            ibo.release()

    def _draw_primitive(
        self,
        item: _DrawableItem,
        camera_position: np.ndarray,
        mvp: np.ndarray,
        lighting,
        light_positions: np.ndarray,
        light_colors: np.ndarray,
        light_intensities: np.ndarray,
        shadow_mvp: np.ndarray,
        env_texture,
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
            self._program["u_shadow_mvp"].write(shadow_mvp.T.astype("f4").tobytes())
            self._program["u_camera_position"].value = tuple(float(v) for v in camera_position)
            ambient = (
                np.asarray(lighting.ambient_rgb, dtype=np.float32)
                * max(float(lighting.ambient_strength), 0.04)
                * 0.12
            )
            self._program["u_ambient"].value = tuple(float(v) for v in ambient)

            light_pos = np.zeros((16, 3), dtype=np.float32)
            light_col = np.zeros((16, 3), dtype=np.float32)
            light_power = np.zeros(16, dtype=np.float32)
            count = min(len(light_positions), 16)
            if count:
                light_pos[:count] = light_positions[:count]
                light_col[:count] = light_colors[:count]
                light_power[:count] = light_intensities[:count]
            self._program["u_light_count"].value = count
            self._program["u_light_position"].write(light_pos.tobytes())
            self._program["u_light_color"].write(light_col.tobytes())
            self._program["u_light_intensity"].write(light_power.tobytes())

            self._program["u_base_color"].value = tuple(float(v) for v in prim.base_color_rgb)
            self._program["u_roughness"].value = float(prim.roughness)
            self._program["u_metallic"].value = float(prim.metallic)
            self._program["u_double_sided"].value = int(prim.double_sided)
            self._program["u_instance_id"].value = int(item.instance_id)
            self._program["u_use_texture"].value = 0
            if prim.texture_rgb is not None and prim.uvs is not None:
                # Keep the decoded glTF image row order. With the shared glTF
                # UV convention (v=0 at the first image row), the first uploaded
                # row is sampled at v=0 by OpenGL. Flipping here inverted labels
                # and selected the opposite side of the packaging atlas.
                tex_data = np.ascontiguousarray(prim.texture_rgb, dtype=np.uint8)
                texture = self._ctx.texture(
                    (tex_data.shape[1], tex_data.shape[0]),
                    3,
                    tex_data.tobytes(),
                    dtype="f1",
                    alignment=1,
                )
                min_filter, mag_filter = _moderngl_texture_filters(
                    self._moderngl,
                    int(prim.texture_min_filter),
                    int(prim.texture_mag_filter),
                )
                if int(prim.texture_min_filter) in (9984, 9985, 9986, 9987):
                    texture.build_mipmaps()
                texture.filter = (min_filter, mag_filter)
                # Mirrored repeat is emulated in the shader; clamp uses GL's
                # edge clamp. Standard repeat is native GL_REPEAT.
                texture.repeat_x = prim.texture_wrap_s == 10497
                texture.repeat_y = prim.texture_wrap_t == 10497
                texture.use(location=0)
                self._program["u_texture"].value = 0
                self._program["u_wrap_s"].value = int(prim.texture_wrap_s)
                self._program["u_wrap_t"].value = int(prim.texture_wrap_t)
                self._program["u_use_texture"].value = 1

            self._program["u_use_env"].value = 1 if env_texture is not None else 0
            self._program["u_env_strength"].value = float(
                np.clip(lighting.ambient_strength * 1.5, 0.08, 0.38)
            )
            if env_texture is not None:
                env_texture.use(location=1)
                self._program["u_env_map"].value = 1

            shadow_enabled = shadow_mvp is not None
            self._program["u_shadow_enabled"].value = int(shadow_enabled)
            self._program["u_shadow_texel"].value = (
                1.0 / self._shadow_size,
                1.0 / self._shadow_size,
            )
            self._shadow_depth.use(location=2)
            self._program["u_shadow_map"].value = 2
            if prim.double_sided:
                self._ctx.disable(self._moderngl.CULL_FACE)
            else:
                self._ctx.enable(self._moderngl.CULL_FACE)
            vao.render(mode=self._moderngl.TRIANGLES)
        finally:
            # _render_one expects back-face culling enabled for subsequent
            # one-sided meshes; two-sided material handling is per primitive.
            self._ctx.enable(self._moderngl.CULL_FACE)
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

        _w2c, camera_to_world, _intrinsics = _camera_matrices(plan.camera, width, height)
        view = np.linalg.inv(camera_to_world).astype(np.float32)
        projection = _projection_matrix(plan.camera, width, height, near, far)
        mvp = projection @ view
        camera_position = np.asarray(plan.camera.position, dtype=np.float32)

        items = collect_drawables(plan, self.loaded_targets, self.loaded_distractors)
        light_positions, light_colors, light_intensities = self._expand_lights(plan.lighting)
        env_texture = self._load_environment_texture(plan.lighting.hdri_path)

        # Render a real depth shadow map from the same overhead key light used
        # by the scene plan. A broad 86-degree frustum covers the shelf bays.
        shadow_mvp = np.eye(4, dtype=np.float32)
        shadow_enabled = False
        key_light = next(
            (light for light in plan.lighting.lights if light.kind == "area_overhead"),
            None,
        )
        if key_light is not None:
            light_near, light_far = 0.08, 8.0
            light_view = _light_view_matrix(key_light.position, key_light.direction)
            light_projection = _perspective_shadow_matrix(86.0, light_near, light_far)
            shadow_mvp = light_projection @ light_view
            self._shadow_framebuffer.use()
            self._ctx.viewport = (0, 0, self._shadow_size, self._shadow_size)
            self._ctx.enable(self._moderngl.DEPTH_TEST)
            self._ctx.disable(self._moderngl.CULL_FACE)
            self._shadow_framebuffer.clear(depth=1.0)
            for item in items:
                self._draw_shadow_primitive(item, shadow_mvp)
            self._ctx.finish()
            shadow_enabled = True

        self._framebuffer.use()
        self._ctx.viewport = (0, 0, width, height)
        self._ctx.enable(self._moderngl.DEPTH_TEST | self._moderngl.CULL_FACE)
        self._ctx.front_face = "ccw"
        self._ctx.cull_face = "back"
        # Use a restrained neutral studio background; the real HDRI contributes
        # through the PBR environment sampler on visible material surfaces.
        bg = np.asarray(plan.lighting.ambient_rgb, dtype=np.float32) * 0.30 + 0.43
        bg = np.clip(bg, 0.0, 0.92)
        self._framebuffer.clear(
            float(bg[0]),
            float(bg[1]),
            float(bg[2]),
            1.0,
            depth=1.0,
        )
        self._instance_ids.write(
            bytes(width * height * 4 * np.dtype(np.uint32).itemsize),
            alignment=1,
        )

        for item in items:
            self._draw_primitive(
                item,
                camera_position,
                mvp,
                plan.lighting,
                light_positions,
                light_colors,
                light_intensities,
                shadow_mvp if shadow_enabled else np.eye(4, dtype=np.float32),
                env_texture,
            )

        self._ctx.finish()
        rgb = np.frombuffer(
            self._framebuffer.read(attachment=0, components=3, dtype="f1", alignment=1),
            dtype=np.uint8,
        ).reshape(height, width, 3)
        raw_ids = self._framebuffer.read(attachment=1, components=4, dtype="u4", alignment=1)
        ids_rgba = np.frombuffer(raw_ids, dtype=np.uint32).reshape(height, width, 4)
        instance_mask = ids_rgba[:, :, 0].copy()
        depth_raw = np.frombuffer(
            self._depth.read(alignment=1),
            dtype=np.float32,
        ).reshape(height, width)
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
            min(0.45, lw.ambient_occlusion_strength * 0.65),
            lw.contact_shadow_strength * 0.12,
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
            depth_m=depth_m.astype(np.float32, copy=False),
            metadata={"depth_units": "meters", "depth_background": 0.0},
        )

    def render_batch(self, plans: Iterable[ScenePlan]) -> Iterator[RenderFrame]:
        for plan in plans:
            yield self._render_one(plan)

    def close(self) -> None:
        self._release_framebuffer()
        for texture in getattr(self, "_environment_cache", {}).values():
            texture.release()
        self._environment_cache = {}
        for resource_name in ("_shadow_framebuffer", "_shadow_depth", "_depth_program", "_program"):
            resource = getattr(self, resource_name, None)
            if resource is not None:
                resource.release()
                setattr(self, resource_name, None)
        if getattr(self, "_ctx", None) is not None:
            self._ctx.release()
            self._ctx = None
