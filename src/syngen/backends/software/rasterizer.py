"""Renderer-independent geometry helpers and the NumPy/OpenCV software rasterizer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from syngen.assets.gltf_loader import MeshPrimitive
from syngen.placement.layout import CameraPose, ScenePlan


def _box_mesh(
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    color_rgb: Tuple[float, float, float],
    roughness: float = 0.5,
    metallic: float = 0.0,
) -> MeshPrimitive:
    """Create an axis-aligned box MeshPrimitive with outward face normals."""
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    # 24 vertices (4 per face) so each face has crisp flat normals
    face_specs = [
        # +Z top
        ([(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], (0, 0, 1)),
        # -Z bottom
        ([(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)], (0, 0, -1)),
        # +Y front
        ([(-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz)], (0, 1, 0)),
        # -Y back
        ([(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (hx, -hy, hz)], (0, -1, 0)),
        # +X right
        ([(hx, hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (hx, hy, hz)], (1, 0, 0)),
        # -X left
        ([(-hx, -hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (-hx, -hy, hz)], (-1, 0, 0)),
    ]
    verts: List[Tuple[float, float, float]] = []
    norms: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    for corners, n in face_specs:
        base = len(verts)
        for vx, vy, vz in corners:
            verts.append((vx + cx, vy + cy, vz + cz))
            norms.append(n)
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))

    return MeshPrimitive(
        vertices=np.array(verts, dtype=np.float32),
        faces=np.array(faces, dtype=np.int32),
        normals=np.array(norms, dtype=np.float32),
        base_color_rgb=color_rgb,
        roughness=roughness,
        metallic=metallic,
    )


def _euler_xyz_matrix(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Return Blender-compatible XYZ Euler rotation for column-vector transforms."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float32)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float32)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return rz @ ry @ rx


def _transform_primitive_group(
    primitives: List[MeshPrimitive],
    position: Tuple[float, float, float],
    yaw_rad: float,
    value_scale: float = 1.0,
    roll_rad: float = 0.0,
    pitch_rad: float = 0.0,
) -> List[MeshPrimitive]:
    """Transform all mesh primitives as one imported Blender object/pivot group."""
    if not primitives:
        return []
    rot = _euler_xyz_matrix(roll_rad, pitch_rad, yaw_rad)
    all_rotated = np.concatenate([prim.vertices @ rot.T for prim in primitives], axis=0)
    bounds_min = all_rotated.min(axis=0)
    bounds_max = all_rotated.max(axis=0)
    px, py, pz = (float(v) for v in position)
    translation = np.array([
        px - 0.5 * (bounds_min[0] + bounds_max[0]),
        py - 0.5 * (bounds_min[1] + bounds_max[1]),
        pz - bounds_min[2],
    ], dtype=np.float32)
    transformed = []
    for prim in primitives:
        vertices = prim.vertices @ rot.T + translation[None, :]
        normals = prim.normals @ rot.T
        base_rgb = tuple(float(np.clip(ch * value_scale, 0.0, 1.0)) for ch in prim.base_color_rgb)
        texture = prim.texture_rgb
        if texture is not None and abs(value_scale - 1.0) > 1e-3:
            texture = np.clip(texture.astype(np.float32) * value_scale, 0, 255).astype(np.uint8)
        transformed.append(MeshPrimitive(
            vertices=vertices,
            faces=prim.faces,
            normals=normals,
            uvs=prim.uvs,
            base_color_rgb=base_rgb,
            texture_rgb=texture,
            texture_alpha=prim.texture_alpha,
            normal_texture_rgb=prim.normal_texture_rgb,
            metallic_roughness_texture_rgb=prim.metallic_roughness_texture_rgb,
            occlusion_texture_rgb=prim.occlusion_texture_rgb,
            emissive_texture_rgb=prim.emissive_texture_rgb,
            emissive_factor=prim.emissive_factor,
            base_color_alpha=prim.base_color_alpha,
            alpha_mode=prim.alpha_mode,
            alpha_cutoff=prim.alpha_cutoff,
            double_sided=prim.double_sided,
            normal_texture_scale=prim.normal_texture_scale,
            occlusion_strength=prim.occlusion_strength,
            roughness=prim.roughness,
            metallic=prim.metallic,
            texture_min_filter=prim.texture_min_filter,
            texture_mag_filter=prim.texture_mag_filter,
            texture_wrap_s=prim.texture_wrap_s,
            texture_wrap_t=prim.texture_wrap_t,
        ))
    return transformed


def _transform_primitive(
    prim: MeshPrimitive,
    position: Tuple[float, float, float],
    yaw_rad: float,
    value_scale: float = 1.0,
    roll_rad: float = 0.0,
    pitch_rad: float = 0.0,
) -> MeshPrimitive:
    """Apply Blender-compatible XYZ Euler rotation and ground-pivot placement.

    ScenePlan positions describe the bottom-centre placement of an object. Blender
    rotates the imported model around its origin, then offsets the pivot so the
    rotated world-space bounding box rests on that position. Reproduce that exact
    operation here; yaw-only transforms silently break masks for lying/tilted items.
    """
    rot = _euler_xyz_matrix(roll_rad, pitch_rad, yaw_rad)
    rotated = prim.vertices @ rot.T
    bounds_min = rotated.min(axis=0)
    bounds_max = rotated.max(axis=0)
    px, py, pz = (float(v) for v in position)
    translation = np.array([
        px - 0.5 * (bounds_min[0] + bounds_max[0]),
        py - 0.5 * (bounds_min[1] + bounds_max[1]),
        pz - bounds_min[2],
    ], dtype=np.float32)
    v = rotated + translation[None, :]
    n = prim.normals @ rot.T
    base_rgb = tuple(float(np.clip(ch * value_scale, 0.0, 1.0)) for ch in prim.base_color_rgb)
    tex = prim.texture_rgb
    if tex is not None and abs(value_scale - 1.0) > 1e-3:
        tex = np.clip(tex.astype(np.float32) * value_scale, 0, 255).astype(np.uint8)
    return MeshPrimitive(
        vertices=v,
        faces=prim.faces,
        normals=n,
        uvs=prim.uvs,
        base_color_rgb=base_rgb,
        texture_rgb=tex,
        texture_alpha=prim.texture_alpha,
        normal_texture_rgb=prim.normal_texture_rgb,
        metallic_roughness_texture_rgb=prim.metallic_roughness_texture_rgb,
        occlusion_texture_rgb=prim.occlusion_texture_rgb,
        emissive_texture_rgb=prim.emissive_texture_rgb,
        emissive_factor=prim.emissive_factor,
        base_color_alpha=prim.base_color_alpha,
        alpha_mode=prim.alpha_mode,
        alpha_cutoff=prim.alpha_cutoff,
        double_sided=prim.double_sided,
        normal_texture_scale=prim.normal_texture_scale,
        occlusion_strength=prim.occlusion_strength,
        roughness=prim.roughness,
        metallic=prim.metallic,
        texture_min_filter=prim.texture_min_filter,
        texture_mag_filter=prim.texture_mag_filter,
        texture_wrap_s=prim.texture_wrap_s,
        texture_wrap_t=prim.texture_wrap_t,
    )


def _sample_texture_bilinear(
    texture: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    wrap_s: int = 10497,
    wrap_t: int = 10497,
) -> np.ndarray:
    """Bilinearly sample a top-left-origin glTF texture using its sampler wrap modes."""
    tex_h, tex_w = texture.shape[:2]
    # glTF normalized UVs address texel centres at (i + 0.5) / size.
    x = np.asarray(u, dtype=np.float32) * tex_w - 0.5
    y = np.asarray(v, dtype=np.float32) * tex_h - 0.5
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)

    def indices(index: np.ndarray, size: int, mode: int) -> np.ndarray:
        if mode == 33071:  # GL_CLAMP_TO_EDGE
            return np.clip(index, 0, size - 1)
        if mode == 33648:  # GL_MIRRORED_REPEAT
            period = max(2 * size, 1)
            wrapped = np.mod(index, period)
            return np.where(wrapped < size, wrapped, period - 1 - wrapped)
        # GL_REPEAT (10497), including the glTF default.
        return np.mod(index, size)

    x0i = indices(x0, tex_w, wrap_s)
    x1i = indices(x0 + 1, tex_w, wrap_s)
    y0i = indices(y0, tex_h, wrap_t)
    y1i = indices(y0 + 1, tex_h, wrap_t)

    c00 = texture[y0i, x0i].astype(np.float32)
    c10 = texture[y0i, x1i].astype(np.float32)
    c01 = texture[y1i, x0i].astype(np.float32)
    c11 = texture[y1i, x1i].astype(np.float32)
    fx = fx[..., None]
    fy = fy[..., None]
    top = c00 * (1.0 - fx) + c10 * fx
    bottom = c01 * (1.0 - fx) + c11 * fx
    return np.clip(top * (1.0 - fy) + bottom * fy, 0.0, 255.0)


def _camera_matrices(
    camera: CameraPose,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return world-to-camera (4x4), camera-to-world (4x4), and intrinsics (fx, fy, cx, cy)."""
    pos = np.array(camera.position, dtype=np.float32)
    target = np.array(camera.look_at, dtype=np.float32)
    forward = target - pos
    forward /= max(float(np.linalg.norm(forward)), 1e-8)

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    # Apply camera roll
    if abs(camera.roll_deg) > 1e-4:
        r = math.radians(camera.roll_deg)
        cr, sr = math.cos(r), math.sin(r)
        right, up = right * cr + up * sr, -right * sr + up * cr

    # Camera space: +X right, -Y up (image down), +Z forward
    w2c = np.eye(4, dtype=np.float32)
    w2c[0, :3] = right
    w2c[1, :3] = -up
    w2c[2, :3] = forward
    w2c[:3, 3] = -w2c[:3, :3] @ pos

    # OpenGL camera-to-world (+X right, +Y up, -Z forward) for PyRender compatibility
    c2w_gl = np.eye(4, dtype=np.float32)
    c2w_gl[:3, 0] = right
    c2w_gl[:3, 1] = up
    c2w_gl[:3, 2] = -forward
    c2w_gl[:3, 3] = pos

    intrinsics = np.asarray(camera.intrinsics(width, height), dtype=np.float32)
    return w2c, c2w_gl, intrinsics


@dataclass
class _DrawableItem:
    primitive: MeshPrimitive
    instance_id: int


class _SoftwareRasterizer:
    """Fast vectorized NumPy/OpenCV triangle rasterizer with PBR-lite shading & contact shadows."""

    def render(
        self,
        items: List[_DrawableItem],
        plan: ScenePlan,
        width: int,
        height: int,
        ao_strength: float,
        shadow_strength: float,
        shadow_radius_px: int,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[int, int], Dict[int, np.ndarray], np.ndarray]:
        assert plan.camera is not None
        w2c, _c2w, (fx, fy, cx, cy) = _camera_matrices(plan.camera, width, height)
        cam_pos = np.array(plan.camera.position, dtype=np.float32)

        # Ambient background tinted by retail lighting Kelvin
        bg_color = np.clip(
            np.array(plan.lighting.ambient_rgb, dtype=np.float32) * 225.0,
            0,
            255,
        ).astype(np.uint8)
        color_buf = np.broadcast_to(bg_color, (height, width, 3)).copy()
        depth_buf = np.full((height, width), np.inf, dtype=np.float32)
        mask_buf = np.zeros((height, width), dtype=np.uint16)

        # Track unoccluded area per target instance_id
        unoccluded_masks: Dict[int, np.ndarray] = {}

        for item in items:
            prim = item.primitive
            verts_w = prim.vertices
            n_verts = len(verts_w)
            verts_h = np.concatenate([verts_w, np.ones((n_verts, 1), dtype=np.float32)], axis=1)
            verts_c = (verts_h @ w2c.T)[:, :3]

            faces = prim.faces
            v0_c = verts_c[faces[:, 0]]
            v1_c = verts_c[faces[:, 1]]
            v2_c = verts_c[faces[:, 2]]

            # Near-plane culling
            valid = (v0_c[:, 2] > 0.05) & (v1_c[:, 2] > 0.05) & (v2_c[:, 2] > 0.05)
            if not np.any(valid):
                continue

            valid_idx = np.nonzero(valid)[0]
            v0_c, v1_c, v2_c = v0_c[valid_idx], v1_c[valid_idx], v2_c[valid_idx]
            f_valid = faces[valid_idx]

            # Project to pixel coordinates
            u0 = fx * v0_c[:, 0] / v0_c[:, 2] + cx
            v0 = fy * v0_c[:, 1] / v0_c[:, 2] + cy
            u1 = fx * v1_c[:, 0] / v1_c[:, 2] + cx
            v1 = fy * v1_c[:, 1] / v1_c[:, 2] + cy
            u2 = fx * v2_c[:, 0] / v2_c[:, 2] + cx
            v2 = fy * v2_c[:, 1] / v2_c[:, 2] + cy

            # Compute world face centroids & normals for lighting
            v0_w = verts_w[f_valid[:, 0]]
            v1_w = verts_w[f_valid[:, 1]]
            v2_w = verts_w[f_valid[:, 2]]
            centroids_w = (v0_w + v1_w + v2_w) / 3.0
            face_n = np.cross(v1_w - v0_w, v2_w - v0_w)
            fn_len = np.linalg.norm(face_n, axis=1, keepdims=True)
            face_n = face_n / np.where(fn_len < 1e-8, 1.0, fn_len)

            # Respect glTF material.doubleSided. Thin snack packaging and
            # printed cartons commonly require both sides to remain visible.
            view_dirs = cam_pos[None, :] - centroids_w
            vd_len = np.linalg.norm(view_dirs, axis=1, keepdims=True)
            view_dirs = view_dirs / np.where(vd_len < 1e-8, 1.0, vd_len)
            view_dot = np.sum(face_n * view_dirs, axis=1)
            if prim.double_sided:
                back_faces = view_dot < 0.0
                face_n[back_faces] *= -1.0
                facing = np.ones(len(valid_idx), dtype=bool)
            else:
                facing = view_dot > -0.05

            # Precompute Blinn-Phong lighting factor per face
            ambient = np.array(plan.lighting.ambient_rgb, dtype=np.float32) * (
                plan.lighting.ambient_strength * 0.85
            )
            lit = np.broadcast_to(ambient, (len(valid_idx), 3)).copy()
            spec_power = max(4.0, (1.0 - prim.roughness) * 48.0)
            spec_strength = (1.0 - prim.roughness) * (0.25 + 0.55 * prim.metallic)

            for light in plan.lighting.lights:
                l_pos = np.array(light.position, dtype=np.float32)
                l_vec = l_pos[None, :] - centroids_w
                l_dist = np.linalg.norm(l_vec, axis=1, keepdims=True)
                l_dir = l_vec / np.where(l_dist < 1e-6, 1.0, l_dist)
                attenuation = 1.0 / (1.0 + 0.18 * (l_dist ** 2))
                ndotl = np.clip(np.sum(face_n * l_dir, axis=1, keepdims=True), 0.0, 1.0)
                half_v = l_dir + view_dirs
                hv_len = np.linalg.norm(half_v, axis=1, keepdims=True)
                half_v = half_v / np.where(hv_len < 1e-8, 1.0, hv_len)
                spec = (np.clip(np.sum(face_n * half_v, axis=1, keepdims=True), 0.0, 1.0) ** spec_power) * spec_strength
                l_col = np.array(light.color_rgb, dtype=np.float32)[None, :] * light.intensity
                lit += attenuation * l_col * (ndotl * 0.65 + spec)

            # Sample per-face base color (texture or uniform factor)
            base_col = np.array(prim.base_color_rgb, dtype=np.float32)
            has_tex = prim.texture_rgb is not None and prim.uvs is not None
            tex_h, tex_w = (prim.texture_rgb.shape[0], prim.texture_rgb.shape[1]) if has_tex else (0, 0)

            if item.instance_id > 0 and item.instance_id not in unoccluded_masks:
                unoccluded_masks[item.instance_id] = np.zeros((height, width), dtype=np.uint8)

            # Rasterize each visible triangle with Z-buffer
            for ti in range(len(valid_idx)):
                if not facing[ti]:
                    continue
                x0, y0 = u0[ti], v0[ti]
                x1, y1 = u1[ti], v1[ti]
                x2, y2 = u2[ti], v2[ti]

                min_x = max(0, int(math.floor(min(x0, x1, x2))))
                max_x = min(width - 1, int(math.ceil(max(x0, x1, x2))))
                min_y = max(0, int(math.floor(min(y0, y1, y2))))
                max_y = min(height - 1, int(math.ceil(max(y0, y1, y2))))
                if min_x > max_x or min_y > max_y:
                    continue

                area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
                if abs(area) < 1e-4:
                    continue
                inv_area = 1.0 / area

                xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
                ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
                gx, gy = np.meshgrid(xs, ys)

                w0 = ((x1 - gx) * (y2 - gy) - (y1 - gy) * (x2 - gx)) * inv_area
                w1 = ((x2 - gx) * (y0 - gy) - (y2 - gy) * (x0 - gx)) * inv_area
                w2 = 1.0 - w0 - w1

                inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if not np.any(inside):
                    continue

                # Perspective-correct depth interpolation (1/z)
                iz0, iz1, iz2 = 1.0 / v0_c[ti, 2], 1.0 / v1_c[ti, 2], 1.0 / v2_c[ti, 2]
                z_interp = 1.0 / np.maximum(w0 * iz0 + w1 * iz1 + w2 * iz2, 1e-6)

                if item.instance_id > 0:
                    unoccluded_masks[item.instance_id][min_y : max_y + 1, min_x : max_x + 1][inside] = 1

                sub_depth = depth_buf[min_y : max_y + 1, min_x : max_x + 1]
                update = inside & (z_interp < sub_depth)
                if not np.any(update):
                    continue

                sub_depth[update] = z_interp[update]
                sub_mask = mask_buf[min_y : max_y + 1, min_x : max_x + 1]
                sub_mask[update] = item.instance_id

                sub_col = color_buf[min_y : max_y + 1, min_x : max_x + 1]
                if has_tex:
                    uv0 = prim.uvs[f_valid[ti, 0]]
                    uv1 = prim.uvs[f_valid[ti, 1]]
                    uv2 = prim.uvs[f_valid[ti, 2]]
                    # Perspective-correct UV interpolation
                    pu = (w0[update] * uv0[0] * iz0 + w1[update] * uv1[0] * iz1 + w2[update] * uv2[0] * iz2) * z_interp[update]
                    pv = (w0[update] * uv0[1] * iz0 + w1[update] * uv1[1] * iz1 + w2[update] * uv2[1] * iz2) * z_interp[update]
                    texels = _sample_texture_bilinear(
                        prim.texture_rgb,
                        pu,
                        pv,
                        prim.texture_wrap_s,
                        prim.texture_wrap_t,
                    )
                    albedo = (texels / 255.0) * base_col[None, :]
                    shaded = np.clip(albedo * lit[ti][None, :] * 255.0, 0, 255).astype(np.uint8)
                    sub_col[update] = shaded
                else:
                    shaded_rgb = np.clip(base_col * lit[ti] * 255.0, 0, 255).astype(np.uint8)
                    sub_col[update] = shaded_rgb

        # Screen-space contact shadow & depth-edge ambient occlusion (key for white-on-white shelves!)
        color_buf = self._apply_contact_shadows_and_ao(
            color_buf, depth_buf, mask_buf, ao_strength, shadow_strength, shadow_radius_px
        )

        unoccluded_areas = {iid: int(m.sum()) for iid, m in unoccluded_masks.items()}
        return color_buf, mask_buf, unoccluded_areas, unoccluded_masks, depth_buf

    @staticmethod
    def _apply_contact_shadows_and_ao(
        rgb: np.ndarray,
        depth: np.ndarray,
        mask: np.ndarray,
        ao_strength: float,
        shadow_strength: float,
        shadow_radius_px: int,
    ) -> np.ndarray:
        img = rgb.astype(np.float32)
        finite = np.isfinite(depth)
        if not np.any(finite):
            return rgb

        # Depth-based ambient occlusion around shelf corners and object seams
        if ao_strength > 0.01:
            d_clean = np.where(finite, depth, float(np.max(depth[finite])))
            k = max(5, (shadow_radius_px // 2) * 2 + 1)
            d_blur = cv2.GaussianBlur(d_clean, (k, k), 0)
            # Crevice where local surface is slightly further than neighborhood average
            crevice = np.clip((d_clean - d_blur) * 18.0, 0.0, 1.0)
            ao_factor = 1.0 - ao_strength * crevice
            img *= ao_factor[:, :, None]

        # Soft contact shadow halo directly around & beneath target objects on the white shelf
        if shadow_strength > 0.01 and np.any(mask > 0):
            fg = (mask > 0).astype(np.float32)
            # Shift slightly downward to mimic overhead retail lighting casting bottom contact shadows
            shift_px = max(2, shadow_radius_px // 3)
            shifted = np.zeros_like(fg)
            shifted[shift_px:, :] = fg[:-shift_px, :]
            k = max(5, shadow_radius_px * 2 + 1)
            halo = cv2.GaussianBlur(shifted, (k, k), 0)
            # Apply shadow only onto shelf/background (outside foreground mask)
            shadow_map = halo * (1.0 - fg)
            img *= (1.0 - shadow_strength * 0.65 * shadow_map)[:, :, None]

        return np.clip(img, 0, 255).astype(np.uint8)
