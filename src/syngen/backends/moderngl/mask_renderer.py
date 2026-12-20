"""Fast GPU-only uint32 instance-mask rasterizer using one indexed draw call."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple
import time

import numpy as np

from syngen.backends.moderngl.backend import _projection_matrix
from syngen.backends.software.rasterizer import _camera_matrices
from syngen.backends.scene import collect_drawables
from syngen.placement.layout import ScenePlan


_VERTEX = """#version 330
in vec3 in_position;
in uint in_instance_id;
uniform mat4 u_mvp;
flat out uint v_instance_id;
void main() {
    gl_Position = u_mvp * vec4(in_position, 1.0);
    v_instance_id = in_instance_id;
}
"""

_FRAGMENT = """#version 330
flat in uint v_instance_id;
layout(location = 0) out uint out_instance_id;
void main() {
    out_instance_id = v_instance_id;
}
"""


class ModernGLMaskRenderer:
    """Render only instance IDs; no RGB, textures, lighting, or CPU pixel loops."""

    def __init__(self, backend: str = "egl", require_hardware: bool = True) -> None:
        import moderngl

        self.gl = moderngl
        self.ctx = moderngl.create_standalone_context(require=330, backend=backend)
        self.renderer_info = {
            "vendor": self.ctx.info.get("GL_VENDOR", "unknown"),
            "renderer": self.ctx.info.get("GL_RENDERER", "unknown"),
            "version": self.ctx.info.get("GL_VERSION", "unknown"),
        }
        renderer = str(self.renderer_info["renderer"]).lower()
        if require_hardware and any(
            token in renderer for token in ("llvmpipe", "softpipe", "swrast", "lavapipe")
        ):
            self.ctx.release()
            raise RuntimeError(f"GPU mask rendering requires hardware; got {renderer}")
        self.program = self.ctx.program(vertex_shader=_VERTEX, fragment_shader=_FRAGMENT)
        self.fbo = None
        self.id_texture = None
        self.depth = None
        self.size: Optional[Tuple[int, int]] = None
        self.last_timings_ms: Dict[str, float] = {}

    def _ensure_target(self, width: int, height: int) -> None:
        if self.size == (width, height):
            return
        self._release_target()
        # R32UI preserves the full instance ID without RGB encoding/quantization.
        self.id_texture = self.ctx.texture((width, height), 1, dtype="u4")
        self.depth = self.ctx.depth_texture((width, height))
        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.id_texture], depth_attachment=self.depth
        )
        self.size = (width, height)

    def render(self, plan: ScenePlan, loaded_targets: Dict, loaded_distractors: Dict,
               width: int, height: int) -> np.ndarray:
        if plan.camera is None:
            raise ValueError("ScenePlan camera is required for mask rendering")
        self._ensure_target(width, height)
        total_start = time.perf_counter()
        items = collect_drawables(plan, loaded_targets, loaded_distractors)
        collect_ms = (time.perf_counter() - total_start) * 1000.0
        geometry_start = time.perf_counter()
        _w2c, camera_to_world, _intrinsics = _camera_matrices(plan.camera, width, height)
        view = np.linalg.inv(camera_to_world).astype(np.float32)
        projection = _projection_matrix(plan.camera, width, height, 0.05, 100.0)
        mvp = projection @ view

        positions: List[np.ndarray] = []
        vertex_ids: List[np.ndarray] = []
        indices: List[np.ndarray] = []
        vertex_offset = 0
        camera_pos = np.asarray(plan.camera.position, dtype=np.float32)

        # Match the CPU rasterizer's one-sided-material back-face rule before
        # uploading. Double-sided glTF primitives keep both sides.
        for item in items:
            prim = item.primitive
            verts = np.asarray(prim.vertices, dtype=np.float32)
            faces = np.asarray(prim.faces, dtype=np.uint32)
            if not prim.double_sided and len(faces):
                a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
                normals = np.cross(b - a, c - a)
                lengths = np.linalg.norm(normals, axis=1, keepdims=True)
                normals /= np.maximum(lengths, 1e-8)
                centers = (a + b + c) / 3.0
                view_dirs = camera_pos[None, :] - centers
                view_dirs /= np.maximum(np.linalg.norm(view_dirs, axis=1, keepdims=True), 1e-8)
                facing = np.sum(normals * view_dirs, axis=1) > -0.05
                faces = faces[facing]
            if not len(faces):
                continue
            positions.append(verts)
            vertex_ids.append(np.full(len(verts), int(item.instance_id), dtype=np.uint32))
            indices.append(faces + vertex_offset)
            vertex_offset += len(verts)

        geometry_ms = (time.perf_counter() - geometry_start) * 1000.0
        if not positions:
            self.last_timings_ms = {
                "collect_drawables_ms": collect_ms,
                "geometry_prepare_ms": geometry_ms,
                "gpu_upload_ms": 0.0,
                "gpu_draw_readback_ms": 0.0,
            }
            return np.zeros((height, width), dtype=np.uint16)

        upload_start = time.perf_counter()
        all_positions = np.ascontiguousarray(np.concatenate(positions), dtype=np.float32)
        all_ids = np.ascontiguousarray(np.concatenate(vertex_ids), dtype=np.uint32)
        all_indices = np.ascontiguousarray(np.concatenate(indices).reshape(-1), dtype=np.uint32)

        vbo = self.ctx.buffer(all_positions.tobytes())
        idbo = self.ctx.buffer(all_ids.tobytes())
        ibo = self.ctx.buffer(all_indices.tobytes())
        vao = self.ctx.vertex_array(
            self.program,
            [(vbo, "3f", "in_position"), (idbo, "1u", "in_instance_id")],
            index_buffer=ibo,
            index_element_size=4,
        )
        upload_ms = (time.perf_counter() - upload_start) * 1000.0
        try:
            draw_start = time.perf_counter()
            self.fbo.use()
            self.ctx.viewport = (0, 0, width, height)
            self.ctx.enable(self.gl.DEPTH_TEST)
            self.ctx.disable(self.gl.CULL_FACE)
            self.ctx.depth_func = "<="
            # Clear integer attachment with an unsigned integer upload; clear depth separately.
            self.id_texture.write(bytes(width * height * np.dtype(np.uint32).itemsize), alignment=1)
            self.fbo.clear(depth=1.0)
            self.program["u_mvp"].write(mvp.T.astype("f4").tobytes())
            vao.render(mode=self.gl.TRIANGLES)
            raw = self.id_texture.read(alignment=1)
            ids = np.frombuffer(raw, dtype=np.uint32).reshape(height, width)
            ids = np.flipud(ids).copy()
            draw_readback_ms = (time.perf_counter() - draw_start) * 1000.0
            self.last_timings_ms = {
                "collect_drawables_ms": collect_ms,
                "geometry_prepare_ms": geometry_ms,
                "gpu_upload_ms": upload_ms,
                "gpu_draw_readback_ms": draw_readback_ms,
            }
            if int(ids.max(initial=0)) > np.iinfo(np.uint16).max:
                raise ValueError("Instance IDs exceed uint16 annotation export limit")
            return ids.astype(np.uint16, copy=False)
        finally:
            vao.release()
            vbo.release()
            idbo.release()
            ibo.release()

    def _release_target(self) -> None:
        for resource in (self.fbo, self.id_texture, self.depth):
            if resource is not None:
                resource.release()
        self.fbo = self.id_texture = self.depth = None
        self.size = None

    def close(self) -> None:
        self._release_target()
        if self.program is not None:
            self.program.release()
            self.program = None
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None
