"""Eevee RGB backend with selectable ModernGL, software, or experimental AOV masks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List

import cv2
import numpy as np
from PIL import Image

from syngen.backends.base import RenderBackend, RenderFrame
from syngen.backends.moderngl.mask_renderer import ModernGLMaskRenderer
from syngen.backends.scene import collect_drawables
from syngen.backends.software.rasterizer import _SoftwareRasterizer
from syngen.placement.layout import ScenePlan


class EeveeBackend(RenderBackend):
    """Render RGB with Eevee and instance IDs using the configured mask backend."""

    def render_batch(self, plans: Iterable[ScenePlan]) -> Iterator[RenderFrame]:
        plan_list: List[ScenePlan] = list(plans)
        if not plan_list:
            return

        cfg = self.cfg.runtime.eevee
        exe = shutil.which(cfg.blender_executable)
        if exe is None and Path(cfg.blender_executable).is_file():
            exe = str(Path(cfg.blender_executable).resolve())
        if exe is None:
            bundled = Path.home() / ".cache/syngen-render-benchmark/blender/3.0/usr/bin/blender"
            if bundled.is_file():
                exe = str(bundled)
        if exe is None:
            raise RuntimeError(
                f"Blender executable '{cfg.blender_executable}' not found. "
                "Set runtime.eevee.blender_executable to the Blender binary."
            )

        worker = (Path(__file__).resolve().parents[3] / "scripts" / "_eevee_bpy_worker.py").resolve()
        env = os.environ.copy()
        blender_root = Path(exe).resolve().parent.parent
        env["LD_LIBRARY_PATH"] = ":".join(
            str(path) for path in (
                blender_root / "lib",
                blender_root / "lib/aarch64-linux-gnu",
                Path("/usr/local/cuda-12.6/targets/aarch64-linux/lib"),
                Path("/usr/lib/aarch64-linux-gnu/nvidia"),
                Path("/usr/lib/aarch64-linux-gnu"),
                Path(env.get("LD_LIBRARY_PATH", "/usr/lib/aarch64-linux-gnu")),
            )
        )
        env.setdefault("BLENDER_SYSTEM_SCRIPTS", str(blender_root / "share/blender/scripts"))
        env.setdefault("BLENDER_SYSTEM_DATAFILES", str(blender_root / "share/blender/datafiles"))
        # Eevee 3.x requires an OpenGL display context even in background mode.
        env.setdefault("DISPLAY", ":0")
        env.setdefault("XAUTHORITY", "/run/user/1000/gdm/Xauthority")
        width = self.cfg.runtime.resolution.width
        height = self.cfg.runtime.resolution.height
        supersample = self.cfg.runtime.lightweight.supersample_factor

        with tempfile.TemporaryDirectory(prefix="syngen_eevee_") as tmp:
            root = Path(tmp)
            output = root / "frames"
            output.mkdir()
            manifest = {
                "engine": "BLENDER_EEVEE",
                "qa_reference_masks": cfg.mask_backend in {"eevee_aov", "eevee_reference"},
                "mask_backend": cfg.mask_backend,
                "output_dir": str(output),
                "resolution": {"width": width, "height": height},
                "eevee_samples": cfg.taa_render_samples,
                "ambient_occlusion": cfg.ambient_occlusion,
                "ao_distance": cfg.ao_distance,
                "ao_factor": cfg.ao_factor,
                "exposure": -0.65,
                "use_instancing": True,
                "camera_culling": False,
                "scenes": [asdict(plan) for plan in plan_list],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            result = subprocess.run(
                [exe, "-b", "--factory-startup", "--python-exit-code", "1",
                 "--python", str(worker), "--", "--manifest", str(manifest_path)],
                capture_output=True,
                text=True,
                timeout=cfg.worker_timeout_sec,
                env=env,
            )
            if result.returncode:
                raise RuntimeError(
                    "Eevee worker failed.\n"
                    f"STDOUT:\n{result.stdout[-4000:]}\nSTDERR:\n{result.stderr[-4000:]}"
                )

            mask_renderer = None
            if cfg.mask_backend == "moderngl":
                mask_renderer = ModernGLMaskRenderer(
                    backend=self.cfg.runtime.moderngl.backend,
                    require_hardware=cfg.mask_require_hardware,
                )
            rasterizer = _SoftwareRasterizer() if cfg.mask_backend == "software" else None
            try:
                for plan in plan_list:
                    frame_no = int(plan.frame_index) + 1
                    rgb_path = output / f"scene_{frame_no:02d}_eevee.png"
                    if not rgb_path.is_file():
                        raise FileNotFoundError(f"Eevee did not produce {rgb_path.name}")
                    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)

                    if mask_renderer is not None:
                        mask = mask_renderer.render(
                            plan, self.loaded_targets, self.loaded_distractors,
                            width * supersample, height * supersample,
                        )
                        unoccluded = None
                    elif cfg.mask_backend in {"eevee_aov", "eevee_reference"}:
                        aov_path = output / f"scene_{frame_no:02d}_eevee_reference_ids.npy"
                        if not aov_path.is_file():
                            raise FileNotFoundError(f"Eevee reference mask missing: {aov_path.name}")
                        mask = np.load(aov_path, allow_pickle=False).astype(np.uint16, copy=False)
                        if mask.shape != (height, width):
                            raise RuntimeError(
                                f"Eevee AOV mask has shape {mask.shape}; expected {(height, width)}"
                            )
                        unoccluded = None
                    else:
                        drawables = collect_drawables(plan, self.loaded_targets, self.loaded_distractors)
                        _mask_rgb, mask, unoccluded = rasterizer.render(
                            items=drawables,
                            plan=plan,
                            width=width * supersample,
                            height=height * supersample,
                            ao_strength=0.0,
                            shadow_strength=0.0,
                            shadow_radius_px=1,
                        )
                    if supersample > 1:
                        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                        if unoccluded is not None:
                            unoccluded = {
                                key: max(1, int(value) // (supersample * supersample))
                                for key, value in unoccluded.items()
                            }

                    inst_to_cls = {
                        obj.instance_id: obj.class_id
                        for obj in plan.objects
                        if obj.is_target and obj.class_id is not None
                    }
                    yield RenderFrame(
                        plan=plan,
                        rgb=rgb,
                        instance_mask=mask.astype(np.uint16, copy=False),
                        instance_to_class=inst_to_cls,
                        unoccluded_areas=unoccluded,
                    )
            finally:
                if mask_renderer is not None:
                    mask_renderer.close()
