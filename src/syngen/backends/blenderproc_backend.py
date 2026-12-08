"""BlenderProc2 + Cycles Photorealistic Backend (Cloud GPU / CUDA / OptiX / CPU)."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator, List

import numpy as np
from PIL import Image

from syngen.backends.base import RenderBackend, RenderFrame
from syngen.placement.layout import ScenePlan


class BlenderProcBackend(RenderBackend):
    """Dispatches ScenePlans to headless BlenderProc2 + Cycles for ray-traced rendering."""

    def render_batch(self, plans: Iterable[ScenePlan]) -> Iterator[RenderFrame]:
        plan_list: List[ScenePlan] = list(plans)
        if not plan_list:
            return

        bp_cfg = self.cfg.runtime.blenderproc
        exe = shutil.which(bp_cfg.blender_executable)
        if exe is None:
            raise RuntimeError(
                f"BlenderProc executable '{bp_cfg.blender_executable}' not found in PATH. "
                "Install it with `pip install -r requirements-blenderproc.txt` (or switch "
                "`backend: lightweight` in configs/runtime.yaml)."
            )

        worker_script = Path(__file__).with_name("_bproc_worker.py").resolve()
        with tempfile.TemporaryDirectory(prefix="syngen_bproc_") as tmpdir:
            tmp_path = Path(tmpdir)
            manifest_path = tmp_path / "job_manifest.json"
            frames_dir = tmp_path / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)

            manifest = {
                "output_dir": str(frames_dir),
                "device": self.cfg.runtime.device,
                "resolution": {
                    "width": self.cfg.runtime.resolution.width,
                    "height": self.cfg.runtime.resolution.height,
                },
                "cycles_samples": bp_cfg.cycles_samples,
                "use_denoiser": bp_cfg.use_denoiser,
                "denoiser_type": bp_cfg.denoiser_type,
                "max_bounces": bp_cfg.max_bounces,
                "use_physics_drop": bp_cfg.use_physics_drop,
                "physics_simulation_steps": bp_cfg.physics_simulation_steps,
                "scenes": [asdict(p) for p in plan_list],
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            cmd = [exe, "run", str(worker_script), "--manifest", str(manifest_path)]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=bp_cfg.worker_timeout_sec,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"BlenderProc worker failed (exit {result.returncode}):\n"
                    f"STDOUT:\n{result.stdout[-2000:]}\nSTDERR:\n{result.stderr[-2000:]}"
                )

            for plan in plan_list:
                stem = f"frame_{plan.frame_index:06d}"
                rgb_path = frames_dir / f"{stem}_rgb.png"
                mask_path = frames_dir / f"{stem}_mask.npy"
                if not rgb_path.exists() or not mask_path.exists():
                    raise FileNotFoundError(f"BlenderProc worker did not produce outputs for {stem}")

                rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
                instance_mask = np.load(mask_path).astype(np.uint16)
                inst_to_cls = {
                    o.instance_id: o.class_id
                    for o in plan.objects
                    if o.is_target and o.class_id is not None
                }
                yield RenderFrame(
                    plan=plan,
                    rgb=rgb,
                    instance_mask=instance_mask,
                    instance_to_class=inst_to_cls,
                    unoccluded_areas=None,
                )
