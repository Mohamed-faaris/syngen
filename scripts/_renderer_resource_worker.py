#!/usr/bin/env python3
"""One-backend child process for isolated renderer memory profiling."""
from __future__ import annotations
import argparse, json, os, resource, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.backends.registry import build_backend
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import plan_scene


def vm_value(name):
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith(name + ':'):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backend', required=True)
    p.add_argument('--scenes', type=int, default=12)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--seed', type=int, default=9917)
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args()
    cfg=load_pipeline_config(ROOT/'configs/pipeline.yaml', overrides=[
        f'runtime.backend={a.backend}', f'runtime.num_images={a.scenes}',
        f'runtime.resolution.width={a.width}', f'runtime.resolution.height={a.height}',
        f'runtime.seed={a.seed}', 'runtime.scene_artifact_format=scene_plan_compat',
        'runtime.device=auto', 'runtime.lightweight.supersample_factor=1',
        'runtime.moderngl.require_hardware=true',
        'runtime.mitsuba.variant=llvm_ad_rgb', 'runtime.mitsuba.sample_count=2',
        'runtime.blenderproc.cycles_samples=2', 'runtime.blenderproc.use_denoiser=false',
        'runtime.eevee.taa_render_samples=4',
    ])
    if os.environ.get('SYNGEN_BLENDERPROC_EXECUTABLE'):
        cfg.runtime.blenderproc.blender_executable=os.environ['SYNGEN_BLENDERPROC_EXECUTABLE']
    targets={}
    for m in cfg.models.target_models:
        targets[m.name]=load_gltf_mesh(m.path,m.name,m.up_axis,m.scale,m.target_height_m)
    distractors={}
    for m in cfg.models.distractors.custom_models:
        distractors[m.name]=load_gltf_mesh(m.path,m.name,m.up_axis,m.scale,m.target_height_m)
    weights=np.asarray([e.weight for e in cfg.environments],dtype=np.float64); probs=weights/weights.sum()
    rng=np.random.default_rng(a.seed)
    plans=[]
    for i in range(a.scenes):
        env=cfg.environments[int(rng.choice(len(cfg.environments),p=probs))]
        plans.append(plan_scene(i,'benchmark',int(rng.integers(0,2**31-1)),cfg,env.preset,targets,distractors))
    backend=build_backend(cfg,targets,distractors)
    start=time.perf_counter(); cpu_start=time.process_time(); count=0
    try:
        for frame in backend.render_batch(plans):
            if frame.rgb.shape != (a.height,a.width,3) or frame.instance_mask.shape != (a.height,a.width):
                raise RuntimeError('Backend returned invalid output dimensions')
            count += 1
    finally:
        close=getattr(backend,'close',None)
        if callable(close): close()
    payload={
        'backend':a.backend,'images':count,'resolution':[a.width,a.height],
        'wall_seconds':round(time.perf_counter()-start,4),
        'cpu_seconds':round(time.process_time()-cpu_start,4),
        'peak_rss_kb':vm_value('VmHWM'),
        'peak_vmsize_kb':vm_value('VmPeak'),
        'max_rss_resource_kb':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        'status':'ok' if count==a.scenes else 'incomplete',
    }
    a.output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload),flush=True)

if __name__=='__main__': main()
