from __future__ import annotations
import json, re, subprocess, time, runpy, statistics
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
P=Path(__file__).resolve().parent; ROOT=P.parents[1]
prep=runpy.run_path(str(P/'prepare_benchmark.py'))
plans=prep['plans']; targets=prep['targets']; distractors=prep['distractors']; cfg=prep['cfg']
W,H=1280,720

def parse_log(path):
 out={}
 for line in Path(path).read_text(errors='replace').splitlines():
  if 'RENDER_RESULT ' not in line: continue
  try:
   d=json.loads(line.split('RENDER_RESULT ',1)[1]); out[int(d['scene'])]=d
  except Exception: pass
 return out
base=parse_log(P/'baseline_worker.log'); aov=parse_log(P/'aov_optimized_worker.log')
if len(base)!=30: raise RuntimeError(f'Baseline worker incomplete: {len(base)}/30')
if len(aov)!=30: raise RuntimeError(f'AOV worker incomplete: {len(aov)}/30')
maskdir=P/'moderngl_masks'; maskdir.mkdir(exist_ok=True)
renderer=__import__('syngen.backends.moderngl.mask_renderer',fromlist=['ModernGLMaskRenderer']).ModernGLMaskRenderer(backend=cfg.runtime.moderngl.backend,require_hardware=True)
print('MODERNGL_RENDERER',renderer.renderer_info,flush=True)
records=[]; t_all=time.perf_counter()
try:
 for i,plan in enumerate(plans,1):
  t=time.perf_counter(); glmask=renderer.render(plan,targets,distractors,W,H); gl_ms=(time.perf_counter()-t)*1000
  np.save(maskdir/f'scene_{i:02d}_moderngl.npy',glmask)
  exr=P/'aov_optimized'/f'scene_{i:02d}_aov_0001.exr'
  if not exr.is_file(): raise FileNotFoundError(exr)
  rawbin=P/f'scene_{i:02d}_aov_raw.bin'
  subprocess.run([str(ROOT/'runs/eevee_complex_scenes_20261220/read_index_exr'),str(exr),str(rawbin),'R'],check=True,stdout=subprocess.DEVNULL)
  raw=np.fromfile(rawbin,dtype=np.float32).reshape(H,W)
  aovmask=np.rint(raw).clip(0,65535).astype(np.uint16)
  np.save(P/f'aov_optimized/scene_{i:02d}_aov_mask.npy',aovmask)
  frac=float(np.mean(np.abs(raw-np.rint(raw))>1e-4))
  ids_a=set(int(v) for v in np.unique(aovmask) if v>0); ids_g=set(int(v) for v in np.unique(glmask) if v>0)
  agree=float(np.mean(aovmask==glmask))
  fg_a=aovmask>0; fg_g=glmask>0; inter=int(np.count_nonzero(fg_a&fg_g)); union=int(np.count_nonzero(fg_a|fg_g)); fg_iou=inter/union if union else 1.0
  per=[]
  for iid in sorted(ids_a|ids_g):
   aa=aovmask==iid; gg=glmask==iid; u=int(np.count_nonzero(aa|gg)); per.append(int(np.count_nonzero(aa&gg))/u if u else 1.0)
  rgb0=np.asarray(Image.open(P/'baseline_old_pipeline'/f'scene_{i:02d}_eevee.png').convert('RGB'),dtype=np.int16)
  rgb1=np.asarray(Image.open(P/'aov_optimized'/f'scene_{i:02d}_eevee.png').convert('RGB'),dtype=np.int16)
  rgb_mae=float(np.abs(rgb0-rgb1).mean()); rgb_max=int(np.abs(rgb0-rgb1).max())
  # Save a readable color mask and RGB overlay for inspection.
  colors=np.zeros((H,W,3),dtype=np.uint8)
  for iid in ids_a: colors[aovmask==iid]=((iid*67)%255,(iid*131)%255,(iid*197)%255)
  Image.fromarray(colors).save(P/'aov_optimized'/f'scene_{i:02d}_aov_mask.png')
  Image.blend(Image.open(P/'aov_optimized'/f'scene_{i:02d}_eevee.png').convert('RGB'),Image.fromarray(colors),0.42).save(P/'aov_optimized'/f'scene_{i:02d}_aov_overlay.jpg',quality=92)
  b=base[i]; q=aov[i]
  old_rgb=float(b['render_ms']); old_mask=float(gl_ms); old_total=old_rgb+old_mask; aov_ms=float(q['render_ms'])
  rec={'scene':i,'environment':prep['metadata'][i-1]['environment'],'shelf':prep['metadata'][i-1]['shelf'],'preset':prep['metadata'][i-1]['preset'],'view':prep['metadata'][i-1]['view'],'object_count':len(plan.objects),'mesh_components':int(q.get('mesh_components',0)),'baseline_rgb_ms':old_rgb,'moderngl_mask_ms':old_mask,'old_pipeline_total_ms':old_total,'aov_optimized_ms':aov_ms,'saved_ms':old_total-aov_ms,'speedup_vs_old_pipeline':old_total/aov_ms if aov_ms else None,'aov_fractional_ratio':frac,'aov_visible_ids':len(ids_a),'moderngl_visible_ids':len(ids_g),'id_set_equal':ids_a==ids_g,'pixel_accuracy_vs_moderngl':agree,'foreground_iou_vs_moderngl':fg_iou,'mean_instance_iou_vs_moderngl':float(np.mean(per)) if per else 1.0,'rgb_mae_vs_baseline':rgb_mae,'rgb_max_abs_diff':rgb_max,'aov_ids':sorted(ids_a),'moderngl_ids':sorted(ids_g),'overlay':f'aov_optimized/scene_{i:02d}_aov_overlay.jpg'}
  records.append(rec)
  print(f"{i:02d}/30 {rec['environment']}/{rec['preset']}/{rec['view']} AOV {aov_ms:.1f}ms old {old_total:.1f}ms acc {agree*100:.3f}% frac {frac*100:.4f}%",flush=True)
finally: renderer.close()
mask_total=(time.perf_counter()-t_all)*1000
summary={'resolution':[W,H],'scene_count':len(records),'blender_version':'3.0.1','aov_method':'ShaderNodeObjectInfo.Object Index -> ShaderNodeOutputAOV(Value) -> compositor EXR; RGB and AOV captured in same Eevee render','baseline_method':'Existing SynGen Eevee RGB render + ModernGL R32UI mask pass','moderngl_renderer':renderer.renderer_info,'records':records,'comparison_wall_seconds_including_moderngl_and_exr_decode':mask_total/1000}
(P/'benchmark_results_optimized.json').write_text(json.dumps(summary,indent=2))
# Build contact sheet of 30 AOV RGB overlays.
try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
except: font=ImageFont.load_default()
cols=3; tw,th=426,240; header=30; rows=(len(records)+cols-1)//cols
sheet=Image.new('RGB',(cols*tw,rows*(th+header)),(17,23,32)); d=ImageDraw.Draw(sheet)
for i,r in enumerate(records):
 x=(i%cols)*tw; y=(i//cols)*(th+header)
 d.text((x+8,y+7),f"{i+1:02d} {r['environment']} / {r['preset']} / {r['view']}",font=font,fill=(240,245,250))
 im=Image.open(P/r['overlay']).convert('RGB').resize((tw,th)); sheet.paste(im,(x,y+header))
sheet.save(P/'aov_optimized_30_scene_contact_sheet.jpg',quality=91)
print('SUMMARY',json.dumps({k:statistics.mean([r[k] for r in records]) for k in ['baseline_rgb_ms','moderngl_mask_ms','old_pipeline_total_ms','aov_optimized_ms','saved_ms','speedup_vs_old_pipeline','aov_fractional_ratio','pixel_accuracy_vs_moderngl','foreground_iou_vs_moderngl','mean_instance_iou_vs_moderngl','rgb_mae_vs_baseline']}),flush=True)
