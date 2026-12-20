from __future__ import annotations
import json, sys
from pathlib import Path
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import plan_scene
P=Path(__file__).resolve().parent
cfg=load_pipeline_config(str(ROOT/'configs/pipeline.yaml'),overrides=[
 'runtime.backend=eevee','runtime.seed=20261220','runtime.num_images=30',
 'runtime.resolution.width=1280','runtime.resolution.height=720',
 'runtime.eevee.taa_render_samples=64','runtime.eevee.mask_backend=moderngl',
 'runtime.eevee.mask_require_hardware=true','runtime.lightweight.supersample_factor=1'])
for model in cfg.models.target_models:
 model.instances_per_scene.min=4; model.instances_per_scene.max=4
for model in cfg.models.distractors.custom_models:
 model.instances_per_scene.min=2; model.instances_per_scene.max=2
targets={m.name:load_gltf_mesh(m.path,m.name,m.up_axis,m.scale,m.target_height_m) for m in cfg.models.target_models}
distractors={m.name:load_gltf_mesh(m.path,m.name,m.up_axis,m.scale,m.target_height_m) for m in cfg.models.distractors.custom_models}
# Ten existing environment/preset entries: the original nine plus Pharmacy using the existing matte-white gondola preset.
selected=list(cfg.environments[:10])
if len(selected)!=10: raise RuntimeError(f'Expected 10 configured preset entries, got {len(selected)}')
views=[
 ('wide_front',(-6.0,6.0),(10.0,18.0),(62.0,68.0),(4.2,5.1)),
 ('left_oblique',(-30.0,-22.0),(12.0,22.0),(60.0,67.0),(4.0,5.0)),
 ('right_elevated',(22.0,32.0),(22.0,34.0),(60.0,67.0),(4.0,5.0)),]
plans=[]; metadata=[]; frame=0
for weighted in selected:
 for view_name,az,el,fov,dist in views:
  frame+=1; cam=cfg.randomization.camera
  cam.azimuth_deg_range=az; cam.elevation_deg_range=el; cam.fov_deg_range=fov; cam.distance_m_range=dist
  cam.roll_deg_range=(-3.0,3.0); cam.look_at_jitter_m=(0.015,0.015,0.01)
  cfg.randomization.placement.min_spacing_m=0.012; cfg.randomization.placement.edge_margin_m=0.025
  seed=20261220+frame*7919
  plan=plan_scene(frame_index=frame-1,split='benchmark',seed=seed,cfg=cfg,env_preset=weighted.preset,loaded_targets=targets,loaded_distractors=distractors)
  plans.append(plan)
  metadata.append({'scene':frame,'environment':weighted.environment_name,'shelf':weighted.shelf_name,'preset':weighted.preset_name,'view':view_name,'seed':seed,'objects':len(plan.objects),'target_objects':sum(o.is_target for o in plan.objects)})
scenes=[asdict(p) for p in plans]
base={'engine':'BLENDER_EEVEE','qa_reference_masks':False,'resolution':{'width':1280,'height':720},'eevee_samples':64,'ambient_occlusion':True,'ao_distance':3.0,'ao_factor':1.15,'exposure':-0.65,'use_instancing':True,'camera_culling':False,'scenes':scenes}
for key,sub in [('baseline','baseline_old_pipeline'),('aov','aov_optimized')]:
 m=dict(base); m['output_dir']=str(P/sub); (P/f'{key}_manifest.json').write_text(json.dumps(m))
(P/'scene_manifest.json').write_text(json.dumps({'scene_count':len(metadata),'resolution':[1280,720],'preset_entries':[{'environment':w.environment_name,'shelf':w.shelf_name,'preset':w.preset_name} for w in selected],'scenes':metadata},indent=2))
# Create an isolated AOV worker copy; production worker is not changed.
src=(ROOT/'scripts/_eevee_bpy_worker.py').read_text()
src=src.replace('''        scene.view_layers[0].use_pass_object_index = True
        scene.use_nodes = True''','''        scene.view_layers[0].use_pass_object_index = True
        aov = next((item for item in scene.view_layers[0].aovs if item.name == "InstanceID"), None)
        if aov is None:
            aov = scene.view_layers[0].aovs.add()
        aov.name = "InstanceID"
        aov.type = "VALUE"
        scene.use_nodes = True''',1)
src=src.replace('''        index_output.file_slots[0].path = "__eevee_index_"''','''        index_output.file_slots[0].path = f"scene_{int(plan['frame_index']) + 1:02d}_aov_"''',1)
src=src.replace('''        tree.links.new(render_layers.outputs["IndexOB"], index_output.inputs[0])''','''        tree.links.new(render_layers.outputs["InstanceID"], index_output.inputs[0])''',1)
src=src.replace('''        viewer = tree.nodes.new("CompositorNodeViewer")
        tree.links.new(render_layers.outputs["IndexOB"], viewer.inputs[0])''', "", 1)
needle='''    scene.render.filepath = str(output_path)
    started = time.perf_counter()'''
insert='''    # Add the AOV only to materials used by labelled target meshes.
    # Unlabelled room/shelf/distractor materials naturally contribute zero.
    target_materials = {}
    for obj in bpy.context.scene.objects:
        if obj.type != \"MESH\" or int(obj.pass_index) <= 0:
            continue
        if len(obj.data.materials) == 0:
            fallback = bpy.data.materials.new(f\"AOVFallback_{obj.name}\")
            fallback.use_nodes = True
            obj.data.materials.append(fallback)
        for material in obj.data.materials:
            if material is not None:
                target_materials[material.name] = material
    for material in target_materials.values():
        if not material.use_nodes:
            material.use_nodes = True
        nodes = material.node_tree.nodes
        if any(node.bl_idname == \"ShaderNodeOutputAOV\" and node.name == \"InstanceID\" for node in nodes):
            continue
        object_info = nodes.new(\"ShaderNodeObjectInfo\")
        object_info.label = \"SynGen Instance ID\"
        object_info.location = (-500, -400)
        aov_output = nodes.new(\"ShaderNodeOutputAOV\")
        aov_output.name = \"InstanceID\"
        aov_output.label = \"InstanceID VALUE\"
        aov_output.location = (-250, -400)
        material.node_tree.links.new(object_info.outputs[\"Object Index\"], aov_output.inputs[\"Value\"])
    print(\"AOV_TARGET_MATERIAL_COUNT\", len(target_materials), flush=True)

    scene.render.filepath = str(output_path)
    started = time.perf_counter()'''
if needle not in src: raise RuntimeError('worker insertion point not found')
src=src.replace(needle,insert,1)
# Reduce per-mesh debug spam in the copied worker only.
src=src.replace('''        print("EEVEE_WORLD_BOUNDS", int(spec["instance_id"]), [round(float(v), 5) for v in bmin], [round(float(v), 5) for v in bmax], flush=True)''','''        pass''')
(P/'_eevee_aov_bpy_worker.py').write_text(src)
print('prepared scenes',len(plans),'preset entries',len(selected),'worker',P/'_eevee_aov_bpy_worker.py')
for m in metadata: print(m['scene'],m['environment'],m['shelf'],m['preset'],m['view'],'objects',m['objects'])
