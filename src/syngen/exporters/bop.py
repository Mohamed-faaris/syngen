"""BOP-compatible exporter. Converts canonical base_link poses only at serialization."""
from pathlib import Path
import numpy as np
from .base import BaseExporter
from .utils import bbox_from_mask, copy_model, quaternion_pose_to_matrix, write_depth_mm, write_json, write_mask, write_rgb

class BOPExporter(BaseExporter):
    name = "bop"
    def validate(self, data):
        super().validate(data)
        model_specs = {}
        for frame in data.frames:
            if frame.depth_m is None:
                raise ValueError("BOP requires depth_m for every frame")
            for obj in frame.objects:
                if obj.mask is None:
                    raise ValueError("BOP requires full mask for object {}; visible_mask alone is insufficient".format(obj.object_id))
                if obj.visible_mask is None:
                    raise ValueError("BOP requires visible_mask for object {}".format(obj.object_id))
                full = np.asarray(obj.mask) > 0
                visible = np.asarray(obj.visible_mask) > 0
                if np.any(visible & ~full):
                    raise ValueError("Visible mask must be a subset of the full mask for object {}".format(obj.object_id))
                model_id = int(obj.model_id if obj.model_id is not None else obj.class_id)
                if model_id <= 0:
                    raise ValueError("BOP model_id must be a positive integer for object {}".format(obj.object_id))
                source = data.models.get(model_id) or obj.model_path
                if not source or Path(source).suffix.lower() != ".ply":
                    raise ValueError("BOP requires a reference PLY mesh for object {}".format(obj.object_id))
                diameter = obj.metadata.get("diameter_m")
                if diameter is not None and float(diameter) <= 0:
                    raise ValueError("diameter_m must be positive for model {}".format(model_id))
                signature = (obj.name, tuple(round(float(v), 9) for v in obj.dimensions), str(source))
                if model_id in model_specs and model_specs[model_id] != signature:
                    raise ValueError("BOP model_id {} has inconsistent name, dimensions or mesh across frames".format(model_id))
                model_specs[model_id] = signature
    def export(self, data, output):
        self.validate(data); root = Path(output)
        split_names = {"train":"train_pbr", "val":"val", "test":"test"}
        scene_ids = {name: 0 for name in split_names.values()}
        model_sources = {}; model_info = {}
        for frame in data.frames:
            for obj in frame.objects:
                model_id = int(obj.model_id if obj.model_id is not None else obj.class_id)
                model_sources[model_id] = data.models.get(model_id) or obj.model_path
                dims = [float(v)*1000.0 for v in obj.dimensions]
                supplied_diameter = obj.metadata.get("diameter_m")
                diameter_mm = (float(supplied_diameter) * 1000.0
                               if supplied_diameter is not None else float(np.linalg.norm(dims)))
                model_info[str(model_id)] = {
                    "diameter": diameter_mm,
                    "min_x": -dims[0]/2, "min_y": -dims[1]/2, "min_z": 0.0,
                    "size_x": dims[0], "size_y": dims[1], "size_z": dims[2]}
                symmetry = dict(obj.symmetry)
                discrete = symmetry.get("symmetries_discrete", [])
                if discrete:
                    converted = []
                    for transform in discrete:
                        matrix = np.asarray(transform, dtype=np.float64).reshape(4, 4).copy()
                        matrix[:3, 3] *= 1000.0  # object-local translations: metres -> millimetres
                        converted.append([float(v) for v in matrix.reshape(-1)])
                    model_info[str(model_id)]["symmetries_discrete"] = converted
                continuous = symmetry.get("symmetries_continuous")
                if continuous is None and symmetry.get("type") == "continuous" and symmetry.get("axis") is not None:
                    continuous = [{"axis": symmetry["axis"], "offset": symmetry.get("offset", [0.0, 0.0, 0.0])}]
                if continuous:
                    model_info[str(model_id)]["symmetries_continuous"] = [
                        {"axis": list(item["axis"]),
                         "offset": [float(v) * 1000.0 for v in item.get("offset", [0.0, 0.0, 0.0])]}
                        for item in continuous
                    ]
        for oid, source in sorted(model_sources.items()):
            copy_model(source, root / "models" / "obj_{:06d}.ply".format(oid))
        write_json(root / "models" / "models_info.json", model_info)
        for frame in sorted(data.frames, key=lambda f:(f.split,f.image_id)):
            split = split_names[frame.split]; scene_id = scene_ids[split]; scene_ids[split] += 1
            scene_root = root / split / "{:06d}".format(scene_id); stem = "{:06d}".format(frame.image_id)
            write_rgb(scene_root / "rgb" / (stem+".png"), frame.rgb)
            write_depth_mm(scene_root / "depth" / (stem+".png"), frame.depth_m)
            base_camera = quaternion_pose_to_matrix(frame.camera.position, frame.camera.orientation_xyzw)
            camera_base = np.linalg.inv(base_camera)
            k = frame.camera.intrinsics
            scene_camera = {stem: {"cam_K":[float(k["fx"]),0.0,float(k["cx"]),
                0.0,float(k["fy"]),float(k["cy"]),0.0,0.0,1.0], "depth_scale":1.0}}
            gt, gt_info = [], []
            for index, obj in enumerate(frame.objects):
                full, visible = np.asarray(obj.mask,dtype=np.uint8), np.asarray(obj.visible_mask,dtype=np.uint8)
                mask_name = "{}_{:06d}.png".format(stem,index)
                write_mask(scene_root / "mask" / mask_name, full)
                write_mask(scene_root / "mask_visib" / mask_name, visible)
                camera_object = camera_base @ quaternion_pose_to_matrix(obj.position,obj.orientation_xyzw)
                gt.append({"cam_R_m2c":[float(v) for v in camera_object[:3,:3].reshape(-1)],
                           "cam_t_m2c":[float(v) for v in (camera_object[:3,3]*1000.0)],
                           "obj_id":int(obj.model_id if obj.model_id is not None else obj.class_id)})
                full_bbox, visible_bbox = bbox_from_mask(full), bbox_from_mask(visible)
                all_px, vis_px = int(np.count_nonzero(full)), int(np.count_nonzero(visible))
                depth_valid = np.isfinite(frame.depth_m) & (np.asarray(frame.depth_m) > 0)
                valid_px = int(np.count_nonzero((full > 0) & depth_valid))
                gt_info.append({"bbox_obj":full_bbox,"bbox_visib":visible_bbox,
                    "px_count_all":all_px,"px_count_valid":valid_px,"px_count_visib":vis_px,
                    "visib_fract":float(vis_px/all_px) if all_px else 0.0})
            write_json(scene_root/"scene_camera.json",{stem:scene_camera[stem]})
            write_json(scene_root/"scene_gt.json",{stem:gt})
            write_json(scene_root/"scene_gt_info.json",{stem:gt_info})
        write_json(root/"dataset_info.json",{"name":data.name,"format":"BOP","version":"1.0",
            "coordinate_source":"base_link","pose_export":"object_to_camera",
            "depth_encoding":"uint16 millimetres","diameter_policy":"metadata diameter_m or bounding-box diagonal fallback",
            "model_mesh_units":"millimetres","scene_count":scene_ids})
        return {"output":str(root),"scenes":sum(scene_ids.values()),"objects":len(model_info)}
