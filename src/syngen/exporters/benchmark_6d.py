"""Custom robotics-oriented 6D dataset exporter using base_link poses."""
from pathlib import Path
from .base import BaseExporter
from .utils import write_rgb, write_mask, write_json, write_depth_mm, copy_model

class Benchmark6DExporter(BaseExporter):
    name = "benchmark_6d"
    def export(self, data, output):
        self.validate(data); root = Path(output); models = {}; info = {}; indexes = {}; counts = {}
        for frame in data.frames:
            for obj in frame.objects:
                model_id = int(obj.model_id if obj.model_id is not None else obj.class_id)
                source = data.models.get(model_id) or obj.model_path
                if source: models[int(obj.model_id if obj.model_id is not None else obj.class_id)] = source
        for oid, source in sorted(models.items()):
            src = Path(source)
            model_file = str(src)
            if src.suffix.lower() == ".ply":
                filename = "obj_{:06d}.ply".format(oid); copy_model(source, root / "models" / filename)
                model_file = "models/" + filename
            obj = next(o for f in data.frames for o in f.objects
                       if int(o.model_id if o.model_id is not None else o.class_id) == oid)
            info[str(oid)] = {"name": obj.name, "model": model_file,
                "dimensions": {"x": float(obj.dimensions[0]), "y": float(obj.dimensions[1]),
                               "z": float(obj.dimensions[2]), "unit": "meter"},
                "origin": "object_local_frame", "units": "meter", "symmetry": dict(obj.symmetry)}
        for frame in data.frames:
            split_root = root / frame.split; stem = "{:06d}".format(frame.image_id)
            write_rgb(split_root / "rgb" / (stem + ".png"), frame.rgb)
            depth_rel = None
            if frame.depth_m is not None:
                depth_rel = "depth/{}.png".format(stem); write_depth_mm(split_root / depth_rel, frame.depth_m)
            objects = []
            for obj in frame.objects:
                visible_rel = full_rel = None
                if obj.visible_mask is not None:
                    visible_rel = "masks/{}_{}.png".format(stem, obj.object_id)
                    write_mask(split_root / visible_rel, obj.visible_mask)
                if obj.mask is not None:
                    full_rel = "masks/{}_{}_full.png".format(stem, obj.object_id)
                    write_mask(split_root / full_rel, obj.mask)
                objects.append({
                    "object_id": int(obj.object_id), "class_id": int(obj.class_id), "name": obj.name,
                    "pose": {"frame_id": "base_link", "position": list(map(float,obj.position)),
                             "orientation_xyzw": list(map(float,obj.orientation_xyzw))},
                    "dimensions": {"x": float(obj.dimensions[0]), "y": float(obj.dimensions[1]),
                                   "z": float(obj.dimensions[2]), "unit": "meter", "frame_id": "object_local_frame"},
                    "bounding_box_3d": {"frame_id": "base_link", "min": obj.bbox_3d_min,
                                        "max": obj.bbox_3d_max} if obj.bbox_3d_min is not None else None,
                    "bounding_box_2d": list(obj.bbox_2d) if obj.bbox_2d is not None else None,
                    "keypoints_3d": dict(obj.keypoints_3d), "keypoints_3d_frame": "base_link",
                    "visibility": obj.visibility, "symmetry": dict(obj.symmetry),
                    "symmetry_frame": "object_local_frame", "mask": full_rel, "visible_mask": visible_rel,
                    "model": info.get(str(obj.model_id if obj.model_id is not None else obj.class_id), {}).get("model"),
                    "model_id": int(obj.model_id if obj.model_id is not None else obj.class_id),
                    "metadata": dict(obj.metadata)})
            annotation = {
                "image_id": int(frame.image_id),
                "image": {"rgb": "rgb/{}.png".format(stem), "depth": depth_rel,
                          "width": int(frame.rgb.shape[1]), "height": int(frame.rgb.shape[0])},
                "coordinate_system": {"reference_frame": "base_link", "handedness": "right",
                    "position_unit": "meter", "rotation_format": "quaternion_xyzw"},
                "camera": {"frame_id": frame.camera.frame_id,
                    "pose": {"frame_id": "base_link", "position": list(map(float,frame.camera.position)),
                             "orientation_xyzw": list(map(float,frame.camera.orientation_xyzw))},
                    "intrinsics": dict(frame.camera.intrinsics), "distortion": dict(frame.camera.distortion)},
                "objects": objects, "metadata": dict(frame.metadata)}
            write_json(split_root / "annotations" / (stem + ".json"), annotation)
            indexes.setdefault(frame.split, []).append({"image_id": int(frame.image_id),
                "rgb": "rgb/{}.png".format(stem), "depth": depth_rel,
                "annotation": "annotations/{}.json".format(stem)})
            counts[frame.split] = counts.get(frame.split,0)+1
        for split, rows in indexes.items(): write_json(root / split / "frames.json", {"frames": rows})
        write_json(root / "models" / "models_info.json", {"objects": info})
        modalities = ["rgb", "camera_pose", "object_pose", "object_geometry"]
        if any(frame.depth_m is not None for frame in data.frames):
            modalities.append("depth")
        if any(obj.mask is not None for frame in data.frames for obj in frame.objects):
            modalities.append("full_instance_masks")
        if any(obj.visible_mask is not None for frame in data.frames for obj in frame.objects):
            modalities.append("visible_instance_masks")
        dataset_info = {"name": data.name, "version": "1.0.0",
            "task": "6d_object_pose_estimation",
            "coordinate_system": {"reference_frame": "base_link", "handedness": "right",
                "position_unit": "meter", "rotation_format": "quaternion_xyzw"},
            "modalities": modalities, "image": {"format":"png","color_space":"RGB"},
            "splits": counts, "metadata": dict(data.metadata)}
        if "depth" in modalities:
            dataset_info["depth"] = {"format":"uint16","unit":"millimeter","invalid_value":0}
        write_json(root / "dataset_info.json", dataset_info)
        return {"output": str(root), "splits": counts, "objects": len(info)}
