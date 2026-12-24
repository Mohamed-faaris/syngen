"""Independent COCO instance-segmentation exporter."""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from .base import BaseExporter
from .utils import write_rgb

def _rle(mask):
    pixels = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    counts, previous, run = [], 0, 0
    for value in pixels:
        current = int(value != 0)
        if current == previous: run += 1
        else: counts.append(run); run, previous = 1, current
    counts.append(run)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}

class COCOExporter(BaseExporter):
    name = "coco"
    def export(self, data, output):
        self.validate(data); root = Path(output)
        categories = {}; state = defaultdict(lambda: {"images": [], "annotations": []}); ann_id = 1
        for frame in data.frames:
            stem = "{:06d}.png".format(frame.image_id)
            rel = "images/{}/{}".format(frame.split, stem)
            write_rgb(root / rel, frame.rgb); h, w = frame.rgb.shape[:2]
            state[frame.split]["images"].append({"id": int(frame.image_id), "file_name": rel, "width": w, "height": h})
            for obj in frame.objects:
                categories[obj.class_id] = obj.name
                mask = obj.visible_mask if obj.visible_mask is not None else obj.mask
                if mask is None: raise ValueError("COCO requires a mask for object {}".format(obj.object_id))
                binary = np.asarray(mask) > 0
                if not np.any(binary):
                    continue
                ys, xs = np.nonzero(binary)
                bbox = list(obj.bbox_2d) if obj.bbox_2d is not None else (
                    [int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)] if xs.size else [0,0,0,0])
                state[frame.split]["annotations"].append({
                    "id": ann_id, "image_id": int(frame.image_id), "category_id": int(obj.class_id),
                    "bbox": bbox, "area": int(binary.sum()), "iscrowd": 0, "instance_id": int(obj.object_id),
                    "segmentation": _rle(binary), "visibility": float(obj.visibility) if obj.visibility is not None else None})
                ann_id += 1
        for split, payload in state.items():
            payload.update({"info": {"description": data.name, "version": "1.0", "generator": "syngen"},
                            "licenses": [], "categories": [{"id": int(k), "name": v, "supercategory": "object"}
                                                           for k, v in sorted(categories.items())]})
            (root / "annotations").mkdir(parents=True, exist_ok=True)
            (root / "annotations" / ("instances_{}.json".format(split))).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"output": str(root), "splits": {k: len(v["images"]) for k, v in state.items()}}
