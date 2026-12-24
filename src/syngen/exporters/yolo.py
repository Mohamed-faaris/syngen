"""Independent YOLO instance-segmentation exporter."""
from __future__ import annotations
from pathlib import Path
import yaml, cv2
import numpy as np
from .base import BaseExporter
from .utils import write_rgb, bbox_from_mask

class YOLOExporter(BaseExporter):
    name = "yolo"
    def export(self, data, output):
        self.validate(data); root = Path(output); classes = {}; counts = {}
        for frame in data.frames:
            stem = "{:06d}".format(frame.image_id)
            write_rgb(root / "images" / frame.split / (stem + ".png"), frame.rgb)
            lines = []
            for obj in frame.objects:
                classes[obj.class_id] = obj.name
                mask = obj.visible_mask if obj.visible_mask is not None else obj.mask
                if mask is None: raise ValueError("YOLO segmentation requires a mask for object {}".format(obj.object_id))
                binary = (np.asarray(mask) > 0).astype(np.uint8)
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not contours: continue
                contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
                if len(contour) < 3:
                    x,y,w,h = bbox_from_mask(binary)
                    contour = np.asarray([[x,y],[x+w-1,y],[x+w-1,y+h-1],[x,y+h-1]])
                height, width = binary.shape; coords = []
                for x,y in contour: coords.extend((float(x)/width, float(y)/height))
                if len(coords) >= 6:
                    lines.append("{} {}".format(obj.class_id, " ".join("{:.6f}".format(v) for v in coords)))
            label = root / "labels" / frame.split / (stem + ".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\\n".join(lines) + ("\\n" if lines else ""), encoding="utf-8")
            counts[frame.split] = counts.get(frame.split, 0) + 1
        root.mkdir(parents=True, exist_ok=True)
        config = {"path": str(root.resolve()), "train": "images/train", "val": "images/val",
                  "test": "images/test", "names": {int(k): v for k,v in sorted(classes.items())}}
        (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return {"output": str(root), "splits": counts}
