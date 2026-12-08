"""Unified YOLO, COCO JSON, 16-bit Instance Mask PNG, and QC overlay exporter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image

from syngen.backends.base import RenderFrame
from syngen.config.schemas import PipelineConfig


@dataclass
class InstanceAnnotation:
    instance_id: int
    class_id: int
    class_name: str
    bbox_xywh: Tuple[int, int, int, int]
    area_px: int
    visibility_ratio: float
    polygons: List[List[float]]


def _extract_polygons(binary_mask: np.ndarray, epsilon: float) -> List[List[float]]:
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: List[List[float]] = []
    for cnt in contours:
        if epsilon > 0.0:
            cnt = cv2.approxPolyDP(cnt, epsilon, True)
        pts = cnt.reshape(-1, 2)
        if len(pts) < 3:
            continue
        poly = [float(coord) for xy in pts for coord in xy]
        if len(poly) >= 6:
            polygons.append(poly)
    return polygons


def _color_for_instance(iid: int) -> Tuple[int, int, int]:
    palette = [
        (37, 117, 252),
        (234, 67, 53),
        (52, 168, 83),
        (251, 188, 4),
        (161, 66, 244),
        (0, 172, 193),
        (255, 112, 67),
    ]
    return palette[(iid - 1) % len(palette)]


class DatasetExporter:
    """Writes rendered frames into YOLO, COCO JSON, Instance PNG, and QC directories."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.out_dir = Path(cfg.output_dir)
        self.class_map = cfg.class_map()
        self._coco_state: Dict[str, Dict[str, Any]] = {}
        self._next_image_id: Dict[str, int] = {}
        self._next_ann_id: Dict[str, int] = {}
        self._qc_count: Dict[str, int] = {}

        for split in ("train", "val", "test"):
            (self.out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            if cfg.annotations.formats.yolo:
                (self.out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
            if cfg.annotations.formats.instance_masks:
                (self.out_dir / "masks" / split).mkdir(parents=True, exist_ok=True)
            if cfg.annotations.qc_overlays.enabled:
                (self.out_dir / "qc" / split).mkdir(parents=True, exist_ok=True)

            self._coco_state[split] = {
                "info": {
                    "description": cfg.project_name,
                    "version": "1.0",
                    "generator": "syngen",
                },
                "licenses": [],
                "categories": [
                    {"id": int(cid), "name": cname, "supercategory": "object"}
                    for cid, cname in sorted(self.class_map.items())
                ],
                "images": [],
                "annotations": [],
            }
            self._next_image_id[split] = 1
            self._next_ann_id[split] = 1
            self._qc_count[split] = 0

        if cfg.annotations.formats.coco:
            (self.out_dir / "annotations").mkdir(parents=True, exist_ok=True)

    def _extract_instances(self, frame: RenderFrame) -> Tuple[List[InstanceAnnotation], np.ndarray]:
        f_cfg = self.cfg.annotations.filtering
        h, w = frame.instance_mask.shape
        clean_mask = np.zeros_like(frame.instance_mask, dtype=np.uint16)
        instances: List[InstanceAnnotation] = []

        for iid, class_id in sorted(frame.instance_to_class.items()):
            binary = (frame.instance_mask == iid).astype(np.uint8)
            area_px = int(binary.sum())
            if area_px < f_cfg.min_bbox_area_px:
                continue

            if frame.unoccluded_areas and frame.unoccluded_areas.get(iid, 0) > 0:
                vis_ratio = min(1.0, float(area_px) / float(frame.unoccluded_areas[iid]))
            else:
                vis_ratio = 1.0
            if vis_ratio < f_cfg.min_visibility_ratio:
                continue

            ys, xs = np.nonzero(binary)
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
            if f_cfg.clip_boxes_to_image:
                x_min = max(0, min(w - 1, x_min))
                x_max = max(0, min(w - 1, x_max))
                y_min = max(0, min(h - 1, y_min))
                y_max = max(0, min(h - 1, y_max))

            bw = x_max - x_min + 1
            bh = y_max - y_min + 1
            if bw < f_cfg.min_bbox_side_px or bh < f_cfg.min_bbox_side_px:
                continue

            polygons = (
                _extract_polygons(binary, self.cfg.annotations.coco.polygon_simplify_epsilon)
                if self.cfg.annotations.coco.include_polygons
                else []
            )
            clean_mask[binary > 0] = iid
            instances.append(
                InstanceAnnotation(
                    instance_id=iid,
                    class_id=class_id,
                    class_name=self.class_map.get(class_id, str(class_id)),
                    bbox_xywh=(x_min, y_min, bw, bh),
                    area_px=area_px,
                    visibility_ratio=vis_ratio,
                    polygons=polygons,
                )
            )
        return instances, clean_mask

    def add_frame(self, frame: RenderFrame, rgb_final: np.ndarray) -> List[InstanceAnnotation]:
        split = frame.plan.split
        stem = f"{frame.plan.environment_name}_{frame.plan.frame_index:06d}"
        h, w = rgb_final.shape[:2]

        # 1. Save RGB image
        img_rel = f"images/{split}/{stem}.png"
        Image.fromarray(rgb_final).save(self.out_dir / img_rel)

        # 2. Extract filtered instance annotations
        instances, clean_mask = self._extract_instances(frame)

        # 3. YOLO labels
        if self.cfg.annotations.formats.yolo:
            yolo_lines: List[str] = []
            for ann in instances:
                x, y, bw, bh = ann.bbox_xywh
                cx = (x + 0.5 * bw) / w
                cy = (y + 0.5 * bh) / h
                nw = bw / w
                nh = bh / h
                yolo_lines.append(f"{ann.class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            (self.out_dir / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
                encoding="utf-8",
            )

        # 4. Instance Segmentation PNGs (16-bit exact IDs + optional colorized preview)
        if self.cfg.annotations.formats.instance_masks:
            Image.fromarray(clean_mask).save(self.out_dir / "masks" / split / f"{stem}.png")
            if self.cfg.annotations.masks.save_color_preview:
                color_mask = np.zeros((h, w, 3), dtype=np.uint8)
                for ann in instances:
                    color_mask[clean_mask == ann.instance_id] = _color_for_instance(ann.instance_id)
                Image.fromarray(color_mask).save(self.out_dir / "masks" / split / f"{stem}_color.png")

        # 5. COCO JSON entries
        if self.cfg.annotations.formats.coco:
            img_id = self._next_image_id[split]
            self._next_image_id[split] += 1
            self._coco_state[split]["images"].append(
                {
                    "id": img_id,
                    "file_name": img_rel,
                    "width": w,
                    "height": h,
                    "environment": frame.plan.environment_name,
                    "kelvin": round(frame.plan.lighting.kelvin, 1),
                }
            )
            for ann in instances:
                ann_id = self._next_ann_id[split]
                self._next_ann_id[split] += 1
                x, y, bw, bh = ann.bbox_xywh
                self._coco_state[split]["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": int(ann.class_id),
                        "bbox": [int(x), int(y), int(bw), int(bh)],
                        "area": int(ann.area_px),
                        "iscrowd": 0,
                        "segmentation": ann.polygons,
                        "visibility": round(ann.visibility_ratio, 3),
                    }
                )

        # 6. QC debug overlays
        qc_cfg = self.cfg.annotations.qc_overlays
        if qc_cfg.enabled and self._qc_count[split] < qc_cfg.max_samples_per_split:
            self._write_qc_overlay(rgb_final, clean_mask, instances, split, stem)
            self._qc_count[split] += 1

        return instances

    def _write_qc_overlay(
        self,
        rgb: np.ndarray,
        clean_mask: np.ndarray,
        instances: List[InstanceAnnotation],
        split: str,
        stem: str,
    ) -> None:
        qc_cfg = self.cfg.annotations.qc_overlays
        canvas = rgb.copy()
        if qc_cfg.draw_masks and instances:
            overlay = canvas.copy()
            for ann in instances:
                overlay[clean_mask == ann.instance_id] = _color_for_instance(ann.instance_id)
            canvas = cv2.addWeighted(canvas, 0.72, overlay, 0.28, 0)

        bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        for ann in instances:
            x, y, bw, bh = ann.bbox_xywh
            r, g, b = _color_for_instance(ann.instance_id)
            color_bgr = (b, g, r)
            if qc_cfg.draw_bboxes:
                cv2.rectangle(bgr, (x, y), (x + bw, y + bh), color_bgr, 2)
            if qc_cfg.draw_labels:
                label = f"{ann.class_name} #{ann.instance_id} ({ann.visibility_ratio:.0%})"
                cv2.putText(
                    bgr,
                    label,
                    (x, max(16, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color_bgr,
                    1,
                    cv2.LINE_AA,
                )
        cv2.imwrite(str(self.out_dir / "qc" / split / f"{stem}_qc.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

    def finalize(self) -> Dict[str, Any]:
        """Write COCO JSON files, YOLO data.yaml, and dataset_summary.json."""
        if self.cfg.annotations.formats.coco:
            for split, coco_dict in self._coco_state.items():
                out_json = self.out_dir / "annotations" / f"instances_{split}.json"
                out_json.write_text(json.dumps(coco_dict, indent=2), encoding="utf-8")

        if self.cfg.annotations.formats.yolo:
            data_yaml = {
                "path": str(self.out_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {int(k): v for k, v in sorted(self.class_map.items())},
            }
            (self.out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

        summary = {
            "project_name": self.cfg.project_name,
            "backend": self.cfg.runtime.backend,
            "splits": {
                split: {
                    "images": len(self._coco_state[split]["images"]),
                    "annotations": len(self._coco_state[split]["annotations"]),
                }
                for split in ("train", "val", "test")
            },
        }
        (self.out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
