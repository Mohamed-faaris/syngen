"""Unified YOLO, COCO JSON, 16-bit Instance Mask PNG, and QC overlay exporter."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image

from syngen.backends.base import RenderFrame
from syngen.config.schemas import PipelineConfig
from syngen.ground_truth.instances import derive_instances, validate_instance_pass
from syngen.dataset.adapters import dataset_spec_from_pipeline_config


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
    # Keep full contour points so thin/fragmented visible masks do not vanish
    # when Douglas-Peucker simplification collapses them to a line.
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polygons: List[List[float]] = []
    for contour in contours:
        approx = cv2.approxPolyDP(contour, epsilon, True) if epsilon > 0.0 else contour
        if len(approx) < 3:
            approx = contour
        if len(approx) < 3:
            ys, xs = np.where(binary_mask > 0)
            if xs.size:
                x0, x1 = float(xs.min()), float(xs.max() + 1)
                y0, y1 = float(ys.min()), float(ys.max() + 1)
                approx = np.asarray([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]],
                                    dtype=np.float32)
        pts = approx.reshape(-1, 2)
        if len(pts) >= 3:
            polygons.append([float(coord) for xy in pts for coord in xy])
    return polygons


def _encode_uncompressed_rle(binary_mask: np.ndarray) -> Dict[str, Any]:
    """Encode a binary mask as COCO's uncompressed column-major RLE."""
    mask = np.asarray(binary_mask, dtype=np.uint8)
    if mask.ndim != 2:
        raise ValueError("COCO RLE expects a 2D binary mask")
    pixels = mask.reshape(-1, order="F")
    counts: List[int] = []
    previous = 0
    run_length = 0
    for value in pixels:
        current = int(value != 0)
        if current == previous:
            run_length += 1
        else:
            counts.append(run_length)
            run_length = 1
            previous = current
    counts.append(run_length)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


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
        self.dataset_spec = dataset_spec_from_pipeline_config(cfg)
        self.asset_manifest: List[Dict[str, Any]] = []
        self.out_dir = Path(cfg.output_dir)
        self.class_map = cfg.class_map()
        self._coco_state: Dict[str, Dict[str, Any]] = {}
        self._next_image_id: Dict[str, int] = {}
        self._next_ann_id: Dict[str, int] = {}
        self._qc_count: Dict[str, int] = {}
        self._quality_records: List[Dict[str, Any]] = []
        (self.out_dir / "quality").mkdir(parents=True, exist_ok=True)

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

    def set_asset_manifest(self, assets: List[Dict[str, Any]]) -> None:
        self.asset_manifest = list(assets)

    def record_quality(self, sample_id: str, report: Any) -> None:
        """Persist generation-time quality results; this is not model evaluation."""
        record = {
            "sample_id": sample_id,
            "accepted": bool(report.accepted),
            "errors": list(report.errors),
            "warnings": list(report.warnings),
        }
        self._quality_records.append(record)
        with (self.out_dir / "quality" / "validation.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def _extract_instances(self, frame: RenderFrame) -> Tuple[List[InstanceAnnotation], np.ndarray]:
        f_cfg = self.cfg.annotations.filtering
        validate_instance_pass(frame.instance_mask, frame.instance_to_class, frame.rgb.shape[:2])
        records, clean_mask = derive_instances(
            frame.instance_mask,
            frame.instance_to_class,
            frame.unoccluded_areas,
            min_area_px=f_cfg.min_bbox_area_px,
            min_visibility_ratio=f_cfg.min_visibility_ratio,
        )
        instances: List[InstanceAnnotation] = []
        for record in records:
            x_min, y_min, bw, bh = record.bbox_xywh
            if bw < f_cfg.min_bbox_side_px or bh < f_cfg.min_bbox_side_px:
                clean_mask[clean_mask == record.instance_id] = 0
                continue
            binary = (clean_mask == record.instance_id).astype(np.uint8)
            coco_uses_polygons = (
                self.cfg.annotations.coco.segmentation_mode == "polygon"
                and self.cfg.annotations.coco.include_polygons
            )
            need_polygons = self.cfg.annotations.formats.yolo or coco_uses_polygons
            polygons = (
                _extract_polygons(binary, self.cfg.annotations.coco.polygon_simplify_epsilon)
                if need_polygons else []
            )
            instances.append(InstanceAnnotation(
                instance_id=record.instance_id,
                class_id=record.class_id,
                class_name=self.class_map.get(record.class_id, str(record.class_id)),
                bbox_xywh=(x_min, y_min, bw, bh),
                area_px=record.area_px,
                visibility_ratio=record.visibility_ratio,
                polygons=polygons,
            ))
        return instances, clean_mask

    def add_frame(self, frame: RenderFrame, rgb_final: np.ndarray, scene_artifact: Any = None) -> List[InstanceAnnotation]:
        split = frame.plan.split
        coco_uses_polygons = (
            self.cfg.annotations.coco.segmentation_mode == "polygon"
            and self.cfg.annotations.coco.include_polygons
        )
        stem = f"{frame.plan.environment_name}_{frame.plan.frame_index:06d}"
        h, w = rgb_final.shape[:2]
        if scene_artifact is not None:
            metadata_dir = self.out_dir / "metadata"
            metadata_dir.mkdir(parents=True, exist_ok=True)
            scenario = scene_artifact.scenario
            scenario_payload = asdict(scenario) if scenario is not None else {}
            camera = frame.plan.camera
            camera_payload = asdict(camera) if camera is not None else None
            camera_intrinsics = (list(camera.intrinsics(w, h)) if camera is not None else None)
            scenario_payload.update({
                "scene_id": scene_artifact.scene_id,
                "frame_index": int(frame.plan.frame_index),
                "seed": int(frame.plan.seed),
                "environment": frame.plan.environment_name,
                "camera": camera_payload,
                "camera_intrinsics_px": camera_intrinsics,
                "camera_intrinsics_order": ["fx", "fy", "cx", "cy"],
                "camera_extrinsics": ({"position": list(camera.position),
                                       "look_at": list(camera.look_at),
                                       "roll_deg": float(camera.roll_deg)} if camera else None),
                "instance_registry": list(scene_artifact.metadata.get("instance_registry", [])),
                "scene_artifact": {
                    "format": "usd_snapshot" if scene_artifact.snapshot is not None else "scene_plan_compat",
                    "usd_path": scene_artifact.snapshot.usd_path if scene_artifact.snapshot is not None else None,
                    "snapshot_id": scene_artifact.snapshot.snapshot_id if scene_artifact.snapshot is not None else None,
                    "snapshot_manifest": scene_artifact.metadata.get("snapshot_manifest"),
                },
            })
            with (metadata_dir / "scenarios.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(scenario_payload, default=str) + "\n")
            render_payload = {
                "scene_id": scene_artifact.scene_id,
                "engine": self.cfg.runtime.backend,
                "width": int(w),
                "height": int(h),
                "seed": int(frame.plan.seed),
                "backend_metadata": frame.metadata,
                "snapshot_id": scene_artifact.snapshot.snapshot_id if scene_artifact.snapshot is not None else None,
                "scene_usd_path": scene_artifact.snapshot.usd_path if scene_artifact.snapshot is not None else None,
                "camera_intrinsics_px": camera_intrinsics,
                "camera_intrinsics_order": ["fx", "fy", "cx", "cy"],
                "camera_extrinsics": ({"position": list(camera.position),
                                       "look_at": list(camera.look_at),
                                       "roll_deg": float(camera.roll_deg)} if camera else None),
            }
            with (metadata_dir / "render_runs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(render_payload, default=str) + "\n")

        # 1. Save RGB image
        img_rel = f"images/{split}/{stem}.png"
        Image.fromarray(rgb_final).save(self.out_dir / img_rel)

        # 2. Extract filtered instance annotations
        instances, clean_mask = self._extract_instances(frame)

        # 3. YOLO labels
        if self.cfg.annotations.formats.yolo:
            yolo_lines: List[str] = []
            for ann in instances:
                # YOLO instance-segmentation format: class followed by normalized polygon points.
                # A single external contour is used because the standard YOLO row represents one ring.
                if not ann.polygons:
                    continue
                polygon = max(
                    ann.polygons,
                    key=lambda pts: cv2.contourArea(np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)),
                )
                coords = []
                for index in range(0, len(polygon), 2):
                    coords.extend((polygon[index] / w, polygon[index + 1] / h))
                if len(coords) >= 6:
                    yolo_lines.append("{} {}".format(
                        ann.class_id, " ".join("{:.6f}".format(value) for value in coords)))
            (self.out_dir / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
                encoding="utf-8",
            )

        # 4. Instance Segmentation PNGs (16-bit exact IDs + optional colorized preview)
        if self.cfg.annotations.formats.instance_masks:
            if int(clean_mask.max(initial=0)) <= 65535:
                Image.fromarray(clean_mask.astype(np.uint16)).save(self.out_dir / "masks" / split / f"{stem}.png")
            else:
                # Keep exact uint32 IDs when a scene exceeds the PNG-16 ID range.
                np.save(self.out_dir / "masks" / split / f"{stem}.npy", clean_mask.astype(np.uint32))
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
                    "seed": int(frame.plan.seed),
                    "scene_id": scene_artifact.scene_id if scene_artifact is not None else None,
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
                        "instance_id": int(ann.instance_id),
                        "segmentation": (
                            _encode_uncompressed_rle(clean_mask == ann.instance_id)
                            if not coco_uses_polygons
                            else ann.polygons
                        ),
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

        specification = asdict(self.dataset_spec)
        (self.out_dir / "specification.json").write_text(
            json.dumps(specification, indent=2), encoding="utf-8")
        (self.out_dir / "classes.json").write_text(
            json.dumps([asdict(item) for item in self.dataset_spec.classes], indent=2), encoding="utf-8")
        (self.out_dir / "assets.json").write_text(
            json.dumps(self.asset_manifest, indent=2), encoding="utf-8")
        (self.out_dir / "dataset.json").write_text(json.dumps({
            "name": self.dataset_spec.name,
            "generator": "syngen",
            "generator_version": "0.2.0",
            "seed": self.dataset_spec.seed,
            "specification": "specification.json",
            "classes": "classes.json",
            "assets": "assets.json",
        }, indent=2), encoding="utf-8")

        quality_summary = {
            "samples_checked": len(self._quality_records),
            "accepted": sum(1 for item in self._quality_records if item["accepted"]),
            "rejected": sum(1 for item in self._quality_records if not item["accepted"]),
            "records_file": "quality/validation.jsonl",
        }
        (self.out_dir / "quality" / "validation.json").write_text(
            json.dumps(quality_summary, indent=2), encoding="utf-8")

        summary = {
            "project_name": self.cfg.project_name,
            "backend": self.cfg.runtime.backend,
            "quality": quality_summary,
            "assets": len(self.asset_manifest),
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
