#!/usr/bin/env python3
"""Validate generated SynGen dataset integrity across YOLO, COCO JSON, and Instance PNGs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def validate_dataset(dataset_dir: Path) -> int:
    errors = []
    stats = {}

    for split in ("train", "val", "test"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        mask_dir = dataset_dir / "masks" / split
        coco_path = dataset_dir / "annotations" / f"instances_{split}.json"

        images = sorted(img_dir.glob("*.png")) if img_dir.exists() else []
        stats[split] = {"images": len(images), "yolo_instances": 0, "coco_anns": 0}
        coco_stem_to_id = {}
        coco_ann_counts = {}

        if coco_path.exists():
            coco = json.loads(coco_path.read_text(encoding="utf-8"))
            stats[split]["coco_anns"] = len(coco.get("annotations", []))
            coco_images = {int(item["id"]): item for item in coco.get("images", [])}
            coco_stem_to_id = {Path(item["file_name"]).stem: int(item["id"])
                               for item in coco.get("images", [])}
            coco_ann_counts = {image_id: 0 for image_id in coco_images}
            for ann in coco.get("annotations", []):
                image_id = int(ann.get("image_id", -1))
                coco_ann_counts[image_id] = coco_ann_counts.get(image_id, 0) + 1
            if len(coco_images) != len(images):
                errors.append(f"[{split}] COCO image count mismatch: {len(coco_images)} vs {len(images)}")
            for ann in coco.get("annotations", []):
                image = coco_images.get(int(ann.get("image_id", -1)))
                if image is None:
                    errors.append(f"[{split}] COCO annotation {ann.get('id')} references unknown image")
                    continue
                width, height = int(image["width"]), int(image["height"])
                bbox = ann.get("bbox", [])
                if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
                    errors.append(f"[{split}] COCO annotation {ann.get('id')} has invalid bbox")
                elif bbox[0] < 0 or bbox[1] < 0 or bbox[0] + bbox[2] > width + 1 or bbox[1] + bbox[3] > height + 1:
                    errors.append(f"[{split}] COCO annotation {ann.get('id')} bbox is outside image bounds")
                segmentation = ann.get("segmentation")
                if isinstance(segmentation, dict):
                    size = segmentation.get("size", [])
                    counts = segmentation.get("counts")
                    if size != [height, width]:
                        errors.append(f"[{split}] COCO RLE size mismatch for annotation {ann.get('id')}")
                    if isinstance(counts, list):
                        if any(not isinstance(value, int) or value < 0 for value in counts) or sum(counts) != height * width:
                            errors.append(f"[{split}] Invalid uncompressed COCO RLE for annotation {ann.get('id')}")
                    elif not isinstance(counts, (str, bytes)):
                        errors.append(f"[{split}] Unsupported COCO RLE counts for annotation {ann.get('id')}")
                elif isinstance(segmentation, list):
                    if not segmentation or any(not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 for poly in segmentation):
                        errors.append(f"[{split}] Invalid COCO polygon segmentation for annotation {ann.get('id')}")
                else:
                    errors.append(f"[{split}] Unsupported COCO segmentation for annotation {ann.get('id')}")

        for img_path in images:
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            mask_path = mask_dir / f"{stem}.png"

            if lbl_dir.exists() and not lbl_path.exists():
                errors.append(f"[{split}] Missing YOLO label for {stem}")
            elif lbl_path.exists():
                image_yolo_count = 0
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                        errors.append(f"[{split}] Malformed YOLO segmentation line in {lbl_path.name}: {line}")
                        continue
                    try:
                        vals = [float(x) for x in parts[1:]]
                    except ValueError:
                        errors.append(f"[{split}] Non-numeric YOLO coordinates in {lbl_path.name}: {line}")
                        continue
                    if any(v < 0.0 or v > 1.0 for v in vals):
                        errors.append(f"[{split}] Out-of-bounds YOLO polygon in {lbl_path.name}: {line}")
                    stats[split]["yolo_instances"] += 1
                    image_yolo_count += 1
                image_id = coco_stem_to_id.get(stem)
                if image_id is not None:
                    expected_count = coco_ann_counts.get(image_id, 0)
                    if image_yolo_count != expected_count:
                        errors.append(
                            f"[{split}] YOLO/COCO instance count mismatch for {stem}: "
                            f"{image_yolo_count} vs {expected_count}"
                        )

            mask_npy = mask_dir / f"{stem}.npy"
            if mask_dir.exists() and not mask_path.exists() and not mask_npy.exists():
                errors.append(f"[{split}] Missing instance mask for {stem}")
            elif mask_path.exists() or mask_npy.exists():
                if mask_npy.exists():
                    mask = np.load(mask_npy, allow_pickle=False)
                else:
                    with Image.open(mask_path) as m_img:
                        mask = np.asarray(m_img)
                with Image.open(img_path) as r_img:
                    img_hw = (r_img.height, r_img.width)
                if mask.shape[:2] != img_hw:
                    errors.append(f"[{split}] Mask/image shape mismatch for {stem}")
                if mask.dtype.kind not in "ui":
                    errors.append(f"[{split}] Instance mask must use integer IDs for {stem}")

    print(json.dumps({"stats": stats, "errors": errors}, indent=2))
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate SynGen output dataset.")
    parser.add_argument("--dataset-dir", required=True, help="Path to generated dataset directory")
    args = parser.parse_args()
    return validate_dataset(Path(args.dataset_dir))


if __name__ == "__main__":
    sys.exit(main())
