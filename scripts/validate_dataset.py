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
        stats[split] = {"images": len(images), "yolo_boxes": 0, "coco_anns": 0}

        if coco_path.exists():
            coco = json.loads(coco_path.read_text(encoding="utf-8"))
            stats[split]["coco_anns"] = len(coco.get("annotations", []))
            if len(coco.get("images", [])) != len(images):
                errors.append(f"[{split}] COCO image count mismatch: {len(coco.get('images', []))} vs {len(images)}")

        for img_path in images:
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            mask_path = mask_dir / f"{stem}.png"

            if lbl_dir.exists() and not lbl_path.exists():
                errors.append(f"[{split}] Missing YOLO label for {stem}")
            elif lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        errors.append(f"[{split}] Malformed YOLO line in {lbl_path.name}: {line}")
                        continue
                    vals = [float(x) for x in parts[1:]]
                    if any(v < 0.0 or v > 1.0 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                        errors.append(f"[{split}] Out-of-bounds YOLO box in {lbl_path.name}: {line}")
                    stats[split]["yolo_boxes"] += 1

            if mask_dir.exists() and not mask_path.exists():
                errors.append(f"[{split}] Missing instance mask PNG for {stem}")
            elif mask_path.exists():
                with Image.open(mask_path) as m_img:
                    mask = np.asarray(m_img)
                with Image.open(img_path) as r_img:
                    img_hw = (r_img.height, r_img.width)
                if mask.shape[:2] != img_hw:
                    errors.append(f"[{split}] Mask/image shape mismatch for {stem}")

    print(json.dumps({"stats": stats, "errors": errors}, indent=2))
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate SynGen output dataset.")
    parser.add_argument("--dataset-dir", required=True, help="Path to generated dataset directory")
    args = parser.parse_args()
    return validate_dataset(Path(args.dataset_dir))


if __name__ == "__main__":
    sys.exit(main())
