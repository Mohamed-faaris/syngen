#!/usr/bin/env python3
"""Rebuild YOLO-seg labels from lossless COCO RLE masks."""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from pycocotools.coco import COCO


def polygons(mask: np.ndarray, epsilon: float):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    result = []
    for contour in contours:
        approx = cv2.approxPolyDP(contour, epsilon, True) if epsilon > 0 else contour
        if len(approx) < 3:
            approx = contour
        if len(approx) < 3:
            ys, xs = np.where(mask > 0)
            if xs.size:
                x0, x1 = float(xs.min()), float(xs.max() + 1)
                y0, y1 = float(ys.min()), float(ys.max() + 1)
                approx = np.asarray([[[x0,y0]],[[x1,y0]],[[x1,y1]],[[x0,y1]]],dtype=np.float32)
        pts = approx.reshape(-1, 2)
        if len(pts) >= 3:
            result.append(pts.astype(np.float64))
    return result


def polygon_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) * 0.5


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Defaults to dataset/labels; use a temporary path for dry runs')
    parser.add_argument('--epsilon', type=float, default=1.5)
    args = parser.parse_args()
    root = args.dataset.resolve()
    output = (args.output_dir or (root / 'labels')).resolve()
    total = 0
    for split in ('train','val','test'):
        coco_path = root / 'annotations' / f'instances_{split}.json'
        if not coco_path.is_file():
            continue
        coco = COCO(str(coco_path))
        image_rows = {int(image['id']): image for image in coco.dataset.get('images', [])}
        annotations = {}
        for ann in coco.dataset.get('annotations', []):
            annotations.setdefault(int(ann['image_id']), []).append(ann)
        split_out = output / split
        split_out.mkdir(parents=True, exist_ok=True)
        split_count = 0
        for image_id, image in image_rows.items():
            width, height = int(image['width']), int(image['height'])
            label_path = split_out / (Path(image['file_name']).stem + '.txt')
            rows = []
            for ann in annotations.get(image_id, []):
                mask = coco.annToMask(ann)
                polys = polygons(mask, args.epsilon)
                if not polys:
                    continue
                poly = max(polys, key=polygon_area)
                coords = []
                for x, y in poly:
                    coords.extend((min(max(float(x) / width, 0.0), 1.0),
                                   min(max(float(y) / height, 0.0), 1.0)))
                if len(coords) >= 6:
                    rows.append(str(int(ann['category_id'])) + ' ' +
                                ' '.join(f'{value:.6f}' for value in coords))
            label_path.write_text(('\n'.join(rows) + '\n') if rows else '', encoding='utf-8')
            split_count += len(rows)
        print(f'{split}: {split_count} YOLO polygons from {len(image_rows)} COCO images')
        total += split_count
    print(f'total YOLO instances: {total}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
