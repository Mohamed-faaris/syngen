#!/usr/bin/env python3
"""Convert a textured Wavefront .obj (+ .mtl + PNG textures) into a self-contained .glb.

Uses trimesh when installed, preserving per-material textures and applying optional
unit scaling (e.g., --scale 0.001 for millimeter CAD exports).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh


def convert_obj_to_glb(
    obj_path: Path,
    output_path: Path,
    scale: float = 0.001,
    rotate_y_180: bool = False,
) -> Path:
    scene = trimesh.load(str(obj_path), force="scene")
    if scale != 1.0:
        scene.apply_scale(scale)
    if rotate_y_180:
        rot = trimesh.transformations.rotation_matrix(np.pi, [0.0, 1.0, 0.0])
        scene.apply_transform(rot)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    glb_bytes = scene.export(file_type="glb")
    output_path.write_bytes(glb_bytes)
    print(f"Exported {output_path} ({len(glb_bytes):,} bytes) | extents={scene.extents}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert textured OBJ+MTL to GLB.")
    parser.add_argument("--input", required=True, help="Input .obj path")
    parser.add_argument("--output", required=True, help="Output .glb path")
    parser.add_argument("--scale", type=float, default=0.001, help="Unit scale (0.001 for mm -> m)")
    parser.add_argument("--rotate-y-180", action="store_true", help="Flip front/back around Y axis")
    args = parser.parse_args()
    convert_obj_to_glb(Path(args.input), Path(args.output), args.scale, args.rotate_y_180)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
