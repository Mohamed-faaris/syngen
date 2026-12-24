"""Shared serialization helpers."""
from __future__ import annotations
from pathlib import Path
import json, shutil
import numpy as np
from PIL import Image
from syngen.ground_truth.api import quaternion_xyzw_to_matrix

def write_rgb(path, rgb):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(path)

def write_mask(path, mask):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(mask)
    if arr.ndim != 2: raise ValueError("Masks must be 2D")
    # DatasetFrame masks are per-object binary masks, not an instance-ID image.
    Image.fromarray((arr > 0).astype(np.uint8), mode="L").save(path)

def write_depth_mm(path, depth_m):
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim != 2: raise ValueError("Depth must be 2D")
    valid = np.isfinite(depth) & (depth > 0)
    if np.any(depth[valid] > 65.535):
        raise ValueError("uint16 depth export supports valid depths up to 65.535 metres")
    encoded = np.zeros(depth.shape, dtype=np.uint16)
    encoded[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(encoded, mode="I;16").save(path)

def write_json(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

def bbox_from_mask(mask):
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    if not xs.size: return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)]

def quaternion_pose_to_matrix(position, orientation_xyzw):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quaternion_xyzw_to_matrix(orientation_xyzw)
    transform[:3, 3] = np.asarray(position, dtype=np.float64)
    return transform

def copy_model(source, destination):
    src = Path(source).expanduser().resolve()
    if not src.is_file(): raise FileNotFoundError("Object model does not exist: {}".format(src))
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    if src != destination.resolve(): shutil.copy2(src, destination)
