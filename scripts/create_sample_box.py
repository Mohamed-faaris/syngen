#!/usr/bin/env python3
"""Generate a realistic sample white-and-blue product box (.glb) for quick testing.

Creates a valid glTF 2.0 binary (.glb) box with an embedded crisp white-and-blue
packaging texture so you can test both rendering backends immediately before
swapping in your own production 3D models via configs/models.yaml.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _make_white_blue_texture(size: int = 512) -> bytes:
    """Render a realistic white-and-blue retail packaging texture as PNG bytes."""
    img = Image.new("RGB", (size, size), (246, 247, 249))
    draw = ImageDraw.Draw(img)

    # Bold royal-blue header band & bottom accent stripe
    draw.rectangle([0, 0, size, int(size * 0.28)], fill=(22, 82, 198))
    draw.rectangle([0, int(size * 0.28), size, int(size * 0.32)], fill=(72, 148, 240))
    draw.rectangle([0, int(size * 0.86), size, size], fill=(18, 68, 168))

    # Minimal geometric emblem in the center white area
    cx, cy = size // 2, int(size * 0.58)
    r = int(size * 0.14)
    draw.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=16, outline=(22, 82, 198), width=10)
    draw.rectangle([cx - r // 2, cy - 12, cx + r // 2, cy + 12], fill=(22, 82, 198))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def create_sample_white_blue_box_glb(
    output_path: Path,
    width_m: float = 0.14,
    height_m: float = 0.20,
    depth_m: float = 0.08,
) -> Path:
    """Write a valid glTF 2.0 (.glb) textured box in standard glTF Y-up meters."""
    hx, hy, hz = width_m * 0.5, height_m * 0.5, depth_m * 0.5

    # 6 faces x 4 vertices = 24 vertices (Y-up glTF convention)
    face_defs = [
        # +Z front
        ([(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], (0, 0, 1)),
        # -Z back
        ([(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)], (0, 0, -1)),
        # +X right
        ([(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)], (1, 0, 0)),
        # -X left
        ([(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)], (-1, 0, 0)),
        # +Y top
        ([(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)], (0, 1, 0)),
        # -Y bottom
        ([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (0, -1, 0)),
    ]

    positions = []
    normals = []
    uvs = []
    indices = []

    for corners, n in face_defs:
        base = len(positions)
        positions.extend(corners)
        normals.extend([n] * 4)
        uvs.extend([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    pos_arr = np.array(positions, dtype=np.float32)
    norm_arr = np.array(normals, dtype=np.float32)
    uv_arr = np.array(uvs, dtype=np.float32)
    idx_arr = np.array(indices, dtype=np.uint16)
    tex_bytes = _make_white_blue_texture(512)

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    chunks = [
        _pad4(pos_arr.tobytes()),
        _pad4(norm_arr.tobytes()),
        _pad4(uv_arr.tobytes()),
        _pad4(idx_arr.tobytes()),
        _pad4(tex_bytes),
    ]
    offsets = []
    cur = 0
    for c in chunks:
        offsets.append(cur)
        cur += len(c)
    bin_blob = b"".join(chunks)

    gltf = {
        "asset": {"version": "2.0", "generator": "syngen-sample-box"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "white_blue_box"}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(pos_arr.tobytes()), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(norm_arr.tobytes()), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(uv_arr.tobytes()), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3], "byteLength": len(idx_arr.tobytes()), "target": 34963},
            {"buffer": 0, "byteOffset": offsets[4], "byteLength": len(tex_bytes)},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(pos_arr),
                "type": "VEC3",
                "min": pos_arr.min(axis=0).tolist(),
                "max": pos_arr.max(axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": 5126, "count": len(norm_arr), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv_arr), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": len(idx_arr), "type": "SCALAR"},
        ],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "textures": [{"sampler": 0, "source": 0}],
        "materials": [
            {
                "name": "white_blue_carton",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.02,
                    "roughnessFactor": 0.42,
                },
            }
        ],
        "meshes": [
            {
                "name": "white_blue_box_mesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ],
            }
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    rem = len(json_bytes) % 4
    if rem:
        json_bytes += b" " * (4 - rem)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    json_hdr = struct.pack("<I4s", len(json_bytes), b"JSON")
    bin_hdr = struct.pack("<I4s", len(bin_blob), b"BIN\x00")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(header + json_hdr + json_bytes + bin_hdr + bin_blob)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a sample white-and-blue .glb box model.")
    parser.add_argument(
        "--output",
        default="assets/models/sample_white_blue_box.glb",
        help="Destination .glb path",
    )
    parser.add_argument("--width", type=float, default=0.14)
    parser.add_argument("--height", type=float, default=0.20)
    parser.add_argument("--depth", type=float, default=0.08)
    args = parser.parse_args()
    out = create_sample_white_blue_box_glb(Path(args.output), args.width, args.height, args.depth)
    print(f"Created sample white-and-blue box GLB: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
