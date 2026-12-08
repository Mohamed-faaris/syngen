#!/usr/bin/env python3
"""Config-driven downloader for open-licensed 3D .glb distractor models and CC0 HDRIs.

Reads all URLs, Poly Haven asset IDs, and destination folders from configs/assets_sources.yaml
with zero hardcoded links.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import urllib.request
from pathlib import Path

import trimesh
import yaml


USER_AGENT = "SynGen-AssetDownloader/0.1"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_polyhaven_model(asset_id: str, resolution: str, out_glb: Path) -> None:
    files_meta = _fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    gltf_section = files_meta.get("gltf", {})
    if resolution not in gltf_section:
        resolution = next(iter(gltf_section.keys()))
    entry = gltf_section[resolution]["gltf"]

    with tempfile.TemporaryDirectory(prefix=f"ph_{asset_id}_") as tmp:
        tmp_dir = Path(tmp)
        gltf_path = tmp_dir / f"{asset_id}.gltf"
        _download_file(entry["url"], gltf_path)
        for rel_path, inc in entry.get("include", {}).items():
            _download_file(inc["url"], tmp_dir / rel_path)

        scene = trimesh.load(str(gltf_path), force="scene")
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        out_glb.write_bytes(scene.export(file_type="glb"))


def _download_polyhaven_hdri(asset_id: str, resolution: str, out_hdr: Path) -> None:
    files_meta = _fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    hdri_section = files_meta.get("hdri", {})
    if resolution not in hdri_section:
        resolution = next(iter(hdri_section.keys()))
    fmt = "hdr" if "hdr" in hdri_section[resolution] else next(iter(hdri_section[resolution].keys()))
    _download_file(hdri_section[resolution][fmt]["url"], out_hdr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download open-licensed 3D models & HDRIs from config.")
    parser.add_argument("--config", default="configs/assets_sources.yaml")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    repo_root = cfg_path.parent.parent if cfg_path.parent.name == "configs" else cfg_path.parent
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    models_dir = (repo_root / cfg["output_models_dir"]).resolve()
    hdris_dir = (repo_root / cfg["output_hdris_dir"]).resolve()

    for item in cfg.get("direct_glb", []):
        dest = models_dir / item["filename"]
        if dest.exists() and not args.force:
            print(f"[skip] {dest.name} already exists")
            continue
        print(f"[download] {item['name']} -> {dest.name}")
        _download_file(item["url"], dest)

    for item in cfg.get("polyhaven_models", []):
        dest = models_dir / item["filename"]
        if dest.exists() and not args.force:
            print(f"[skip] {dest.name} already exists")
            continue
        try:
            print(f"[polyhaven model] {item['asset_id']} ({item['resolution']}) -> {dest.name}")
            _download_polyhaven_model(item["asset_id"], item.get("resolution", "1k"), dest)
        except Exception as exc:
            print(f"[warn] Failed {item['asset_id']}: {exc}")

    for item in cfg.get("polyhaven_hdris", []):
        dest = hdris_dir / item["filename"]
        if dest.exists() and not args.force:
            print(f"[skip] {dest.name} already exists")
            continue
        try:
            print(f"[polyhaven hdri] {item['asset_id']} ({item['resolution']}) -> {dest.name}")
            _download_polyhaven_hdri(item["asset_id"], item.get("resolution", "1k"), dest)
        except Exception as exc:
            print(f"[warn] Failed {item['asset_id']}: {exc}")

    print("All configured internet assets are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
