"""Versioned asset metadata used for dataset provenance."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass(frozen=True)
class AssetMetadata:
    asset_id: str
    source_path: str
    sha256: str
    dimensions_m: Tuple[float, float, float]
    class_id: Optional[int]
    role: str
    format: str


def build_asset_metadata(asset_id: str, source_path: str, dimensions_m,
                         class_id: Optional[int], role: str) -> AssetMetadata:
    path = Path(source_path).expanduser().resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return AssetMetadata(
        asset_id=asset_id,
        source_path=str(path),
        sha256=digest.hexdigest(),
        dimensions_m=tuple(float(v) for v in dimensions_m),
        class_id=int(class_id) if class_id is not None else None,
        role=role,
        format=path.suffix.lower().lstrip("."),
    )


def asset_metadata_dict(item: AssetMetadata) -> dict:
    return asdict(item)
