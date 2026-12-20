"""Immutable USD scene snapshot contracts and validation.

OpenUSD is imported lazily so non-USD parts of SynGen remain importable on
platforms where the OpenUSD runtime has not yet been installed.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple


SNAPSHOT_FORMAT_VERSION = 1
SYNGEN_USD_PROFILE_VERSION = "1.0"
DEFAULT_METERS_PER_UNIT = 1.0
DEFAULT_UP_AXIS = "Z"


class SnapshotError(RuntimeError):
    """Raised when a USD scene cannot be snapshotted or verified."""


class USDUnavailableError(SnapshotError):
    """Raised when the optional OpenUSD Python bindings are unavailable."""


@dataclass(frozen=True)
class AssetDependency:
    """A file dependency pinned by its content hash."""

    uri: str
    sha256: str
    size_bytes: int
    kind: str = "asset"


@dataclass(frozen=True)
class SceneSnapshot:
    """Immutable reference to a validated USD scene revision."""

    snapshot_id: str
    usd_path: str
    content_hash: str
    profile_version: str
    dependencies: Tuple[AssetDependency, ...]
    default_prim: str
    up_axis: str
    meters_per_unit: float
    created_at: str
    random_seed: Optional[int] = None
    metadata_json: str = "{}"

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return a fresh metadata object so callers cannot mutate the snapshot."""
        return json.loads(self.metadata_json)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["dependencies"] = [asdict(item) for item in self.dependencies]
        data["metadata"] = self.metadata
        data.pop("metadata_json", None)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneSnapshot":
        values = dict(data)
        values["dependencies"] = tuple(
            AssetDependency(**item) for item in values.get("dependencies", [])
        )
        values["metadata_json"] = json.dumps(
            values.pop("metadata", {}), sort_keys=True, separators=(",", ":")
        )
        return cls(**values)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file without loading it fully into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Dict[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _snapshot_identity(snapshot: SceneSnapshot) -> str:
    payload = {
        "profile_version": snapshot.profile_version,
        "root_uri": snapshot.usd_path,
        "root_sha256": snapshot.content_hash,
        "dependencies": [asdict(item) for item in snapshot.dependencies],
        "default_prim": snapshot.default_prim,
        "up_axis": snapshot.up_axis,
        "meters_per_unit": snapshot.meters_per_unit,
        "random_seed": snapshot.random_seed,
        "metadata": snapshot.metadata,
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _usd_modules() -> Tuple[Any, Any, Any]:
    try:
        from pxr import Ar, Usd, UsdGeom, UsdUtils  # type: ignore
    except ImportError as exc:
        raise USDUnavailableError(
            "OpenUSD Python bindings are required for USD snapshot operations. "
            "Install a platform-compatible 'usd-core' build or OpenUSD runtime."
        ) from exc
    return (Ar, (Usd, UsdGeom), UsdUtils)


class SnapshotManager:
    """Create, persist, load, and verify immutable USD scene snapshots.

    The USD stage and referenced assets are not copied for every snapshot.
    Instead, their resolved paths and content hashes are pinned in a manifest.
    Verification detects any subsequent mutation before a render job consumes
    the snapshot. This is a logical immutable snapshot, not a filesystem
    sandbox against a malicious writer.
    """

    def __init__(
        self,
        store_dir: Path,
        profile_version: str = SYNGEN_USD_PROFILE_VERSION,
        meters_per_unit: float = DEFAULT_METERS_PER_UNIT,
        up_axis: str = DEFAULT_UP_AXIS,
    ) -> None:
        self.store_dir = Path(store_dir).expanduser().resolve()
        self.profile_version = profile_version
        self.meters_per_unit = float(meters_per_unit)
        self.up_axis = up_axis.upper()
        self._creation_hash_cache: Dict[str, Tuple[int, int, str]] = {}
        if self.meters_per_unit <= 0:
            raise ValueError("meters_per_unit must be greater than zero")
        if self.up_axis not in {"Y", "Z"}:
            raise ValueError("up_axis must be 'Y' or 'Z'")

    def create(
        self,
        usd_path: Path,
        *,
        random_seed: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SceneSnapshot:
        """Validate a USD stage and write a manifest pinning all dependencies."""
        source = Path(usd_path).expanduser().resolve()
        if not source.is_file():
            raise SnapshotError("USD root layer does not exist: {}".format(source))

        Ar, usd_types, UsdUtils = _usd_modules()
        Usd, UsdGeom = usd_types
        stage = Usd.Stage.Open(str(source))
        if stage is None:
            raise SnapshotError("OpenUSD could not open stage: {}".format(source))

        default_prim = stage.GetDefaultPrim()
        if not default_prim or not default_prim.IsValid():
            raise SnapshotError("USD stage must define a valid defaultPrim")

        stage_up_axis = str(UsdGeom.GetStageUpAxis(stage)).upper()
        stage_mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
        if stage_up_axis != self.up_axis:
            raise SnapshotError(
                "USD up axis is {}, expected {}".format(stage_up_axis, self.up_axis)
            )
        if abs(stage_mpu - self.meters_per_unit) > 1e-9:
            raise SnapshotError(
                "USD metersPerUnit is {}, expected {}".format(
                    stage_mpu, self.meters_per_unit
                )
            )

        root_layer = stage.GetRootLayer()
        try:
            with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
                layers, assets, unresolved = UsdUtils.ComputeAllDependencies(
                    root_layer.identifier
                )
        except Exception as exc:
            raise SnapshotError("Could not enumerate USD dependencies: {}".format(exc)) from exc
        if unresolved:
            raise SnapshotError(
                "USD stage contains unresolved dependencies: {}".format(
                    ", ".join(str(item) for item in unresolved)
                )
            )

        dependencies: Dict[str, AssetDependency] = {}
        for layer in layers:
            layer_path = getattr(layer, "realPath", "") or getattr(
                layer, "identifier", ""
            )
            if not layer_path or layer_path.startswith("anon:"):
                raise SnapshotError(
                    "Snapshot requires file-backed USD layers; found {}".format(
                        layer_path or "an anonymous layer"
                    )
                )
            path = Path(layer_path).expanduser().resolve()
            self._add_dependency(dependencies, path, "usd_layer")

        resolver = Ar.GetResolver()
        with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
            resolved_assets = [str(resolver.Resolve(str(uri))) for uri in assets]
        for asset_uri, resolved in zip(assets, resolved_assets):
            if not resolved:
                raise SnapshotError(
                    "Could not resolve USD asset dependency: {}".format(asset_uri)
                )
            path = Path(resolved).expanduser().resolve()
            self._add_dependency(dependencies, path, "asset")

        root_path = source
        root_hash = self._hash_for_creation(root_path)
        dependency_list = tuple(
            sorted(dependencies.values(), key=lambda item: item.uri)
        )
        snapshot = SceneSnapshot(
            snapshot_id="",
            usd_path=str(root_path),
            content_hash=root_hash,
            profile_version=self.profile_version,
            dependencies=dependency_list,
            default_prim=str(default_prim.GetPath()),
            up_axis=stage_up_axis,
            meters_per_unit=stage_mpu,
            created_at=datetime.now(timezone.utc).isoformat(),
            random_seed=random_seed,
            metadata_json=json.dumps(metadata or {}, sort_keys=True, separators=(",", ":")),
        )
        snapshot = SceneSnapshot(
            snapshot_id=_snapshot_identity(snapshot),
            usd_path=snapshot.usd_path,
            content_hash=snapshot.content_hash,
            profile_version=snapshot.profile_version,
            dependencies=snapshot.dependencies,
            default_prim=snapshot.default_prim,
            up_axis=snapshot.up_axis,
            meters_per_unit=snapshot.meters_per_unit,
            created_at=snapshot.created_at,
            random_seed=snapshot.random_seed,
            metadata_json=snapshot.metadata_json,
        )
        self._write_manifest(snapshot)
        return snapshot

    def load(self, snapshot_id: str) -> SceneSnapshot:
        """Load a previously written snapshot manifest."""
        if len(snapshot_id) != 64 or any(ch not in "0123456789abcdef" for ch in snapshot_id):
            raise SnapshotError("Invalid snapshot ID")
        manifest_path = self.store_dir / snapshot_id / "manifest.json"
        if not manifest_path.is_file():
            raise SnapshotError("Snapshot manifest not found: {}".format(snapshot_id))
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if data.get("snapshot_format_version") != SNAPSHOT_FORMAT_VERSION:
                raise SnapshotError("Unsupported snapshot manifest version")
            snapshot = SceneSnapshot.from_dict(data["snapshot"])
        except SnapshotError:
            raise
        except Exception as exc:
            raise SnapshotError("Invalid snapshot manifest: {}".format(exc)) from exc
        if snapshot.snapshot_id != snapshot_id or _snapshot_identity(snapshot) != snapshot_id:
            raise SnapshotError("Snapshot manifest identity check failed")
        return snapshot

    def verify(self, snapshot: SceneSnapshot) -> None:
        """Verify one snapshot and all of its pinned scene dependencies."""
        self.verify_many((snapshot,))

    def verify_many(self, snapshots: Iterable[SceneSnapshot]) -> None:
        """Verify a batch while hashing shared dependencies only once.

        Dataset snapshots commonly reference the same content-addressed PBR
        textures. A batch verification preserves the pre-render integrity
        check without re-reading those shared files for every frame.
        """
        expected_by_path: Dict[str, set] = {}
        sizes_by_path: Dict[str, int] = {}
        root_paths = set()
        for snapshot in snapshots:
            if _snapshot_identity(snapshot) != snapshot.snapshot_id:
                raise SnapshotError("Snapshot identity check failed")
            root = Path(snapshot.usd_path).expanduser().resolve()
            if not root.is_file():
                raise SnapshotError("Snapshot USD root layer is missing: {}".format(root))
            expected_by_path.setdefault(str(root), set()).add(snapshot.content_hash)
            root_paths.add(str(root))
            for dependency in snapshot.dependencies:
                path = Path(dependency.uri).expanduser().resolve()
                if not path.is_file():
                    raise SnapshotError(
                        "Snapshot dependency is missing: {}".format(dependency.uri)
                    )
                stat = path.stat()
                if stat.st_size != dependency.size_bytes:
                    raise SnapshotError(
                        "Snapshot dependency size changed: {}".format(dependency.uri)
                    )
                expected_by_path.setdefault(str(path), set()).add(dependency.sha256)
                sizes_by_path[str(path)] = dependency.size_bytes
        for path_text, expected_hashes in expected_by_path.items():
            if len(expected_hashes) != 1:
                raise SnapshotError("Conflicting pinned hashes for dependency: {}".format(path_text))
            path = Path(path_text)
            if path_text in sizes_by_path and path.stat().st_size != sizes_by_path[path_text]:
                raise SnapshotError("Snapshot dependency size changed: {}".format(path_text))
            if sha256_file(path) not in expected_hashes:
                if path_text in root_paths:
                    raise SnapshotError("USD root layer changed after snapshot creation")
                raise SnapshotError("Snapshot dependency changed: {}".format(path_text))

    def _hash_for_creation(self, path: Path) -> str:
        """Cache content-addressed files while compiling a multi-scene dataset."""
        resolved = Path(path).expanduser().resolve()
        stat = resolved.stat()
        key = str(resolved)
        cached = self._creation_hash_cache.get(key)
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]
        digest = sha256_file(resolved)
        self._creation_hash_cache[key] = (stat.st_mtime_ns, stat.st_size, digest)
        return digest

    def _write_manifest(self, snapshot: SceneSnapshot) -> None:
        destination = self.store_dir / snapshot.snapshot_id
        destination.mkdir(parents=True, exist_ok=True)
        manifest = {
            "snapshot_format_version": SNAPSHOT_FORMAT_VERSION,
            "snapshot": snapshot.to_dict(),
        }
        target = destination / "manifest.json"
        payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        if target.exists():
            existing = json.loads(target.read_text(encoding="utf-8"))
            try:
                existing_snapshot = SceneSnapshot.from_dict(existing["snapshot"])
                same_identity = (
                    existing.get("snapshot_format_version") == SNAPSHOT_FORMAT_VERSION
                    and existing_snapshot.snapshot_id == snapshot.snapshot_id
                    and _snapshot_identity(existing_snapshot) == snapshot.snapshot_id
                )
            except Exception:
                same_identity = False
            if not same_identity:
                raise SnapshotError(
                    "Refusing to overwrite a conflicting snapshot manifest"
                )
            return
        temporary = destination / "manifest.json.tmp"
        temporary.write_text(payload, encoding="utf-8")
        os.replace(str(temporary), str(target))
        try:
            target.chmod(0o444)
        except OSError:
            pass

    def _add_dependency(
        self, dependencies: Dict[str, AssetDependency], path: Path, kind: str
    ) -> None:
        if not path.is_file():
            raise SnapshotError("USD dependency does not exist: {}".format(path))
        uri = str(path)
        if uri not in dependencies:
            dependencies[uri] = AssetDependency(
                uri=uri,
                sha256=self._hash_for_creation(path),
                size_bytes=path.stat().st_size,
                kind=kind,
            )
