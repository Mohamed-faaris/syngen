"""Tests for immutable USD snapshot manifests and dependency verification."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from syngen.scene_snapshot import (
    AssetDependency,
    SceneSnapshot,
    SnapshotError,
    SnapshotManager,
    USDUnavailableError,
    _snapshot_identity,
)


class TestSceneSnapshot(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.usd = self.root / "scene.usda"
        self.asset = self.root / "mesh.glb"
        self.usd.write_text("#usda 1.0\n", encoding="utf-8")
        self.asset.write_bytes(b"mesh-data-v1")
        self.manager = SnapshotManager(self.root / "snapshots")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _snapshot(self) -> SceneSnapshot:
        from syngen.scene_snapshot import sha256_file

        snapshot = SceneSnapshot(
            snapshot_id="",
            usd_path=str(self.usd),
            content_hash=sha256_file(self.usd),
            profile_version="1.0",
            dependencies=(
                AssetDependency(
                    uri=str(self.asset),
                    sha256=sha256_file(self.asset),
                    size_bytes=self.asset.stat().st_size,
                ),
            ),
            default_prim="/World",
            up_axis="Z",
            meters_per_unit=1.0,
            created_at="2026-12-20T00:00:00+00:00",
            random_seed=42,
            metadata_json=json.dumps({"test": True}, sort_keys=True, separators=(",", ":")),
        )
        return SceneSnapshot(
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

    def test_snapshot_manifest_round_trip(self) -> None:
        snapshot = self._snapshot()
        self.manager._write_manifest(snapshot)
        loaded = self.manager.load(snapshot.snapshot_id)
        self.assertEqual(loaded, snapshot)

    def test_snapshot_metadata_is_returned_as_a_copy(self) -> None:
        snapshot = self._snapshot()
        metadata = snapshot.metadata
        metadata["test"] = False
        self.assertEqual(snapshot.metadata, {"test": True})

    def test_verify_accepts_unchanged_scene_and_dependencies(self) -> None:
        self.manager.verify(self._snapshot())

    def test_verify_many_hashes_shared_dependencies_once(self) -> None:
        from unittest.mock import patch
        from syngen.scene_snapshot import sha256_file as original_sha256
        snapshot = self._snapshot()
        with patch("syngen.scene_snapshot.sha256_file", wraps=original_sha256) as hashed:
            self.manager.verify_many((snapshot, snapshot))
        # Root layer and shared mesh dependency are each read only once.
        self.assertEqual(hashed.call_count, 2)

    def test_verify_rejects_modified_snapshot_metadata(self) -> None:
        from dataclasses import replace

        snapshot = self._snapshot()
        tampered = replace(snapshot, metadata_json='{"test":false}')
        with self.assertRaisesRegex(SnapshotError, "identity check failed"):
            self.manager.verify(tampered)

    def test_verify_rejects_changed_usd_root(self) -> None:
        snapshot = self._snapshot()
        self.usd.write_text("#usda 1.0\ndef Xform \"Changed\" {}\n", encoding="utf-8")
        with self.assertRaisesRegex(SnapshotError, "root layer changed"):
            self.manager.verify(snapshot)

    def test_verify_rejects_changed_asset(self) -> None:
        snapshot = self._snapshot()
        self.asset.write_bytes(b"mesh-data-v2")
        with self.assertRaisesRegex(SnapshotError, "dependency size changed|dependency changed"):
            self.manager.verify(snapshot)

    @unittest.skipIf(importlib.util.find_spec("pxr") is not None, "OpenUSD is installed")
    def test_create_reports_missing_openusd_dependency(self) -> None:
        with self.assertRaises(USDUnavailableError):
            self.manager.create(self.usd)

    @unittest.skipUnless(importlib.util.find_spec("pxr") is not None, "OpenUSD is not installed")
    def test_create_and_verify_real_usd_stage(self) -> None:
        from pxr import Usd, UsdGeom

        stage_path = self.root / "valid_scene.usda"
        stage = Usd.Stage.CreateNew(str(stage_path))
        world = stage.DefinePrim("/World", "Xform")
        stage.SetDefaultPrim(world)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.GetRootLayer().Save()
        snapshot = self.manager.create(stage_path, random_seed=17)
        self.manager.verify(snapshot)
        self.assertEqual(snapshot.default_prim, "/World")
        self.assertEqual(snapshot.random_seed, 17)

    def test_invalid_snapshot_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(SnapshotError, "Invalid snapshot ID"):
            self.manager.load("../invalid")


if __name__ == "__main__":
    unittest.main()
