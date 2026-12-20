"""Strict assembly of multi-engine render passes."""
from __future__ import annotations

from typing import Dict, Iterable, Mapping

from .contracts import PassResult, RenderPass


class PassAssemblyError(ValueError):
    pass


def assemble_passes(results: Iterable[PassResult]) -> Mapping[RenderPass, PassResult]:
    """Reject mixed snapshots, cameras, scene revisions or image dimensions."""
    assembled: Dict[RenderPass, PassResult] = {}
    compatibility = None
    for result in results:
        if result.pass_type in assembled:
            raise PassAssemblyError("Duplicate pass: {}".format(result.pass_type.value))
        key = (result.snapshot_hash, result.scene_fingerprint,
               result.camera_fingerprint, result.width, result.height)
        if compatibility is None:
            compatibility = key
        elif key != compatibility:
            raise PassAssemblyError(
                "Pass outputs are incompatible: snapshot, scene, camera or dimensions differ"
            )
        assembled[result.pass_type] = result
    if not assembled:
        raise PassAssemblyError("No pass outputs were supplied")
    return assembled
