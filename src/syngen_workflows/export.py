"""Reusable workflows for exporting in-memory renderer-neutral datasets."""
from __future__ import annotations

from typing import Optional, Sequence

from syngen import DatasetBundle, SynGen


def export_dataset(
    dataset: DatasetBundle,
    formats: Sequence[str],
    output_dir: str,
    *,
    sdk: Optional[SynGen] = None,
):
    """Export a DatasetBundle with one or more registered SDK exporters."""
    if sdk is not None:
        return sdk.export(dataset, formats=formats, output=output_dir)
    with SynGen(discover_plugins=False) as manager:
        return manager.export(dataset, formats=formats, output=output_dir)


def list_export_formats():
    """Return the exporter names available in the built-in SDK registry."""
    with SynGen(discover_plugins=False) as manager:
        return manager.exporters.names()
