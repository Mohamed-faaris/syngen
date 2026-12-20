"""Per-generation asset catalog with duplicate and identity checks."""
from __future__ import annotations

from .metadata import AssetMetadata, asset_metadata_dict


class AssetCatalog:
    def __init__(self) -> None:
        self._items: dict[str, AssetMetadata] = {}

    def register(self, item: AssetMetadata) -> None:
        previous = self._items.get(item.asset_id)
        if previous is not None and previous != item:
            raise ValueError("Asset ID registered with conflicting metadata: {}".format(item.asset_id))
        self._items[item.asset_id] = item

    def to_list(self) -> list[dict]:
        return [asset_metadata_dict(self._items[key]) for key in sorted(self._items)]
