"""Explicit registry shared by SDK-managed components and exporters."""
from __future__ import annotations
from typing import Any

class ComponentRegistry:
    def __init__(self) -> None:
        self._items: dict[str, Any] = {}

    def register(self, name: str, component: Any, *, replace: bool = False) -> Any:
        key = str(name).strip()
        if not key:
            raise ValueError("Registry names must not be empty")
        if key in self._items and not replace:
            raise ValueError("Component already registered: {}".format(key))
        self._items[key] = component
        return component

    def get(self, name: str) -> Any:
        try:
            return self._items[name]
        except KeyError as exc:
            raise KeyError("Unknown component {!r}; available: {}".format(
                name, ", ".join(self.names()))) from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))

    def items(self) -> tuple[tuple[str, Any], ...]:
        return tuple((key, self._items[key]) for key in self.names())

    def __getitem__(self, name: str) -> Any:
        return self.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __iter__(self):
        return iter(self.names())

    def __len__(self) -> int:
        return len(self._items)
