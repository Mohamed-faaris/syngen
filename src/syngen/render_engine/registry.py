"""Small explicit plugin registry; entry-point discovery can be added later."""
from __future__ import annotations

from typing import Dict, Iterable, Optional

from .contracts import EngineDescriptor, RenderPass


class EngineRegistry:
    def __init__(self) -> None:
        self._descriptors: Dict[str, EngineDescriptor] = {}

    def register(self, descriptor: EngineDescriptor) -> None:
        if descriptor.name in self._descriptors:
            raise ValueError("Render engine already registered: {}".format(descriptor.name))
        self._descriptors[descriptor.name] = descriptor

    def get(self, name: str) -> EngineDescriptor:
        try:
            return self._descriptors[name]
        except KeyError as exc:
            raise KeyError("Unknown render engine {!r}; available: {}".format(
                name, ", ".join(sorted(self._descriptors)))) from exc

    def list(self) -> Iterable[EngineDescriptor]:
        return tuple(self._descriptors[name] for name in sorted(self._descriptors))

    def compatible(self, passes: Iterable[RenderPass], architecture: str = "x86_64",
                   device: Optional[str] = None) -> Iterable[EngineDescriptor]:
        requested = frozenset(passes)
        for descriptor in self.list():
            caps = descriptor.capabilities
            if requested.issubset(caps.passes) and architecture in caps.architectures:
                if device is None or device in caps.devices or "auto" in caps.devices:
                    yield descriptor


class RenderPluginRegistry:
    """Registry of plugin factories, separate from the legacy backend registry."""

    def __init__(self):
        self._plugins = {}

    def register(self, plugin):
        descriptor = plugin.descriptor
        if descriptor.name in self._plugins:
            raise ValueError("Render plugin already registered: {}".format(descriptor.name))
        self._plugins[descriptor.name] = plugin

    def create_adapter(self, name, config=None):
        try:
            plugin = self._plugins[name]
        except KeyError as exc:
            raise KeyError("Unknown render plugin: {}".format(name)) from exc
        return plugin.create_adapter(config or {})

    def descriptors(self):
        return tuple(self._plugins[name].descriptor for name in sorted(self._plugins))
