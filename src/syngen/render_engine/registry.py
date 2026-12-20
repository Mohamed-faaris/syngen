"""Renderer capability and installed-plugin registries with entry-point discovery."""
from __future__ import annotations

from typing import Dict, Iterable, Optional
from importlib import metadata
import inspect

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
    """Registry of plugin factories, separate from the legacy backend registry.

    Third-party distributions may expose plugin instances (or zero-argument
    factories returning instances) through ``syngen.renderers`` entry points.
    """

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

    def discover(self, group: str = "syngen.renderers"):
        """Load installed renderer plugins from Python package entry points.

        Returns the names newly registered. Import and contract failures are
        surfaced instead of silently hiding a broken third-party plugin.
        """
        try:
            entries = metadata.entry_points(group=group)
        except TypeError:  # Python 3.9 compatibility
            entries = metadata.entry_points().get(group, ())
        loaded = []
        for entry in entries:
            candidate = entry.load()
            plugin = candidate() if inspect.isclass(candidate) or (callable(candidate) and not hasattr(candidate, "descriptor")) else candidate
            if not hasattr(plugin, "descriptor") or not callable(getattr(plugin, "create_adapter", None)):
                raise TypeError("Entry point {} must provide descriptor and create_adapter()".format(entry.name))
            if plugin.descriptor.name not in self._plugins:
                self.register(plugin)
                loaded.append(plugin.descriptor.name)
        return tuple(loaded)
