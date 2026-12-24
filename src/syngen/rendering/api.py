"""Standalone public rendering API over SynGen renderer contracts."""
from __future__ import annotations
from typing import Any, Mapping, Optional
from syngen.render_engine.registry import RenderPluginRegistry

class RenderingAPI:
    """Renderer facade usable directly or managed by SynGen."""
    def __init__(self, renderer: Optional[Any] = None,
                 plugins: Optional[RenderPluginRegistry] = None) -> None:
        self.renderer = renderer
        self.plugins = plugins if plugins is not None else RenderPluginRegistry()
        self._owned_renderers = []

    def create_backend(self, config, loaded_targets: Mapping[str, Any],
                       loaded_distractors: Mapping[str, Any]):
        from syngen.backends.registry import build_backend
        backend = build_backend(config, dict(loaded_targets), dict(loaded_distractors))
        self._owned_renderers.append(backend)
        return backend

    def available_backends(self):
        from syngen.backends.registry import BACKENDS
        return tuple(sorted(BACKENDS))

    def register_plugin(self, plugin: Any) -> None:
        self.plugins.register(plugin)

    def discover_plugins(self):
        return self.plugins.discover()

    def create_adapter(self, name: str, config: Optional[Mapping[str, Any]] = None):
        adapter = self.plugins.create_adapter(name, config or {})
        self._owned_renderers.append(adapter)
        return adapter

    def render(self, job: Any, renderer: Optional[Any] = None):
        target = renderer if renderer is not None else self.renderer
        if target is None:
            raise RuntimeError("No renderer supplied. Inject one or create a backend/adapter.")
        render_one = getattr(target, "render", None)
        if callable(render_one):
            return render_one(job)
        render_batch = getattr(target, "render_batch", None)
        if callable(render_batch):
            return next(iter(render_batch([job.scene.plan])))
        raise TypeError("Renderer must implement render(job) or render_batch(plans)")

    def close(self) -> None:
        for renderer in reversed(self._owned_renderers):
            close = getattr(renderer, "close", None)
            if callable(close):
                close()
        self._owned_renderers.clear()
