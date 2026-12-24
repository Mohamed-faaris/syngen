"""SynGen SDK manager: component construction, injection, registry and lifecycle."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .config import load_sdk_config
from .registry import ComponentRegistry
from syngen.scene.api import SceneAPI
from syngen.rendering.api import RenderingAPI
from syngen.ground_truth.api import GroundTruthAPI
from syngen.exporters import (Benchmark6DExporter, BOPExporter, COCOExporter,
                              ExportAPI, ExporterRegistry, YOLOExporter)

class SynGen:
    """Composable SDK manager.

    Components are independently usable. SynGen provides optional orchestration,
    default configuration, injection, plugin discovery and ownership-aware cleanup.
    """
    def __init__(self, config=None, *, overrides: Optional[Mapping[str, Any]] = None,
                 scene=None, renderer=None, ground_truth=None, exporters=None,
                 discover_plugins: Optional[bool] = None,
                 rendering_backend: Optional[str] = None,
                 device: Optional[str] = None,
                 include_builtin_exporters: bool = True) -> None:
        runtime = dict(overrides or {})
        if rendering_backend is not None:
            runtime = {**runtime, "rendering": {**runtime.get("rendering", {}),
                                                "backend": rendering_backend}}
        if device is not None:
            runtime = {**runtime, "rendering": {**runtime.get("rendering", {}),
                                                "device": device}}
        self.config = load_sdk_config(config, runtime)
        coordinate = self.config.get("coordinate_system", {})
        required_conventions = {
            "reference_frame": "base_link",
            "handedness": "right",
            "position_unit": "meter",
            "rotation_format": "quaternion_xyzw",
        }
        for key, expected in required_conventions.items():
            if coordinate.get(key) != expected:
                raise ValueError("SynGen currently requires coordinate_system.{}={!r}".format(key, expected))
        self._owned_components = set()
        self.components = ComponentRegistry()

        self.scene = scene if scene is not None else SceneAPI()
        if scene is None:
            self._owned_components.add("scene")
        self.rendering = renderer if isinstance(renderer, RenderingAPI) else RenderingAPI(renderer=renderer)
        if renderer is None:
            self._owned_components.add("rendering")
        elif isinstance(renderer, RenderingAPI):
            # The injected facade remains caller-owned.
            pass
        self.ground_truth = ground_truth if ground_truth is not None else GroundTruthAPI()
        if ground_truth is None:
            self._owned_components.add("ground_truth")

        self.exporters = ExporterRegistry()
        if isinstance(exporters, ExporterRegistry):
            self.exporters = exporters
        elif isinstance(exporters, ExportAPI):
            self.exporters = exporters.registry
        else:
            if include_builtin_exporters:
                for exporter in (COCOExporter(), YOLOExporter(), Benchmark6DExporter(), BOPExporter()):
                    self.exporters.register(exporter)
            if exporters:
                if hasattr(exporters, "export") and hasattr(exporters, "name"):
                    values = [(None, exporters)]
                elif isinstance(exporters, Mapping):
                    values = list(exporters.items())
                else:
                    values = [(None, item) for item in exporters]
                for name, exporter in values:
                    self.exporters.register(exporter, name=name)
        self.export_api = ExportAPI(self.exporters)

        for name, component in (("scene", self.scene), ("rendering", self.rendering),
                                ("ground_truth", self.ground_truth), ("export", self.export_api)):
            self.components.register(name, component)

        should_discover = (self.config.get("plugins", {}).get("discover", True)
                           if discover_plugins is None else discover_plugins)
        if should_discover:
            self.discover_plugins()

    def discover_plugins(self) -> dict:
        """Discover installed scene, renderer and exporter entry-point plugins."""
        discovered = {"scene": (), "renderers": (), "exporters": ()}
        discover_scene = getattr(self.scene, "discover_plugins", None)
        if callable(discover_scene):
            discovered["scene"] = discover_scene()
        discover_renderers = getattr(self.rendering, "discover_plugins", None)
        if callable(discover_renderers):
            discovered["renderers"] = discover_renderers()
        discovered["exporters"] = self.exporters.discover()
        return discovered

    def register_component(self, name: str, component: Any, *, replace: bool = False):
        """Register an application-owned component with the manager."""
        return self.components.register(name, component, replace=replace)

    def get_component(self, name: str):
        return self.components.get(name)

    def export(self, data, formats: Optional[Sequence[str]] = None, output="outputs"):
        selected = self.config.get("export", {}).get("formats", ()) if formats is None else formats
        if not selected:
            raise ValueError("No export formats selected")
        return self.export_api.export(data, selected, output)

    def generate(self, config_path=None, overrides=()):
        """Run the existing full generation pipeline using a PipelineConfig YAML."""
        path = config_path or self.config.get("pipeline_config")
        if path is None:
            raise ValueError("generate() needs a pipeline config path; SDK defaults do not invent a scene-generation job")
        from syngen.api import SynGenClient
        return SynGenClient().generate(str(Path(path).expanduser()), overrides)

    def close(self) -> None:
        """Close only manager-created components; injected instances remain caller-owned."""
        for name in ("ground_truth", "rendering", "scene"):
            if name not in self._owned_components:
                continue
            component = getattr(self, name, None)
            close = getattr(component, "close", None)
            if callable(close):
                close()
        self._owned_components.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False
