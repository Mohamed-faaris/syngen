"""Installed extension points are discovered through stable Python packaging APIs."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from syngen.render_engine.contracts import EngineCapabilities, EngineDescriptor, RenderPass
from syngen.render_engine.registry import RenderPluginRegistry
from syngen.environments.room_builder import discover_environment_fixtures
from syngen.scene_generator.service import SceneGeneratorRegistry


class TestPluginDiscovery(unittest.TestCase):
    def test_renderer_entry_point_registers_plugin_factory(self):
        descriptor = EngineDescriptor("external-test", "1.0",
            EngineCapabilities(frozenset({RenderPass.RGB})), "test")
        class Plugin:
            def __init__(self): self.descriptor = descriptor
            def create_adapter(self, config): return ("adapter", config)
        entry = SimpleNamespace(name="external-test", load=lambda: Plugin)
        registry = RenderPluginRegistry()
        with patch("syngen.render_engine.registry.metadata.entry_points", return_value=[entry]):
            self.assertEqual(registry.discover(), ("external-test",))
        self.assertEqual(registry.create_adapter("external-test", {"x": 1}),
                         ("adapter", {"x": 1}))


    def test_scene_generator_entry_point_registers_plugin(self):
        class Plugin:
            name = "external-scene-test"
            def generate(self, *args, **kwargs): return None
        entry = SimpleNamespace(name="external-scene-test", load=lambda: Plugin)
        registry = SceneGeneratorRegistry()
        with patch("syngen.scene_generator.service.metadata.entry_points", return_value=[entry]):
            self.assertEqual(registry.discover(), ("external-scene-test",))
        self.assertIsInstance(registry.get("external-scene-test"), Plugin)

    def test_environment_fixture_entry_point_registers_builder(self):
        entry = SimpleNamespace(name="test_external_fixture", load=lambda: (lambda fixture: []))
        with patch("syngen.environments.room_builder.metadata.entry_points", return_value=[entry]):
            self.assertEqual(discover_environment_fixtures(), ("test_external_fixture",))


if __name__ == "__main__":
    unittest.main()
