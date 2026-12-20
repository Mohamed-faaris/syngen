import unittest
from unittest.mock import patch

from syngen.render_engine.assembly import PassAssemblyError, assemble_passes
from syngen.render_engine.contracts import EngineCapabilities, EngineDescriptor, PassResult, RenderJob, RenderPass
from syngen.render_engine.registry import EngineRegistry, RenderPluginRegistry


class TestRenderEngineContracts(unittest.TestCase):
    def result(self, pass_type, snapshot='snap-a', camera='cam-a', width=640):
        return PassResult(pass_type, object(), snapshot, 'scene-a', camera,
                          width, 480, 'test-engine')

    def test_assemble_compatible_passes(self):
        outputs = assemble_passes([self.result(RenderPass.RGB), self.result(RenderPass.INSTANCE_ID)])
        self.assertEqual(set(outputs), {RenderPass.RGB, RenderPass.INSTANCE_ID})

    def test_reject_mixed_snapshot(self):
        with self.assertRaises(PassAssemblyError):
            assemble_passes([self.result(RenderPass.RGB), self.result(RenderPass.DEPTH, snapshot='snap-b')])

    def test_reject_mixed_camera(self):
        with self.assertRaises(PassAssemblyError):
            assemble_passes([self.result(RenderPass.RGB), self.result(RenderPass.DEPTH, camera='cam-b')])

    def test_reject_mixed_dimensions(self):
        with self.assertRaises(PassAssemblyError):
            assemble_passes([self.result(RenderPass.RGB), self.result(RenderPass.DEPTH, width=320)])

    def test_reject_duplicate_pass(self):
        with self.assertRaises(PassAssemblyError):
            assemble_passes([self.result(RenderPass.RGB), self.result(RenderPass.RGB)])

    def test_registry_capability_filter(self):
        registry = EngineRegistry()
        registry.register(EngineDescriptor('cpu-rgb', '1', EngineCapabilities(
            frozenset({RenderPass.RGB}), architectures=('aarch64',), devices=('cpu',)), 'adapter'))
        self.assertEqual([x.name for x in registry.compatible([RenderPass.RGB], 'aarch64', 'cpu')], ['cpu-rgb'])
        self.assertEqual(list(registry.compatible([RenderPass.DEPTH], 'aarch64')), [])

    def test_duplicate_engine_rejected(self):
        registry = EngineRegistry()
        descriptor = EngineDescriptor('x', '1', EngineCapabilities(frozenset({RenderPass.RGB})), 'x')
        registry.register(descriptor)
        with self.assertRaises(ValueError):
            registry.register(descriptor)

    def test_plugin_registry_discovers_installed_entry_points(self):
        descriptor = EngineDescriptor('native-usd-test', '1.0', EngineCapabilities(
            frozenset({RenderPass.RGB, RenderPass.INSTANCE_ID}), architectures=('aarch64',),
            devices=('gpu',)), 'native.adapter')
        class Plugin:
            def __init__(self): self.descriptor = descriptor
            def create_adapter(self, config): return {'config': config, 'native': True}
        class Entry:
            name = 'native-usd-test'
            def load(self): return Plugin
        registry = RenderPluginRegistry()
        with patch('syngen.render_engine.registry.metadata.entry_points', return_value=[Entry()]):
            self.assertEqual(registry.discover(), ('native-usd-test',))
        self.assertEqual(registry.descriptors(), (descriptor,))
        self.assertEqual(registry.create_adapter('native-usd-test', {'snapshot': 'scene.usda'}),
                         {'config': {'snapshot': 'scene.usda'}, 'native': True})

    def test_plugin_registry_creates_adapter(self):
        descriptor = EngineDescriptor('plugin-x', '1', EngineCapabilities(
            frozenset({RenderPass.RGB})), 'adapter')
        class Plugin:
            def __init__(self):
                self.descriptor = descriptor
            def create_adapter(self, config):
                return ('adapter', config)
        registry = RenderPluginRegistry()
        registry.register(Plugin())
        self.assertEqual(registry.create_adapter('plugin-x', {'quality': 2}),
                         ('adapter', {'quality': 2}))


if __name__ == '__main__':
    unittest.main()
