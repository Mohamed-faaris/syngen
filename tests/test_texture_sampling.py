from pathlib import Path

import numpy as np

from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.backends.software.rasterizer import _sample_texture_bilinear


ROOT = Path(__file__).resolve().parents[1]


def test_bilinear_sampler_returns_texel_centres_and_blends_midpoint():
    texture = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 255]],
        ],
        dtype=np.uint8,
    )

    samples = _sample_texture_bilinear(
        texture,
        np.array([0.25, 0.75, 0.25, 0.75, 0.5], dtype=np.float32),
        np.array([0.25, 0.25, 0.75, 0.75, 0.5], dtype=np.float32),
    )

    np.testing.assert_allclose(
        samples,
        np.array(
            [
                [255, 0, 0],
                [0, 255, 0],
                [0, 0, 255],
                [255, 255, 255],
                [127.5, 127.5, 127.5],
            ],
            dtype=np.float32,
        ),
        atol=0.01,
    )


def test_bilinear_sampler_obeys_repeat_clamp_and_mirrored_repeat():
    texture = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 255]],
        ],
        dtype=np.uint8,
    )
    u = np.array([1.25], dtype=np.float32)
    v = np.array([0.25], dtype=np.float32)

    repeat = _sample_texture_bilinear(texture, u, v, 10497, 10497)
    clamp = _sample_texture_bilinear(texture, u, v, 33071, 33071)
    mirrored = _sample_texture_bilinear(texture, u, v, 33648, 33648)

    np.testing.assert_allclose(repeat[0], [255, 0, 0], atol=0.01)
    np.testing.assert_allclose(clamp[0], [0, 255, 0], atol=0.01)
    np.testing.assert_allclose(mirrored[0], [0, 255, 0], atol=0.01)


def test_gltf_loader_preserves_explicit_texture_sampler():
    asset = ROOT / "assets/models/distractors/cheese_chips.glb"
    mesh = load_gltf_mesh(asset, "cheese_chips", up_axis="Y", scale=1.0)

    textured = [primitive for primitive in mesh.primitives if primitive.texture_rgb is not None]
    assert textured
    for primitive in textured:
        assert primitive.uvs is not None
        assert primitive.texture_min_filter == 9987  # LINEAR_MIPMAP_LINEAR
        assert primitive.texture_mag_filter == 9729  # LINEAR
        assert primitive.texture_wrap_s == 10497  # REPEAT
        assert primitive.texture_wrap_t == 10497  # REPEAT
        assert primitive.double_sided is True


def test_untextured_chips_asset_is_not_mistaken_for_missing_renderer_texture():
    asset = ROOT / "assets/models/distractors/chips.glb"
    mesh = load_gltf_mesh(asset, "chips_pack", up_axis="Y", scale=1.0)

    assert mesh.primitives
    assert all(primitive.texture_rgb is None for primitive in mesh.primitives)
    assert any(primitive.base_color_rgb != (0.95, 0.95, 0.95) for primitive in mesh.primitives)
