import math

import numpy as np

from syngen.backends.software.rasterizer import (
    _box_mesh,
    _transform_primitive_group,
)


def test_group_rotation_keeps_shared_pivot_and_preserves_relative_primitive_offsets():
    first = _box_mesh(
        center=(-0.10, 0.0, 0.025),
        size=(0.05, 0.04, 0.05),
        color_rgb=(1.0, 0.0, 0.0),
    )
    second = _box_mesh(
        center=(0.10, 0.0, 0.025),
        size=(0.05, 0.04, 0.05),
        color_rgb=(0.0, 1.0, 0.0),
    )

    transformed = _transform_primitive_group(
        [first, second],
        position=(0.2, -0.1, 0.3),
        yaw_rad=0.0,
        roll_rad=0.0,
        pitch_rad=0.0,
    )

    c0 = transformed[0].vertices.mean(axis=0)
    c1 = transformed[1].vertices.mean(axis=0)
    assert np.allclose(c0[1:], c1[1:], atol=1e-6)
    assert np.isclose(c1[0] - c0[0], 0.20, atol=1e-6)

    all_vertices = np.concatenate([item.vertices for item in transformed])
    bounds_min = all_vertices.min(axis=0)
    bounds_max = all_vertices.max(axis=0)
    assert np.isclose(bounds_min[2], 0.3, atol=1e-6)
    assert np.isclose((bounds_min[0] + bounds_max[0]) * 0.5, 0.2, atol=1e-6)
    assert np.isclose((bounds_min[1] + bounds_max[1]) * 0.5, -0.1, atol=1e-6)


def test_roll_and_pitch_rotate_the_whole_mesh_group_not_each_primitive_independently():
    first = _box_mesh(
        center=(-0.10, 0.0, 0.025),
        size=(0.05, 0.04, 0.05),
        color_rgb=(1.0, 0.0, 0.0),
    )
    second = _box_mesh(
        center=(0.10, 0.0, 0.025),
        size=(0.05, 0.04, 0.05),
        color_rgb=(0.0, 1.0, 0.0),
    )

    transformed = _transform_primitive_group(
        [first, second],
        position=(0.0, 0.0, 0.2),
        yaw_rad=math.pi / 4,
        roll_rad=math.pi / 2,
        pitch_rad=math.pi / 2,
    )
    c0 = transformed[0].vertices.mean(axis=0)
    c1 = transformed[1].vertices.mean(axis=0)
    separation = np.linalg.norm(c1 - c0)
    assert np.isclose(separation, 0.20, atol=1e-5)

    all_vertices = np.concatenate([item.vertices for item in transformed])
    assert np.isclose(all_vertices[:, 2].min(), 0.2, atol=1e-6)
    assert np.ptp(all_vertices[:, 2]) > 0.08
