from pathlib import Path

from syngen.config.loader import load_pipeline_config
from syngen.environments.room_builder import build_environment_geometry


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_selected_environment_types_have_distinct_room_geometry():
    cfg = load_pipeline_config(REPO_ROOT / "configs" / "pipeline.yaml")
    entries = {item.environment_name: item for item in cfg.environments}

    expected = {
        "full_supermarket": "shelf",
        "ecommerce_fulfillment": "shelf",
        "road": "ground",
        "loading_dock": "ground",
        "home_dining_table": "table",
    }
    assert set(expected).issubset(entries)

    parts_by_environment = {}
    for name, surface_type in expected.items():
        room = entries[name].preset.room
        assert room.surface_type == surface_type
        room_data = room.model_dump() if hasattr(room, "model_dump") else room.dict()
        parts = build_environment_geometry(room_data)
        parts_by_environment[name] = {part["name"] for part in parts}

    assert any("supermarket_gondola_left_stock" in name for name in parts_by_environment["full_supermarket"])
    assert any("ecom_pick_rack_left_outer_stock" in name for name in parts_by_environment["ecommerce_fulfillment"])
    assert any("ecom_main_conveyor" in name for name in parts_by_environment["ecommerce_fulfillment"])

    assert "environment_wall_left" not in parts_by_environment["road"]
    assert any("road_center_dash" in name for name in parts_by_environment["road"])
    assert any("road_parked_car_right_wheel" in name for name in parts_by_environment["road"])

    assert any("dock_door_1" in name for name in parts_by_environment["loading_dock"])
    assert any("dock_staging_pallet_left_cargo" in name for name in parts_by_environment["loading_dock"])

    assert "home_dining_table_tabletop" in parts_by_environment["home_dining_table"]
    assert any("home_dining_chair_front_left_back" in name for name in parts_by_environment["home_dining_table"])


def test_clutter_only_environment_is_a_mixed_shape_pile_without_products_or_shelves():
    cfg = load_pipeline_config(REPO_ROOT / "configs" / "pipeline.yaml")
    entry = next(item for item in cfg.environments if item.environment_name == "clutter_only")
    room = entry.preset.room
    assert room.layout == "clutter_only"
    assert room.surface_type == "ground"
    assert not room.walls_enabled
    assert len(room.props) == 1
    parts = build_environment_geometry(room.model_dump() if hasattr(room, "model_dump") else room.dict())
    clutter = [part for part in parts if part["name"].startswith("mixed_clutter_mound_")]
    shapes = {part["shape"] for part in clutter}
    assert len(clutter) == 88
    assert shapes == {"box", "cylinder", "sphere"}
    assert sum(any(abs(v) > 0.1 for v in part["rotation_rad"]) for part in clutter) > 20


def test_custom_environment_layout_and_fixture_plugin_are_extensible():
    from syngen.config.schemas import EnvironmentPropConfig, EnvironmentRoomConfig
    from syngen.environments.room_builder import register_environment_fixture

    kind = "test_custom_fixture_for_general_domain"
    register_environment_fixture(kind, lambda fixture: [{
        "name": fixture["name"] + "_generated",
        "center": list(fixture["center"]),
        "size": list(fixture["size"]),
        "color_rgb": list(fixture["color_rgb"]),
        "roughness": 0.5,
        "metallic": 0.0,
        "shape": "box",
        "rotation_rad": [0.0, 0.0, 0.0],
    }])
    room = EnvironmentRoomConfig(
        layout="orbital_lab_custom",
        props=[EnvironmentPropConfig(
            name="custom_fixture", kind=kind,
            center=(0.0, 0.0, 0.5), size=(1.0, 1.0, 1.0),
            color_rgb=(0.2, 0.3, 0.4),
        )],
    )
    room_data = room.model_dump() if hasattr(room, "model_dump") else room.dict()
    parts = build_environment_geometry(room_data)
    assert any(part["name"] == "custom_fixture_generated" for part in parts)
