"""Compatibility conversion from the current ScenePlan into Scenario."""
from __future__ import annotations

from syngen.placement.layout import ScenePlan
from .contracts import Scenario, ScenarioObject


def scenario_from_plan(plan: ScenePlan) -> Scenario:
    camera = plan.camera
    objects = tuple(
        ScenarioObject(
            instance_id=int(obj.instance_id),
            class_id=int(obj.class_id) if obj.class_id is not None else None,
            asset_id=obj.model_path or obj.name,
            position_m=tuple(float(v) for v in obj.position),
            rotation_rpy_rad=(float(obj.roll_rad), float(obj.pitch_rad), float(obj.yaw_rad)),
            scale=float(obj.scale),
            is_annotated_target=bool(obj.is_target and obj.class_id is not None and obj.instance_id > 0),
        )
        for obj in plan.objects
    )
    return Scenario(
        scenario_id="scenario-{}-{:08x}".format(plan.frame_index, int(plan.seed) & 0xffffffff),
        seed=int(plan.seed),
        environment_id=str(plan.environment_name),
        split=str(plan.split),
        objects=objects,
        camera_position_m=tuple(camera.position) if camera is not None else None,
        camera_look_at_m=tuple(camera.look_at) if camera is not None else None,
        camera_fov_deg=float(camera.fov_deg) if camera is not None else None,
        metadata={"frame_index": int(plan.frame_index)},
    )
