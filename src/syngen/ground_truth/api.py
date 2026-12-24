"""Standalone public ground-truth API and canonical pose conversion helpers."""
from __future__ import annotations
import math
from typing import Mapping
import numpy as np
from syngen.ground_truth.instances import derive_instances, validate_instance_pass
from syngen.backends.base import RenderFrame

def euler_xyz_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx

def matrix_to_quaternion_xyzw(matrix: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError("Rotation matrix must be 3x3")
    if not np.allclose(m.T @ m, np.eye(3), atol=1e-5) or np.linalg.det(m) < 0.999:
        raise ValueError("Rotation matrix must be orthonormal with determinant +1")
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
             (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q = (0.25*s, (m[0, 1]+m[1, 0])/s, (m[0, 2]+m[2, 0])/s, (m[2, 1]-m[1, 2])/s)
        elif i == 1:
            s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q = ((m[0, 1]+m[1, 0])/s, 0.25*s, (m[1, 2]+m[2, 1])/s, (m[0, 2]-m[2, 0])/s)
        else:
            s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q = ((m[0, 2]+m[2, 0])/s, (m[1, 2]+m[2, 1])/s, 0.25*s, (m[1, 0]-m[0, 1])/s)
    norm = math.sqrt(sum(v*v for v in q))
    return tuple(float(v/norm) for v in q)

def quaternion_xyzw_to_matrix(quaternion) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError("Quaternion must contain four finite xyzw values")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("Quaternion norm must be non-zero")
    x, y, z, w = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=np.float64)

def camera_pose_from_plan(camera, width: int, height: int) -> dict:
    """Match SynGen's renderer camera basis: optical +X right, +Y down, +Z forward."""
    position = np.asarray(camera.position, dtype=np.float64)
    forward = np.asarray(camera.look_at, dtype=np.float64) - position
    length = float(np.linalg.norm(forward))
    if length < 1e-10:
        raise ValueError("Camera position and look_at must differ")
    forward /= length
    world_up = np.array([0., 0., 1.])
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1., 0., 0.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    roll = math.radians(float(camera.roll_deg))
    right, up = right*math.cos(roll)+up*math.sin(roll), -right*math.sin(roll)+up*math.cos(roll)
    rotation = np.column_stack((right, -up, forward))
    fx, fy, cx, cy = camera.intrinsics(width, height)
    return {
        "frame_id": "camera_optical_frame",
        "position": [float(v) for v in position],
        "orientation_xyzw": list(matrix_to_quaternion_xyzw(rotation)),
        "intrinsics": {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy)},
        "distortion": {"model": "none", "coefficients": []},
    }

class GroundTruthAPI:
    """Independent ground-truth operations; no SDK manager is required."""
    def validate_instances(self, mask, instance_to_class: Mapping[int, int], expected_shape=None):
        validate_instance_pass(mask, instance_to_class, expected_shape)

    def derive_instances(self, mask, instance_to_class: Mapping[int, int],
                         unoccluded_areas=None, min_area_px: int = 1,
                         min_visibility_ratio: float = 0.0):
        return derive_instances(mask, instance_to_class, unoccluded_areas,
                                min_area_px, min_visibility_ratio)

    def from_render_frame(self, frame: RenderFrame, rgb=None, coordinate_frame: str = "base_link"):
        """Convert a RenderFrame into a renderer-neutral 6D DatasetFrame."""
        from syngen.exporters.base import CameraAnnotation, DatasetFrame, ObjectAnnotation
        if coordinate_frame != "base_link":
            raise ValueError("The initial canonical coordinate frame must be 'base_link'")
        height, width = frame.rgb.shape[:2]
        if frame.plan.camera is None:
            raise ValueError("A camera pose is required to create 6D ground truth")
        camera = CameraAnnotation(**camera_pose_from_plan(frame.plan.camera, width, height))
        objects = []
        for obj in frame.plan.objects:
            if not obj.is_target or obj.instance_id <= 0 or obj.class_id is None:
                continue
            visible = (np.asarray(frame.instance_mask) == int(obj.instance_id)).astype(np.uint8)
            rotation = euler_xyz_matrix(obj.roll_rad, obj.pitch_rad, obj.yaw_rad)
            dimensions = np.asarray(obj.model_dimensions or obj.extents, dtype=np.float64)
            half = dimensions * 0.5
            corners = np.array([[x, y, z] for x in (-half[0], half[0])
                                for y in (-half[1], half[1])
                                for z in (0.0, dimensions[2])], dtype=np.float64)
            rotated = corners @ rotation.T
            bounds_min, bounds_max = rotated.min(axis=0), rotated.max(axis=0)
            if obj.pose_position is None:
                raise ValueError("Scene object is missing its exact object-local pose origin; regenerate the ScenePlan with the current SDK")
            position = np.asarray(obj.pose_position, dtype=np.float64)
            world_corners = rotated + position
            bbox_min, bbox_max = world_corners.min(axis=0), world_corners.max(axis=0)
            ys, xs = np.nonzero(visible)
            has_unoccluded_area = obj.instance_id in (frame.unoccluded_areas or {})
            unoccluded = int((frame.unoccluded_areas or {}).get(obj.instance_id, 0))
            if has_unoccluded_area and unoccluded < int(visible.sum()):
                raise ValueError("Unoccluded pixel count is smaller than visible pixels for instance {}".format(obj.instance_id))
            unoccluded_masks = frame.unoccluded_masks or {}
            full_mask = None
            if obj.instance_id in unoccluded_masks:
                full_mask = (np.asarray(unoccluded_masks[obj.instance_id]) > 0).astype(np.uint8)
            elif has_unoccluded_area and unoccluded == int(visible.sum()):
                full_mask = visible.copy()
            if full_mask is not None and int(full_mask.sum()) > 0:
                visibility = float(min(1.0, visible.sum() / int(full_mask.sum())))
            elif has_unoccluded_area and unoccluded > 0:
                visibility = float(min(1.0, visible.sum() / unoccluded))
            else:
                visibility = None
            objects.append(ObjectAnnotation(
                object_id=int(obj.instance_id), class_id=int(obj.class_id), name=str(obj.name),
                position=[float(v) for v in position],
                orientation_xyzw=list(matrix_to_quaternion_xyzw(rotation)),
                dimensions=[float(v) for v in dimensions],
                bbox_3d_min=[float(v) for v in bbox_min], bbox_3d_max=[float(v) for v in bbox_max],
                bbox_2d=([int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)]
                         if xs.size else None),
                visible_mask=visible, mask=full_mask,
                visibility=visibility,
                model_path=obj.model_path, model_id=int(obj.class_id),
            ))
        return DatasetFrame(
            image_id=int(frame.plan.frame_index), split=str(frame.plan.split),
            rgb=np.asarray(rgb if rgb is not None else frame.rgb),
            depth_m=None if frame.depth_m is None else np.asarray(frame.depth_m),
            camera=camera, objects=objects,
            metadata={"seed": int(frame.plan.seed), "environment": frame.plan.environment_name},
            coordinate_frame=coordinate_frame,
        )
