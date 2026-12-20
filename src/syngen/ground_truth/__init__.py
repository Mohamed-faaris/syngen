"""Renderer-independent instance ground truth."""
from .instances import InstanceRecord, derive_instances, validate_instance_pass

__all__ = ["InstanceRecord", "derive_instances", "validate_instance_pass"]
