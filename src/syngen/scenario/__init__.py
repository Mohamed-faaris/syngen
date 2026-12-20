"""Scenario composition contracts and adapters."""
from .contracts import Scenario, ScenarioObject
from .adapter import scenario_from_plan

__all__ = ["Scenario", "ScenarioObject", "scenario_from_plan"]
