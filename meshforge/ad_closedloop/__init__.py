"""Paired emergence and kinematic perception-in-the-loop replay."""

from .benchmark import (
    compare_training_arms,
    detection_metrics,
    emergence_event,
    episode_metrics,
    evaluate_rendered_pair,
    mine_emergence_windows,
    paired_bootstrap,
    plan_longitudinal,
    project_ground,
    rgb_range,
    score_plan,
    stratified_split,
)

__all__ = [
    "compare_training_arms",
    "detection_metrics",
    "emergence_event",
    "episode_metrics",
    "evaluate_rendered_pair",
    "mine_emergence_windows",
    "paired_bootstrap",
    "plan_longitudinal",
    "project_ground",
    "rgb_range",
    "score_plan",
    "stratified_split",
]
