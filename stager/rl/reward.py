"""Binary outcome reward for the paper's GRPO training."""

from typing import Any


def compute_outcome_reward(
    *, final_success: bool, first_action_type: str
) -> dict[str, Any]:
    """Score the final answer and keep the saved rollout audit schema."""
    score = float(final_success)
    return {
        "reward_total": score,
        "reward_success": score,
        "reward_success_indicator": score,
        "first_action_type": first_action_type,
        "reward_mode": "success",
        # Paper training rows contain no crop references. Preserve audit fields
        # used by existing consumers of the saved rollout records.
        "reward_geo": 0.0,
        "reward_geo_raw": 0.0,
        "reward_iou": 0.0,
        "reward_dist": 0.0,
        "bbox_iou": 0.0,
        "distance_similarity": 0.0,
        "center_distance": None,
        "selected_reference_index": None,
        "selected_reference_sources": [],
        "selected_reference_provenance_count": 0,
        "reward_geometry_gate": 1.0,
    }
