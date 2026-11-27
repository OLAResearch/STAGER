"""Record successful first actions in rollout audits."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping


def _stable_id(prefix: str, value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(encoded).hexdigest()[:20]}"


def build_discovery_candidate(
    audit: Mapping[str, Any],
    *,
    subset: str,
    manifest_case_id: str,
    slide_width: int,
    slide_height: int,
    run_id: str,
    request_id: str,
    policy_id: str,
    sampling: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return a raw success candidate without changing any reward references."""
    if not audit.get("final_success"):
        return None
    action_type = str(audit.get("first_action_type", "invalid"))
    if action_type not in {"crop", "answer"}:
        return None
    if action_type == "crop" and audit.get("first_region") is None:
        return None

    occurrence = {
        "run_id": run_id,
        "request_id": request_id,
        "policy_id": policy_id,
        "initial_policy_id": audit.get("initial_policy_id"),
        "rollout_context": dict(audit.get("rollout_context", {})),
        "sampling": dict(sampling),
        "final_answer": str(audit.get("final_answer", "")),
        "truth_label": audit.get("truth_label"),
        "predicted_label": audit.get("predicted_label"),
        "benchmark_correct": True,
        "trajectory": list(audit.get("trajectory", [])),
        "reward_components": {
            key: value
            for key, value in audit.items()
            if key.startswith("reward_")
            or key
            in {
                "bbox_iou",
                "distance_similarity",
                "center_distance",
                "selected_reference_index",
                "selected_reference_sources",
                "selected_reference_provenance_count",
            }
        },
        "token_profile": {
            key: audit.get(key)
            for key in (
                "per_turn_token_profile",
                "policy_tokens",
                "environment_tokens",
                "trajectory_tokens",
                "context_utilization",
                "context_exhausted",
                "truncated",
                "force_answer",
                "invalid_generations",
            )
        },
    }
    occurrence["occurrence_id"] = _stable_id(
        "rollout", {**occurrence, "case_key": [subset, manifest_case_id]}
    )
    return {
        "schema_version": 1,
        "discovery_type": f"successful_first_{action_type}",
        "case_key": [subset, manifest_case_id],
        "subset": subset,
        "manifest_case_id": manifest_case_id,
        "first_action_type": action_type,
        "first_region": audit.get("first_region"),
        "normalized_bbox": audit.get("predicted_first_bbox"),
        "slide_width": int(slide_width),
        "slide_height": int(slide_height),
        "occurrence": occurrence,
    }
