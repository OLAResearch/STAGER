"""Shared JSON schemas for LLM structured outputs.

We intentionally hand-author the JSON Schema for `StepResponse` instead of using
`pydantic`'s `model_json_schema()` output because:
- Provider "strict JSON schema" support often has limitations around `$ref`
  / `$defs`.
- A small, explicit schema is easier to reason about and test.
- OpenAI's structured output doesn't support `oneOf`, requiring a flattened schema.
"""

from __future__ import annotations

from typing import Any



CoordMode = str
CropMode = str
AnswerSchemaVariant = str


def _validate_ablation_modes(*, coord_mode: CoordMode, crop_mode: CropMode) -> None:
    from stager.agent.actions import validate_navigation_modes
    validate_navigation_modes(coord_mode=coord_mode, crop_mode=crop_mode)


def _crop_oneof_schema(*, coord_mode: CoordMode, crop_mode: CropMode) -> dict[str, Any]:
    if coord_mode == "pixel" and crop_mode == "box":
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "action_type": {"type": "string", "enum": ["crop"]},
                "x": {"type": "integer", "minimum": 0},
                "y": {"type": "integer", "minimum": 0},
                "width": {"type": "integer", "exclusiveMinimum": 0},
                "height": {"type": "integer", "exclusiveMinimum": 0},
            },
            "required": ["action_type", "x", "y", "width", "height"],
        }
    elif coord_mode == "ratio" and crop_mode == "box":
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "action_type": {"type": "string", "enum": ["crop"]},
                "x_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "y_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "width_ratio": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                "height_ratio": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            },
            "required": [
                "action_type",
                "x_ratio",
                "y_ratio",
                "width_ratio",
                "height_ratio",
            ],
        }
    elif coord_mode == "pixel" and crop_mode == "fixed_fov":
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "action_type": {"type": "string", "enum": ["crop"]},
                "center_x": {"type": "integer", "minimum": 0},
                "center_y": {"type": "integer", "minimum": 0},
                "fov_size": {"type": "integer", "exclusiveMinimum": 0},
            },
            "required": ["action_type", "center_x", "center_y", "fov_size"],
        }
    elif coord_mode == "center_ratio" and crop_mode == "fixed_fov":
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "action_type": {"type": "string", "enum": ["crop"]},
                "center_x_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "center_y_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "fov_size": {"type": "integer", "exclusiveMinimum": 0},
            },
            "required": [
                "action_type",
                "center_x_ratio",
                "center_y_ratio",
                "fov_size",
            ],
        }
    elif coord_mode == "center_pixel" and crop_mode == "flex_pixel":
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "action_type": {"type": "string", "enum": ["crop"]},
                "center_x": {"type": "integer", "minimum": 0},
                "center_y": {"type": "integer", "minimum": 0},
                "width": {"type": "integer", "exclusiveMinimum": 0},
                "height": {"type": "integer", "exclusiveMinimum": 0},
            },
            "required": ["action_type", "center_x", "center_y", "width", "height"],
        }
    elif coord_mode == "ratio" and crop_mode == "flex_pixel":
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "action_type": {"type": "string", "enum": ["crop"]},
                "x_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "y_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "width": {"type": "integer", "exclusiveMinimum": 0},
                "height": {"type": "integer", "exclusiveMinimum": 0},
            },
            "required": ["action_type", "x_ratio", "y_ratio", "width", "height"],
        }
    elif coord_mode == "center_ratio" and crop_mode == "flex_pixel":
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "action_type": {"type": "string", "enum": ["crop"]},
                "center_x_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "center_y_ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "width": {"type": "integer", "exclusiveMinimum": 0},
                "height": {"type": "integer", "exclusiveMinimum": 0},
            },
            "required": [
                "action_type",
                "center_x_ratio",
                "center_y_ratio",
                "width",
                "height",
            ],
        }
    else:
        _validate_ablation_modes(coord_mode=coord_mode, crop_mode=crop_mode)
        raise AssertionError("unreachable")


def step_response_json_schema(
    *,
    coord_mode: CoordMode = "pixel",
    crop_mode: CropMode = "box",
    include_evidence_need: bool = False,
    include_spatial_intent: bool = False,
) -> dict[str, Any]:
    """Return a provider-friendly JSON Schema for `StepResponse`.

    This schema uses `oneOf` for the action discriminated union.
    Works with Anthropic tool use but NOT OpenAI structured output.
    For OpenAI, use `step_response_json_schema_openai()`.
    """
    _validate_ablation_modes(coord_mode=coord_mode, crop_mode=crop_mode)
    evidence_properties = (
        {
            "evidence_need": {
                "type": ["string", "null"],
                "minLength": 1,
                "maxLength": 240,
                "description": (
                    "Short visual evidence request; non-empty for crop and null "
                    "for answer"
                ),
            }
        }
        if include_evidence_need
        else {}
    )
    crop_schema = _crop_oneof_schema(
        coord_mode=coord_mode,
        crop_mode=crop_mode,
    )
    if include_spatial_intent:
        crop_schema["properties"].update(
            {
                "direction": {
                    "type": "string",
                    "enum": [
                        "none",
                        "left",
                        "right",
                        "up",
                        "down",
                        "up_left",
                        "up_right",
                        "down_left",
                        "down_right",
                    ],
                },
                "zoom": {
                    "type": "string",
                    "enum": ["none", "in", "out"],
                },
            }
        )
        crop_schema["required"].extend(["direction", "zoom"])

    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "reasoning": {
                "type": "string",
                "minLength": 1,
                "description": "Concise reasoning for the action",
            },
            **evidence_properties,
            "action": {
                "description": "The action to take",
                "oneOf": [
                    crop_schema,
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "action_type": {"type": "string", "enum": ["answer"]},
                            "answer_text": {"type": "string", "minLength": 1},
                        },
                        "required": ["action_type", "answer_text"],
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "action_type": {"type": "string", "enum": ["conch"]},
                            "hypotheses": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"type": "string", "minLength": 1},
                                "description": "Text hypotheses to score with CONCH",
                            },
                        },
                        "required": ["action_type", "hypotheses"],
                    },
                ],
            },
        },
        "required": [
            "reasoning",
            *(["evidence_need"] if include_evidence_need else []),
            "action",
        ],
    }


def _openai_crop_fields(
    *,
    coord_mode: CoordMode,
    crop_mode: CropMode,
) -> tuple[dict[str, Any], list[str], str]:
    if coord_mode == "pixel" and crop_mode == "box":
        return (
            {
                "x": {
                    "type": ["integer", "null"],
                    "minimum": 0,
                    "description": "X coord (crop only, null for answer)",
                },
                "y": {
                    "type": ["integer", "null"],
                    "minimum": 0,
                    "description": "Y coord (crop only, null for answer)",
                },
                "width": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Width (crop only, null for answer)",
                },
                "height": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Height (crop only, null for answer)",
                },
            },
            ["x", "y", "width", "height"],
            "Action: crop (x/y/width/height) or answer (text)",
        )
    elif coord_mode == "ratio" and crop_mode == "box":
        return (
            {
                "x_ratio": {
                    "type": ["number", "null"],
                    "minimum": 0,
                    "maximum": 1,
                    "description": "X ratio (crop only, null for answer)",
                },
                "y_ratio": {
                    "type": ["number", "null"],
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Y ratio (crop only, null for answer)",
                },
                "width_ratio": {
                    "type": ["number", "null"],
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                    "description": "Width ratio (crop only, null for answer)",
                },
                "height_ratio": {
                    "type": ["number", "null"],
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                    "description": "Height ratio (crop only, null for answer)",
                },
            },
            ["x_ratio", "y_ratio", "width_ratio", "height_ratio"],
            "Action: crop (x_ratio/y_ratio/width_ratio/height_ratio) or answer (text)",
        )
    elif coord_mode == "pixel" and crop_mode == "fixed_fov":
        return (
            {
                "center_x": {
                    "type": ["integer", "null"],
                    "minimum": 0,
                    "description": "Center X coord (crop only, null for answer)",
                },
                "center_y": {
                    "type": ["integer", "null"],
                    "minimum": 0,
                    "description": "Center Y coord (crop only, null for answer)",
                },
                "fov_size": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Square FOV size (crop only, null for answer)",
                },
            },
            ["center_x", "center_y", "fov_size"],
            "Action: crop (center_x/center_y/fov_size) or answer (text)",
        )
    elif coord_mode == "center_ratio" and crop_mode == "fixed_fov":
        return (
            {
                "center_x_ratio": {
                    "type": ["number", "null"],
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Center X ratio (crop only, null for answer)",
                },
                "center_y_ratio": {
                    "type": ["number", "null"],
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Center Y ratio (crop only, null for answer)",
                },
                "fov_size": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Square FOV size (crop only, null for answer)",
                },
            },
            ["center_x_ratio", "center_y_ratio", "fov_size"],
            "Action: crop (center_x_ratio/center_y_ratio/fov_size) or answer (text)",
        )
    elif coord_mode == "center_pixel" and crop_mode == "flex_pixel":
        return (
            {
                "center_x": {
                    "type": ["integer", "null"],
                    "minimum": 0,
                    "description": "Center X coord (crop only, null for answer)",
                },
                "center_y": {
                    "type": ["integer", "null"],
                    "minimum": 0,
                    "description": "Center Y coord (crop only, null for answer)",
                },
                "width": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Width (crop only, null for answer)",
                },
                "height": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Height (crop only, null for answer)",
                },
            },
            ["center_x", "center_y", "width", "height"],
            "Action: crop (center_x/center_y/width/height) or answer (text)",
        )
    elif coord_mode == "ratio" and crop_mode == "flex_pixel":
        return (
            {
                "x_ratio": {
                    "type": ["number", "null"],
                    "minimum": 0,
                    "maximum": 1,
                    "description": "X ratio (crop only, null for answer)",
                },
                "y_ratio": {
                    "type": ["number", "null"],
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Y ratio (crop only, null for answer)",
                },
                "width": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Width (crop only, null for answer)",
                },
                "height": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Height (crop only, null for answer)",
                },
            },
            ["x_ratio", "y_ratio", "width", "height"],
            "Action: crop (x_ratio/y_ratio/width/height) or answer (text)",
        )
    elif coord_mode == "center_ratio" and crop_mode == "flex_pixel":
        return (
            {
                "center_x_ratio": {
                    "type": ["number", "null"],
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Center X ratio (crop only, null for answer)",
                },
                "center_y_ratio": {
                    "type": ["number", "null"],
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Center Y ratio (crop only, null for answer)",
                },
                "width": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Width (crop only, null for answer)",
                },
                "height": {
                    "type": ["integer", "null"],
                    "exclusiveMinimum": 0,
                    "description": "Height (crop only, null for answer)",
                },
            },
            ["center_x_ratio", "center_y_ratio", "width", "height"],
            "Action: crop (center_x_ratio/center_y_ratio/width/height) or answer (text)",
        )
    else:
        _validate_ablation_modes(coord_mode=coord_mode, crop_mode=crop_mode)
        raise AssertionError("unreachable")


def step_response_json_schema_openai(
    *,
    coord_mode: CoordMode = "pixel",
    crop_mode: CropMode = "box",
    answer_schema_variant: AnswerSchemaVariant | None = None,
    include_evidence_need: bool = False,
    include_spatial_intent: bool = False,
    reasoning_only: bool = False,
    answer_only: bool = False,
) -> dict[str, Any]:
    """Return an OpenAI-compatible JSON Schema for `StepResponse`.

    OpenAI's structured output doesn't support `oneOf`, so we flatten the
    action union into a single object with all fields. The `action_type`
    discriminator indicates which fields are meaningful.
    """
    _validate_ablation_modes(coord_mode=coord_mode, crop_mode=crop_mode)
    crop_props, crop_required, action_description = _openai_crop_fields(
        coord_mode=coord_mode,
        crop_mode=crop_mode,
    )
    answer_text_schema: dict[str, Any]
    if answer_schema_variant == "panda":
        answer_text_schema = {
            "type": ["object", "null"],
            "additionalProperties": False,
            "description": "PANDA final answer object (answer only, null for crop)",
            "properties": {
                "primary_pattern": {"type": ["integer", "null"]},
                "secondary_pattern": {"type": ["integer", "null"]},
                "total_score": {"type": ["integer", "null"]},
                "isup_grade": {"type": "integer", "minimum": 0, "maximum": 5},
            },
            "required": [
                "primary_pattern",
                "secondary_pattern",
                "total_score",
                "isup_grade",
            ],
        }
    elif answer_schema_variant == "numeric_choice":
        answer_text_schema = {
            "type": ["string", "null"],
            "pattern": "^[0-9]+$",
            "description": "Numeric option only (answer only, null for crop)",
        }
    else:
        answer_text_schema = {
            "type": ["string", "null"],
            "minLength": 1,
            "description": "Final answer (answer only, null for crop)",
        }
    if reasoning_only:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "reasoning": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Morphology-focused reasoning with evidence, uncertainty, "
                        "and next discriminative evidence"
                    ),
                },
                "evidence_need": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": 240,
                    "description": "Retrieval query for retrieve; null for answer",
                },
                "action": {
                    "type": "object",
                    "additionalProperties": False,
                    "description": "retrieve the top PLIP patch or provide the final answer",
                    "properties": {
                        "action_type": {
                            "type": "string",
                            "enum": (
                                ["answer"] if answer_only else ["retrieve", "answer"]
                            ),
                        },
                        "answer_text": answer_text_schema,
                    },
                    "required": ["action_type", "answer_text"],
                },
            },
            "required": ["reasoning", "evidence_need", "action"],
        }

    evidence_properties = (
        {
            "evidence_need": {
                "type": ["string", "null"],
                "minLength": 1,
                "maxLength": 240,
                "description": (
                    "Short visual evidence request; non-empty for crop and null "
                    "for answer"
                ),
            }
        }
        if include_evidence_need
        else {}
    )
    spatial_properties = (
        {
            "direction": {
                "type": ["string", "null"],
                "enum": [
                    "none",
                    "left",
                    "right",
                    "up",
                    "down",
                    "up_left",
                    "up_right",
                    "down_left",
                    "down_right",
                    None,
                ],
                "description": "Spatial direction for crop; null for answer",
            },
            "zoom": {
                "type": ["string", "null"],
                "enum": ["none", "in", "out", None],
                "description": "FOV scale change for crop; null for answer",
            },
        }
        if include_spatial_intent
        else {}
    )
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "reasoning": {
                "type": "string",
                "minLength": 1,
                "description": "Concise reasoning for the action",
            },
            **evidence_properties,
            "action": {
                "type": "object",
                "additionalProperties": False,
                "description": action_description,
                "properties": {
                    "action_type": {
                        "type": "string",
                        "enum": ["crop", "answer", "conch"],
                        "description": (
                            "crop=zoom region, answer=final response, "
                            "conch=score hypotheses"
                        ),
                    },
                    **spatial_properties,
                    **crop_props,
                    "answer_text": answer_text_schema,
                    "hypotheses": {
                        "type": ["array", "null"],
                        "minItems": 1,
                        "description": (
                            "Text hypotheses to score (conch only, null otherwise)"
                        ),
                        "items": {"type": "string", "minLength": 1},
                    },
                },
                "required": [
                    "action_type",
                    *(["direction", "zoom"] if include_spatial_intent else []),
                    *crop_required,
                    "answer_text",
                    "hypotheses",
                ],
            },
        },
        "required": [
            "reasoning",
            *(["evidence_need"] if include_evidence_need else []),
            "action",
        ],
    }
