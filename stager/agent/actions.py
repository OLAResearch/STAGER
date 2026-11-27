"""Agent action formatting, crop conversion, and run-mode helpers.

These helpers are kept together because they define the user-visible navigation
contract: valid ablation modes, action text written into history, crop action
coordinates, and Reflection decision parsing.
"""

from __future__ import annotations

from typing import Any, Literal, TypeAlias

from stager.llm.protocol import BoundingBoxAction
from stager.slides.primitives import Region, Size
from stager.slides.validators import GeometryValidator


def format_action_for_prompt(
    action: Any,
    *,
    coord_mode: str,
    crop_mode: str,
) -> str:
    """Format an action exactly as the existing prompt history used to."""
    action_type = getattr(action, "action_type", None)
    if action_type == "crop":
        return format_crop_action(action, coord_mode=coord_mode, crop_mode=crop_mode)
    if action_type == "conch":
        return f"conch(hypotheses={list(action.hypotheses)!r})"
    if action_type == "retrieve":
        return "retrieve()"
    return f'answer("{action.answer_text}")'


def format_crop_action(
    action: Any,
    *,
    coord_mode: str,
    crop_mode: str,
) -> str:
    intent_parts = []
    if getattr(action, "direction", None) is not None:
        intent_parts.append(f"direction={action.direction}")
    if getattr(action, "zoom", None) is not None:
        intent_parts.append(f"zoom={action.zoom}")
    intent_prefix = ", ".join(intent_parts)
    if intent_prefix:
        intent_prefix += ", "
    if coord_mode == "pixel" and crop_mode == "box":
        return (
            f"crop({intent_prefix}x={action.x}, y={action.y}, width={action.width}, "
            f"height={action.height})"
        )
    if coord_mode == "ratio" and crop_mode == "box":
        return (
            f"crop({intent_prefix}x_ratio={action.x_ratio}, y_ratio={action.y_ratio}, "
            f"width_ratio={action.width_ratio}, "
            f"height_ratio={action.height_ratio})"
        )
    if coord_mode == "pixel" and crop_mode == "fixed_fov":
        return (
            f"crop({intent_prefix}center_x={action.center_x}, center_y={action.center_y}, "
            f"fov_size={action.fov_size})"
        )
    if coord_mode == "center_ratio" and crop_mode == "fixed_fov":
        return (
            f"crop({intent_prefix}center_x_ratio={action.center_x_ratio}, "
            f"center_y_ratio={action.center_y_ratio}, "
            f"fov_size={action.fov_size})"
        )
    if coord_mode == "center_pixel" and crop_mode == "flex_pixel":
        return (
            f"crop({intent_prefix}center_x={action.center_x}, center_y={action.center_y}, "
            f"width={action.width}, height={action.height})"
        )
    if coord_mode == "ratio" and crop_mode == "flex_pixel":
        return (
            f"crop({intent_prefix}x_ratio={action.x_ratio}, y_ratio={action.y_ratio}, "
            f"width={action.width}, height={action.height})"
        )
    if coord_mode == "center_ratio" and crop_mode == "flex_pixel":
        return (
            f"crop({intent_prefix}center_x_ratio={action.center_x_ratio}, "
            f"center_y_ratio={action.center_y_ratio}, "
            f"width={action.width}, height={action.height})"
        )
    return str(action)


def _clamp_float(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def _clamp_int(value: int, lower: int, upper: int) -> int:
    return max(lower, min(value, upper))


def crop_action_from_region(
    region: Region,
    *,
    coord_mode: str,
    crop_mode: str,
    slide_bounds: Size,
    allow_padding: bool = False,
) -> BoundingBoxAction:
    """Encode an executed Level-0 region in the configured action schema.

    ``allow_padding`` is reserved for executed crops whose reader semantics
    explicitly support out-of-bounds padding, such as PLIP recovery patches.
    Normal navigation remains strictly bounded by default.
    """
    if not allow_padding and (
        region.x < 0
        or region.y < 0
        or region.x + region.width > slide_bounds.width
        or region.y + region.height > slide_bounds.height
    ):
        raise ValueError("region must lie within slide bounds")

    center_x = region.x + region.width // 2
    center_y = region.y + region.height // 2
    if coord_mode == "pixel" and crop_mode == "box":
        return BoundingBoxAction(
            x=region.x,
            y=region.y,
            width=region.width,
            height=region.height,
        )
    if coord_mode == "ratio" and crop_mode == "box":
        return BoundingBoxAction(
            x_ratio=region.x / slide_bounds.width,
            y_ratio=region.y / slide_bounds.height,
            width_ratio=region.width / slide_bounds.width,
            height_ratio=region.height / slide_bounds.height,
        )
    if crop_mode == "fixed_fov":
        if region.width != region.height:
            raise ValueError("fixed_fov recovery region must be square")
        if coord_mode == "pixel":
            return BoundingBoxAction(
                center_x=center_x,
                center_y=center_y,
                fov_size=region.width,
            )
        if coord_mode == "center_ratio":
            return BoundingBoxAction(
                center_x_ratio=center_x / slide_bounds.width,
                center_y_ratio=center_y / slide_bounds.height,
                fov_size=region.width,
            )
    if coord_mode == "center_pixel" and crop_mode == "flex_pixel":
        return BoundingBoxAction(
            center_x=center_x,
            center_y=center_y,
            width=region.width,
            height=region.height,
        )
    if coord_mode == "ratio" and crop_mode == "flex_pixel":
        return BoundingBoxAction(
            x_ratio=region.x / slide_bounds.width,
            y_ratio=region.y / slide_bounds.height,
            width=region.width,
            height=region.height,
        )
    if coord_mode == "center_ratio" and crop_mode == "flex_pixel":
        return BoundingBoxAction(
            center_x_ratio=center_x / slide_bounds.width,
            center_y_ratio=center_y / slide_bounds.height,
            width=region.width,
            height=region.height,
        )
    raise ValueError(
        "Unsupported crop mode combination: "
        f"coord_mode={coord_mode!r}, crop_mode={crop_mode!r}"
    )


def region_from_crop_action(
    action: Any,
    *,
    coord_mode: str,
    crop_mode: str,
    slide_bounds: Size,
    validator: GeometryValidator,
) -> Region:
    """Convert a crop action to the exact Level-0 region used previously."""
    if coord_mode == "pixel" and crop_mode == "box":
        if (
            action.x is None
            or action.y is None
            or action.width is None
            or action.height is None
        ):
            raise ValueError("crop requires x, y, width, and height")
        return Region(x=action.x, y=action.y, width=action.width, height=action.height)
    if coord_mode == "ratio" and crop_mode == "box":
        if (
            action.x_ratio is None
            or action.y_ratio is None
            or action.width_ratio is None
            or action.height_ratio is None
        ):
            raise ValueError(
                "ratio crop requires x_ratio, y_ratio, width_ratio, "
                "and height_ratio"
            )
        x_ratio = _clamp_float(action.x_ratio, 0.0, 1.0)
        y_ratio = _clamp_float(action.y_ratio, 0.0, 1.0)
        width_ratio = _clamp_float(action.width_ratio, 0.0, 1.0)
        height_ratio = _clamp_float(action.height_ratio, 0.0, 1.0)
        x = round(x_ratio * slide_bounds.width)
        y = round(y_ratio * slide_bounds.height)
        width = max(1, round(width_ratio * slide_bounds.width))
        height = max(1, round(height_ratio * slide_bounds.height))
        region = Region(x=x, y=y, width=width, height=height)
        return validator.clamp_region(region, slide_bounds)
    if coord_mode == "pixel" and crop_mode == "fixed_fov":
        if action.center_x is None or action.center_y is None or action.fov_size is None:
            raise ValueError("fixed_fov crop requires center_x, center_y, and fov_size")
        size = max(1, min(action.fov_size, slide_bounds.width, slide_bounds.height))
        center_x = _clamp_int(action.center_x, 0, slide_bounds.width - 1)
        center_y = _clamp_int(action.center_y, 0, slide_bounds.height - 1)
        x = center_x - size // 2
        y = center_y - size // 2
        x = _clamp_int(x, 0, slide_bounds.width - size)
        y = _clamp_int(y, 0, slide_bounds.height - size)
        return Region(x=x, y=y, width=size, height=size)
    if coord_mode == "center_ratio" and crop_mode == "fixed_fov":
        if (
            action.center_x_ratio is None
            or action.center_y_ratio is None
            or action.fov_size is None
        ):
            raise ValueError(
                "center_ratio fixed_fov crop requires center_x_ratio, "
                "center_y_ratio, and fov_size"
            )
        size = max(1, min(action.fov_size, slide_bounds.width, slide_bounds.height))
        center_x_ratio = _clamp_float(action.center_x_ratio, 0.0, 1.0)
        center_y_ratio = _clamp_float(action.center_y_ratio, 0.0, 1.0)
        center_x = round(center_x_ratio * slide_bounds.width)
        center_y = round(center_y_ratio * slide_bounds.height)
        center_x = _clamp_int(center_x, 0, slide_bounds.width - 1)
        center_y = _clamp_int(center_y, 0, slide_bounds.height - 1)
        x = center_x - size // 2
        y = center_y - size // 2
        x = _clamp_int(x, 0, slide_bounds.width - size)
        y = _clamp_int(y, 0, slide_bounds.height - size)
        return Region(x=x, y=y, width=size, height=size)
    if coord_mode == "center_pixel" and crop_mode == "flex_pixel":
        if (
            action.center_x is None
            or action.center_y is None
            or action.width is None
            or action.height is None
        ):
            raise ValueError(
                "center_pixel flex_pixel crop requires center_x, center_y, "
                "width, and height"
            )
        width = max(1, min(action.width, slide_bounds.width))
        height = max(1, min(action.height, slide_bounds.height))
        center_x = _clamp_int(action.center_x, 0, slide_bounds.width - 1)
        center_y = _clamp_int(action.center_y, 0, slide_bounds.height - 1)
        x = center_x - width // 2
        y = center_y - height // 2
        x = _clamp_int(x, 0, slide_bounds.width - width)
        y = _clamp_int(y, 0, slide_bounds.height - height)
        return Region(x=x, y=y, width=width, height=height)
    if coord_mode == "ratio" and crop_mode == "flex_pixel":
        if (
            action.x_ratio is None
            or action.y_ratio is None
            or action.width is None
            or action.height is None
        ):
            raise ValueError(
                "ratio flex_pixel crop requires x_ratio, y_ratio, width, and height"
            )
        x_ratio = _clamp_float(action.x_ratio, 0.0, 1.0)
        y_ratio = _clamp_float(action.y_ratio, 0.0, 1.0)
        x = round(x_ratio * slide_bounds.width)
        y = round(y_ratio * slide_bounds.height)
        region = Region(
            x=x,
            y=y,
            width=max(1, action.width),
            height=max(1, action.height),
        )
        return validator.clamp_region(region, slide_bounds)
    if coord_mode == "center_ratio" and crop_mode == "flex_pixel":
        if (
            action.center_x_ratio is None
            or action.center_y_ratio is None
            or action.width is None
            or action.height is None
        ):
            raise ValueError(
                "center_ratio flex_pixel crop requires center_x_ratio, "
                "center_y_ratio, width, and height"
            )
        center_x_ratio = _clamp_float(action.center_x_ratio, 0.0, 1.0)
        center_y_ratio = _clamp_float(action.center_y_ratio, 0.0, 1.0)
        width = max(1, min(action.width, slide_bounds.width))
        height = max(1, min(action.height, slide_bounds.height))
        center_x = round(center_x_ratio * slide_bounds.width)
        center_y = round(center_y_ratio * slide_bounds.height)
        center_x = _clamp_int(center_x, 0, slide_bounds.width - 1)
        center_y = _clamp_int(center_y, 0, slide_bounds.height - 1)
        x = center_x - width // 2
        y = center_y - height // 2
        x = _clamp_int(x, 0, slide_bounds.width - width)
        y = _clamp_int(y, 0, slide_bounds.height - height)
        return Region(x=x, y=y, width=width, height=height)
    raise ValueError(
        "Unsupported crop mode combination: "
        f"coord_mode={coord_mode!r}, crop_mode={crop_mode!r}"
    )


CoordMode: TypeAlias = Literal["pixel", "ratio", "center_pixel", "center_ratio"]
CropMode: TypeAlias = Literal["box", "fixed_fov", "flex_pixel"]
HistoryMode: TypeAlias = Literal["full", "partial_history"]

VALID_COORD_MODES = {"pixel", "ratio", "center_pixel", "center_ratio"}
VALID_CROP_MODES = {"box", "fixed_fov", "flex_pixel"}
VALID_HISTORY_MODES = {"full", "partial_history"}
SUPPORTED_CROP_MODE_COMBINATIONS = {
    ("pixel", "box"),
    ("ratio", "box"),
    ("pixel", "fixed_fov"),
    ("center_ratio", "fixed_fov"),
    ("ratio", "flex_pixel"),
    ("center_pixel", "flex_pixel"),
    ("center_ratio", "flex_pixel"),
}


def validate_navigation_modes(
    *,
    coord_mode: str,
    crop_mode: str,
    history_mode: str | None = None,
) -> None:
    """Validate existing navigation ablation modes without changing semantics."""
    if coord_mode not in VALID_COORD_MODES:
        raise ValueError(
            "coord_mode must be 'pixel', 'ratio', 'center_pixel', or 'center_ratio'"
        )
    if crop_mode not in VALID_CROP_MODES:
        raise ValueError("crop_mode must be 'box', 'fixed_fov', or 'flex_pixel'")
    if history_mode is not None and history_mode not in VALID_HISTORY_MODES:
        raise ValueError("history_mode must be 'full' or 'partial_history'")
    if (coord_mode, crop_mode) not in SUPPORTED_CROP_MODE_COMBINATIONS:
        raise ValueError(
            "Unsupported crop mode combination: "
            f"coord_mode={coord_mode!r}, crop_mode={crop_mode!r}"
        )
    if history_mode == "partial_history" and (
        coord_mode != "pixel" or crop_mode != "box"
    ):
        raise ValueError(
            "history_mode='partial_history' is only supported as a single "
            "ablation with coord_mode='pixel' and crop_mode='box'"
        )
