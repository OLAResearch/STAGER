"""Regression tests for centralized action utilities."""

from __future__ import annotations

from stager.llm.protocol import BoundingBoxAction
from stager.agent.actions import (
    crop_action_from_region,
    format_crop_action,
    region_from_crop_action,
)
from stager.slides.primitives import Region, Size
from stager.slides.validators import GeometryValidator


def test_format_crop_action_pixel_box_matches_history_text() -> None:
    action = BoundingBoxAction(x=1, y=2, width=3, height=4)
    assert (
        format_crop_action(action, coord_mode="pixel", crop_mode="box")
        == "crop(x=1, y=2, width=3, height=4)"
    )


def test_format_crop_action_center_ratio_fixed_fov_uses_ratio_center_and_fov() -> None:
    action = BoundingBoxAction(center_x_ratio=0.5, center_y_ratio=0.25, fov_size=30)
    assert (
        format_crop_action(action, coord_mode="center_ratio", crop_mode="fixed_fov")
        == "crop(center_x_ratio=0.5, center_y_ratio=0.25, fov_size=30)"
    )


def test_format_crop_action_includes_discrete_spatial_intent() -> None:
    action = BoundingBoxAction(
        center_x_ratio=0.72,
        center_y_ratio=0.26,
        width=2048,
        height=2048,
        direction="up_right",
        zoom="in",
    )
    assert format_crop_action(
        action,
        coord_mode="center_ratio",
        crop_mode="flex_pixel",
    ) == (
        "crop(direction=up_right, zoom=in, center_x_ratio=0.72, "
        "center_y_ratio=0.26, width=2048, height=2048)"
    )


def test_region_from_center_ratio_fixed_fov_is_square_and_shifted_inside_bounds() -> None:
    action = BoundingBoxAction(center_x_ratio=0.99, center_y_ratio=0.99, fov_size=30)
    region = region_from_crop_action(
        action,
        coord_mode="center_ratio",
        crop_mode="fixed_fov",
        slide_bounds=Size(width=100, height=80),
        validator=GeometryValidator(),
    )
    assert region.x == 70
    assert region.y == 50
    assert region.width == 30
    assert region.height == 30


def test_region_from_center_ratio_flex_pixel_matches_existing_semantics() -> None:
    action = BoundingBoxAction(
        center_x_ratio=0.5,
        center_y_ratio=0.5,
        width=20,
        height=10,
    )
    region = region_from_crop_action(
        action,
        coord_mode="center_ratio",
        crop_mode="flex_pixel",
        slide_bounds=Size(width=100, height=80),
        validator=GeometryValidator(),
    )
    assert region.x == 40
    assert region.y == 35
    assert region.width == 20
    assert region.height == 10


def test_region_round_trips_through_center_ratio_flex_pixel_action() -> None:
    bounds = Size(width=1000, height=800)
    expected = Region(x=300, y=400, width=60, height=70)

    action = crop_action_from_region(
        expected,
        coord_mode="center_ratio",
        crop_mode="flex_pixel",
        slide_bounds=bounds,
    )

    assert action.center_x_ratio == 0.33
    assert action.center_y_ratio == 0.54375
    assert action.x is None and action.y is None
    assert "None" not in format_crop_action(
        action,
        coord_mode="center_ratio",
        crop_mode="flex_pixel",
    )
    assert region_from_crop_action(
        action,
        coord_mode="center_ratio",
        crop_mode="flex_pixel",
        slide_bounds=bounds,
        validator=GeometryValidator(),
    ) == expected
