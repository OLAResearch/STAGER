"""Render ranked retrieval boxes on a copy of a STAGER thumbnail."""

from __future__ import annotations

from typing import Literal

from PIL import Image, ImageDraw, ImageFont

from stager.retrieval.prior import RetrievalProposal
from stager.slides.types import WSIMetadata

NO_UNSELECTED_CANDIDATES = "No unselected candidate locations remain."


def candidate_center_ratios(
    proposal: RetrievalProposal,
    metadata: WSIMetadata,
) -> tuple[float, float]:
    """Return a proposal center in the valid crop-action ratio range.

    CLAM ``use_padding=True`` permits fixed-size patches to extend beyond a
    slide edge. Their raw bbox centers can therefore exceed the slide bounds,
    while ``crop()`` requires normalized centers in ``[0, 1]``.
    """
    region = proposal.region
    center_x_ratio = (region.x + region.width / 2) / metadata.width
    center_y_ratio = (region.y + region.height / 2) / metadata.height
    return (
        max(0.0, min(1.0, center_x_ratio)),
        max(0.0, min(1.0, center_y_ratio)),
    )


def format_candidate_anchors(
    proposals: list[RetrievalProposal],
    metadata: WSIMetadata,
    *,
    label_prefix: str | None = "R",
) -> str:
    """Format proposal centers in crop-compatible normalized coordinates."""
    if label_prefix not in {"R", "P", None}:
        raise ValueError("label_prefix must be R, P, or None")
    anchors = []
    for proposal in proposals:
        center_x_ratio, center_y_ratio = candidate_center_ratios(
            proposal, metadata
        )
        if label_prefix is None:
            anchors.append(
                f"({center_x_ratio:.3f}, {center_y_ratio:.3f})"
            )
        else:
            label = f"{label_prefix}{proposal.rank:02d}"
            anchors.append(
                f"{label}=({center_x_ratio:.3f},{center_y_ratio:.3f})"
            )
    return ", ".join(anchors)


class RetrievalOverlayRenderer:
    """Draw ranked cyan boxes or center-point markers."""

    def __init__(
        self,
        *,
        color: tuple[int, int, int] = (0, 255, 255),
        line_width: int = 3,
        dash_length: int = 9,
        gap_length: int = 6,
        annotation_style: Literal["box", "point"] = "box",
        point_radius: int = 4,
        point_line_width: int = 1,
    ) -> None:
        if (
            line_width <= 0
            or dash_length <= 0
            or gap_length <= 0
            or point_radius <= 0
            or point_line_width <= 0
        ):
            raise ValueError("retrieval overlay dimensions must be positive")
        if annotation_style not in {"box", "point"}:
            raise ValueError("annotation_style must be box or point")
        self.color = color
        self.line_width = line_width
        self.dash_length = dash_length
        self.gap_length = gap_length
        self.annotation_style = annotation_style
        self.point_radius = point_radius
        self.point_line_width = point_line_width

    def render(
        self,
        clean_thumbnail: Image.Image,
        metadata: WSIMetadata,
        proposals: list[RetrievalProposal],
    ) -> Image.Image:
        image = clean_thumbnail.convert("RGB").copy()
        draw = ImageDraw.Draw(image)
        scale_x = image.width / metadata.width
        scale_y = image.height / metadata.height
        font = ImageFont.load_default()

        for proposal in proposals:
            region = proposal.region
            if self.annotation_style == "point":
                center_x = max(
                    0,
                    min(
                        image.width - 1,
                        round((region.x + region.width / 2) * scale_x),
                    ),
                )
                center_y = max(
                    0,
                    min(
                        image.height - 1,
                        round((region.y + region.height / 2) * scale_y),
                    ),
                )
                self._draw_point_marker(draw, (center_x, center_y))
                continue
            else:
                left = max(0, min(image.width - 1, round(region.x * scale_x)))
                top = max(0, min(image.height - 1, round(region.y * scale_y)))
                right = max(
                    left,
                    min(
                        image.width - 1,
                        round((region.x + region.width) * scale_x),
                    ),
                )
                bottom = max(
                    top,
                    min(
                        image.height - 1,
                        round((region.y + region.height) * scale_y),
                    ),
                )
                self._draw_dashed_rectangle(draw, (left, top, right, bottom))
                label = f"R{proposal.rank:02d}"
                label_position = (left, top)

            label_box = draw.textbbox(
                label_position, label, font=font, stroke_width=1
            )
            draw.rectangle(label_box, fill=(0, 0, 0))
            draw.text(
                label_position,
                label,
                fill=self.color,
                font=font,
                stroke_width=1,
                stroke_fill=(0, 0, 0),
            )
        return image

    def _draw_point_marker(
        self, draw: ImageDraw.ImageDraw, center: tuple[int, int]
    ) -> None:
        center_x, center_y = center
        radius = self.point_radius
        draw.ellipse(
            (
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            ),
            outline=self.color,
            width=self.point_line_width,
        )
        draw.line(
            (center_x - radius, center_y, center_x + radius, center_y),
            fill=self.color,
            width=self.point_line_width,
        )
        draw.line(
            (center_x, center_y - radius, center_x, center_y + radius),
            fill=self.color,
            width=self.point_line_width,
        )

    def _draw_dashed_rectangle(
        self,
        draw: ImageDraw.ImageDraw,
        box: tuple[int, int, int, int],
    ) -> None:
        left, top, right, bottom = box
        self._draw_dashed_line(draw, (left, top), (right, top))
        self._draw_dashed_line(draw, (right, top), (right, bottom))
        self._draw_dashed_line(draw, (right, bottom), (left, bottom))
        self._draw_dashed_line(draw, (left, bottom), (left, top))

    def _draw_dashed_line(
        self,
        draw: ImageDraw.ImageDraw,
        start: tuple[int, int],
        end: tuple[int, int],
    ) -> None:
        x1, y1 = start
        x2, y2 = end
        length = abs(x2 - x1) + abs(y2 - y1)
        if length == 0:
            return
        step = self.dash_length + self.gap_length
        for offset in range(0, length + 1, step):
            dash_end = min(offset + self.dash_length, length)
            start_ratio = offset / length
            end_ratio = dash_end / length
            segment_start = (
                round(x1 + (x2 - x1) * start_ratio),
                round(y1 + (y2 - y1) * start_ratio),
            )
            segment_end = (
                round(x1 + (x2 - x1) * end_ratio),
                round(y1 + (y2 - y1) * end_ratio),
            )
            draw.line(
                (segment_start, segment_end),
                fill=self.color,
                width=self.line_width,
            )
