"""PathAgent/CLAM-compatible tissue segmentation and patch coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image

from stager.slides.primitives import Region
from stager.slides.types import WSIMetadata

CLAM_SEGMENTATION_DOWNSAMPLE = 64.0
CLAM_SATURATION_THRESHOLD = 8
CLAM_MEDIAN_BLUR_SIZE = 7
CLAM_CLOSE_SIZE = 4
CLAM_TISSUE_AREA_THRESHOLD = 16
CLAM_HOLE_AREA_THRESHOLD = 4
CLAM_MAX_HOLES = 8
CLAM_USE_PADDING = True
CLAM_COORDINATE_METHOD = "pathagent_clam_tcga_four_point_padding_v1"


class ClamCoordinateReader(Protocol):
    """Reader operations required by CLAM coordinate generation."""

    def get_best_level_for_downsample(self, downsample: float) -> int: ...

    def read_region(
        self,
        location: tuple[int, int],
        level: int,
        size: tuple[int, int],
    ) -> Image.Image: ...


@dataclass(frozen=True)
class ClamCoordinateResult:
    """Level-0 patch regions and segmentation provenance."""

    regions: tuple[Region, ...]
    segmentation_level: int
    segmentation_downsample: tuple[float, float]


def generate_clam_patch_regions(
    reader: ClamCoordinateReader,
    metadata: WSIMetadata,
    *,
    patch_size: int,
    stride: int,
) -> ClamCoordinateResult:
    """Reproduce PathAgent's CLAM tcga.csv + easy four-point coordinates."""
    if patch_size <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive")

    level = reader.get_best_level_for_downsample(CLAM_SEGMENTATION_DOWNSAMPLE)
    level_width, level_height = metadata.level_dimensions[level]
    level_image = reader.read_region(
        (0, 0),
        level=level,
        size=(level_width, level_height),
    ).convert("RGB")
    scale = (
        metadata.width / float(level_width),
        metadata.height / float(level_height),
    )
    contours, holes = _segment_tissue_contours(level_image, scale)
    regions = _regions_from_contours(
        contours,
        holes,
        patch_size=patch_size,
        stride=stride,
    )
    return ClamCoordinateResult(
        regions=tuple(regions),
        segmentation_level=level,
        segmentation_downsample=scale,
    )


def _segment_tissue_contours(
    image: Image.Image,
    scale: tuple[float, float],
) -> tuple[list[npt.NDArray[np.int32]], list[list[npt.NDArray[np.int32]]]]:
    """Match CLAM segmentTissue using the PathAgent tcga.csv preset."""
    rgb = np.asarray(image.convert("RGB"))
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    blurred = cv2.medianBlur(saturation, CLAM_MEDIAN_BLUR_SIZE)
    _, mask = cv2.threshold(
        blurred,
        CLAM_SATURATION_THRESHOLD,
        255,
        cv2.THRESH_BINARY,
    )
    kernel = np.ones((CLAM_CLOSE_SIZE, CLAM_CLOSE_SIZE), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    raw_contours, raw_hierarchy = cv2.findContours(
        mask,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_NONE,
    )
    if raw_hierarchy is None or not raw_contours:
        return [], []

    hierarchy = np.squeeze(raw_hierarchy, axis=0)[:, 2:]
    scaled_reference_area = int(512**2 / (scale[0] * scale[1]))
    tissue_area_threshold = CLAM_TISSUE_AREA_THRESHOLD * scaled_reference_area
    hole_area_threshold = CLAM_HOLE_AREA_THRESHOLD * scaled_reference_area

    selected_contours: list[npt.NDArray[np.int32]] = []
    selected_holes: list[list[npt.NDArray[np.int32]]] = []
    for contour_index in np.flatnonzero(hierarchy[:, 1] == -1):
        contour = raw_contours[int(contour_index)]
        hole_indices = np.flatnonzero(hierarchy[:, 1] == contour_index)
        contour_area = cv2.contourArea(contour) - sum(
            cv2.contourArea(raw_contours[int(index)]) for index in hole_indices
        )
        if contour_area <= tissue_area_threshold:
            continue
        contour_holes = sorted(
            (raw_contours[int(index)] for index in hole_indices),
            key=cv2.contourArea,
            reverse=True,
        )[:CLAM_MAX_HOLES]
        selected_contours.append(contour)
        selected_holes.append(
            [
                hole
                for hole in contour_holes
                if cv2.contourArea(hole) > hole_area_threshold
            ]
        )

    scale_array = np.asarray(scale, dtype=np.float64)
    contours_level0 = [
        np.asarray(contour * scale_array, dtype=np.int32)
        for contour in selected_contours
    ]
    holes_level0 = [
        [np.asarray(hole * scale_array, dtype=np.int32) for hole in contour_holes]
        for contour_holes in selected_holes
    ]
    return contours_level0, holes_level0


def _regions_from_contours(
    contours: list[npt.NDArray[np.int32]],
    holes: list[list[npt.NDArray[np.int32]]],
    *,
    patch_size: int,
    stride: int,
) -> list[Region]:
    """Match CLAM process_contour with four_pt and use_padding=True."""
    regions: list[Region] = []
    shift = patch_size // 4
    half = patch_size // 2
    for contour, contour_holes in zip(contours, holes, strict=True):
        start_x, start_y, width, height = cv2.boundingRect(contour)
        stop_x = start_x + width
        stop_y = start_y + height
        for x in range(start_x, stop_x, stride):
            for y in range(start_y, stop_y, stride):
                center_x = x + half
                center_y = y + half
                points = (
                    (center_x - shift, center_y - shift),
                    (center_x + shift, center_y + shift),
                    (center_x + shift, center_y - shift),
                    (center_x - shift, center_y + shift),
                )
                if not any(
                    cv2.pointPolygonTest(contour, point, False) >= 0
                    for point in points
                ):
                    continue
                if any(
                    cv2.pointPolygonTest(
                        hole,
                        (float(center_x), float(center_y)),
                        False,
                    )
                    > 0
                    for hole in contour_holes
                ):
                    continue
                regions.append(
                    Region(x=x, y=y, width=patch_size, height=patch_size)
                )
    return regions
