"""Slide I/O, geometry, overlays, and crop utilities for STAGER."""

from stager.slides.crop_engine import CropEngine, CroppedImage
from stager.slides.exceptions import WSIError, WSIOpenError, WSIReadError
from stager.slides.level_selector import (
    LevelSelectorProtocol,
    PyramidLevelSelector,
    SelectedLevel,
)
from stager.slides.overlay import AxisGuideGenerator, OverlayService, OverlayStyle
from stager.slides.primitives import Point, Region, Size
from stager.slides.reader import SUPPORTED_EXTENSIONS, WSIReader
from stager.slides.transforms import (
    level0_to_level,
    level_to_level0,
    point_level0_to_level,
    point_level_to_level0,
    region_level0_to_level,
    region_level_to_level0,
    size_at_level,
    size_level0_to_level,
    size_level_to_level0,
    size_to_level0,
)
from stager.slides.types import WSIMetadata, WSIReaderProtocol
from stager.slides.validators import GeometryValidator, ValidationError

__all__ = [
    "AxisGuideGenerator",
    "CropEngine",
    "CroppedImage",
    "GeometryValidator",
    "LevelSelectorProtocol",
    "OverlayService",
    "OverlayStyle",
    "Point",
    "PyramidLevelSelector",
    "Region",
    "SUPPORTED_EXTENSIONS",
    "SelectedLevel",
    "Size",
    "ValidationError",
    "WSIError",
    "WSIMetadata",
    "WSIOpenError",
    "WSIReadError",
    "WSIReader",
    "WSIReaderProtocol",
    "level0_to_level",
    "level_to_level0",
    "point_level0_to_level",
    "point_level_to_level0",
    "region_level0_to_level",
    "region_level_to_level0",
    "size_at_level",
    "size_level0_to_level",
    "size_level_to_level0",
    "size_to_level0",
]
