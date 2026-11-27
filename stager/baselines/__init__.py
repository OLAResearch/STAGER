"""Non-navigation visual baselines."""

from stager.baselines.image_answer import (
    BaselineRequest,
    encode_image_to_base64,
    make_patch_collage,
    run_baseline_answer,
)

__all__ = [
    "BaselineRequest",
    "encode_image_to_base64",
    "make_patch_collage",
    "run_baseline_answer",
]
