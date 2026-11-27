"""Trajectory models for STAGER navigation.

Data models for tracking the agent's navigation history. These models
provide serializable representations of the navigation session for
visualization, analysis, and debugging.

Per Spec-08:
- Turn stores a single step's observation, reasoning, and action
- Trajectory stores the full navigation history
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from stager.slides.primitives import Region
from stager.llm.protocol import StepResponse


class RecoveryCandidate(BaseModel):
    """One PLIP candidate considered by problem-crop recovery."""

    index: int = Field(..., ge=1)
    rank: int = Field(..., ge=1)
    score: float
    region: Region


class ProblemCropRecovery(BaseModel):
    """Audit record for one problem-crop recovery attempt."""

    trigger_reasons: list[
        Literal["repeat_crop", "degenerate_crop", "consecutive_empty"]
    ] = Field(..., min_length=1)
    status: Literal["answer", "advice", "crop", "failed"]
    answer: str | None = None
    evidence_need: str | None = None
    assessment_reasoning: str | None = None
    selection_reasoning: str | None = None
    candidates: list[RecoveryCandidate] = Field(default_factory=list)
    selected_candidate: int | None = Field(default=None, ge=1)
    error: str | None = None


class Turn(BaseModel):
    """A single navigation turn in the agent's trajectory.

    Represents one step of the navigation process including the image
    observed, the model's reasoning, and the action taken.

    Attributes:
        step_index: Zero-indexed step number in the trajectory.
        image_base64: Base64-encoded image observed at this step.
        response: The model's reasoning and action for this step.
        region: The region that was cropped to produce this view
            (None for initial thumbnail).
    """

    step_index: int = Field(..., ge=0, description="Zero-indexed step number")
    image_base64: str = Field(..., description="Base64-encoded image")
    response: StepResponse = Field(..., description="Model's reasoning and action")
    region: Region | None = Field(
        default=None,
        description="Region that was cropped (None for thumbnail)",
    )
    conch_scores: list[float] | None = Field(
        default=None,
        description=(
            "CONCH similarity scores aligned to ConchAction.hypotheses "
            "(paper ablation feature)."
        ),
    )
    read_level: int | None = Field(
        default=None,
        ge=0,
        description="WSI pyramid level read to produce this crop observation.",
    )
    read_downsample: float | None = Field(
        default=None,
        gt=0.0,
        description="Downsample factor for read_level relative to level 0.",
    )
    read_mpp_x: float | None = Field(
        default=None,
        gt=0.0,
        description="Microns per pixel in X at read_level, if known.",
    )
    read_mpp_y: float | None = Field(
        default=None,
        gt=0.0,
        description="Microns per pixel in Y at read_level, if known.",
    )
    output_scale_factor: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Ratio of final encoded image dimensions to the raw read dimensions."
        ),
    )
    proposed_response: StepResponse | None = Field(
        default=None,
        description=(
            "Original model response before experimental Reflection review, "
            "when Reflection is enabled."
        ),
    )
    reflection_response: StepResponse | None = Field(
        default=None,
        description=(
            "Reflection-reviewed response that was executed, when Reflection "
            "is enabled."
        ),
    )
    reflection_decision: str | None = Field(
        default=None,
        description=(
            "Parsed Reflection decision label: keep_action, revise_action, "
            "or reject_answer_continue_search."
        ),
    )
    turn_source: Literal["problem_crop_recovery"] | None = Field(
        default=None,
        description="Marks an out-of-band correction-agent turn.",
        exclude_if=lambda value: value is None,
    )
    problem_crop_recovery: ProblemCropRecovery | None = Field(
        default=None,
        description="Problem-crop detection and recovery audit data.",
        exclude_if=lambda value: value is None,
    )


class Trajectory(BaseModel):
    """Complete navigation trajectory for a WSI analysis session.

    Stores the full history of observations, reasoning, and actions
    taken by the agent. Can be serialized to JSON for visualization
    and analysis.

    Attributes:
        wsi_path: Path to the Whole Slide Image being analyzed.
        question: The diagnostic question being answered.
        turns: List of navigation turns in chronological order.
        final_answer: The agent's final answer (if completed).
    """

    wsi_path: str = Field(..., description="Path to the WSI file")
    question: str = Field(..., description="Diagnostic question")
    retrieval_question: str | None = Field(
        default=None,
        description="Question stem without answer options used for retrieval",
        exclude_if=lambda value: value is None,
    )
    turns: list[Turn] = Field(default_factory=list, description="Navigation turns")
    final_answer: str | None = Field(
        default=None,
        description="Final answer (if completed)",
    )
    slide_width: int | None = Field(
        default=None, description="Width of the WSI level 0"
    )
    slide_height: int | None = Field(
        default=None, description="Height of the WSI level 0"
    )
    level_dimensions: tuple[tuple[int, int], ...] | None = Field(
        default=None,
        description="WSI pyramid dimensions for each level.",
    )
    level_downsamples: tuple[float, ...] | None = Field(
        default=None,
        description="WSI pyramid downsample factor for each level.",
    )
    level_mpp_x: tuple[float | None, ...] | None = Field(
        default=None,
        description="Microns per pixel in X for each pyramid level, if known.",
    )
    level_mpp_y: tuple[float | None, ...] | None = Field(
        default=None,
        description="Microns per pixel in Y for each pyramid level, if known.",
    )
    mpp_x: float | None = Field(
        default=None,
        description="Level-0 microns per pixel in X, if known.",
    )
    mpp_y: float | None = Field(
        default=None,
        description="Level-0 microns per pixel in Y, if known.",
    )
    thumbnail_base64: str | None = Field(
        default=None, description="Initial WSI thumbnail"
    )
