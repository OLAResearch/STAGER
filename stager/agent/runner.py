"""Core navigation loop for STAGER.

This module implements the main STAGERAgent class that orchestrates
autonomous WSI exploration per Algorithm 1 in the GIANT paper.

The agent:
1. Opens a WSI and generates a thumbnail with axis guides
2. Iteratively crops regions based on LLM decisions
3. Handles errors with retry logic
4. Enforces step limits and budget constraints
5. Returns structured results with full trajectory

STAGERAgent coordinates WSIReader, CropEngine, LLMProvider,
and ContextManager to autonomously explore a slide and answer a question.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image
from pydantic import BaseModel, Field

from stager.agent.actions import (
    format_crop_action,
    region_from_crop_action,
)
from stager.agent.actions import validate_navigation_modes
from stager.agent.context import ContextManager
from stager.agent.trajectory import Trajectory
from stager.config import settings
from stager.retrieval.overlay import (
    NO_UNSELECTED_CANDIDATES,
    RetrievalOverlayRenderer,
    candidate_center_ratios,
    format_candidate_anchors,
)
from stager.retrieval.query import (
    build_evidence_retrieval_query,
    build_retrieval_query,
)
from stager.slides.crop_engine import CropEngine
from stager.slides.overlay import AxisGuideGenerator, OverlayService, OverlayStyle
from stager.slides.primitives import Region, Size
from stager.slides.validators import GeometryValidator, ValidationError
from stager.llm.protocol import (
    BoundingBoxAction,
    ConchAction,
    FinalAnswerAction,
    LLMError,
    LLMParseError,
    LLMProvider,
    LLMResponse,
    Message,
    MessageContent,
    RetrieveAction,
    StepResponse,
    TokenUsage,
)
from stager.prompts.templates import SYSTEM_PROMPT_REASONING_ONLY_FIXED_EVIDENCE
from stager.utils.logging import get_logger
from stager.slides.reader import WSIReader
from stager.slides.types import WSIMetadata

if TYPE_CHECKING:
    from stager.retrieval.prior import (
        RetrievalPriorProtocol,
        RetrievalProposal,
        RetrievalSessionProtocol,
    )

logger = get_logger(__name__)


# =============================================================================
# Error Templates
# =============================================================================

ERROR_FEEDBACK_TEMPLATE = """
Error: Your crop coordinates were invalid.
Requested region: x={x}, y={y}, width={width}, height={height}
Image bounds: width={max_width}, height={max_height}

Issues:
{issues}

Re-examine the axis guides on the thumbnail and provide valid Level-0 coordinates.
Your coordinates must satisfy:
- 0 <= x < {max_width}
- 0 <= y < {max_height}
- x + width <= {max_width}
- y + height <= {max_height}
"""

FORCE_ANSWER_TEMPLATE = """
You have reached the maximum number of navigation steps ({max_steps}).
Based on all the regions you have examined, you MUST now provide your final answer.

Review your observations:
{observation_summary}

Question: {question}

Provide your best answer using the `answer` action.
"""

EARLY_ANSWER_FEEDBACK_TEMPLATE = """
You attempted to answer at step {step} of {max_steps}, but answering early is
not allowed.
You MUST continue navigating and only answer on the FINAL step.

Return a StepResponse with action_type='crop' (or 'conch' if enabled).
Do NOT use action_type='answer' until step {max_steps}.
"""

# =============================================================================
# Result Models
# =============================================================================


class RunResult(BaseModel):
    """Result of a STAGERAgent navigation run.

    Attributes:
        answer: Final answer text, or a recoverable raw model output when a
            terminal parse failure occurs.
        trajectory: Full navigation trajectory with all turns.
        total_tokens: Total tokens used across all LLM calls.
        total_cost: Total cost in USD across all LLM calls.
        success: Whether the run completed successfully with an answer.
        error_message: Description of failure if success=False.
    """

    answer: str = Field(
        default="", description="Final answer or recoverable raw output"
    )
    trajectory: Trajectory = Field(..., description="Full navigation trajectory")
    total_tokens: int = Field(default=0, ge=0, description="Total tokens used")
    total_cost: float = Field(default=0.0, ge=0.0, description="Total cost in USD")
    success: bool = Field(default=False, description="Whether run succeeded")
    error_message: str | None = Field(default=None, description="Error description")


@dataclass(frozen=True)
class _StepDecision:
    run_result: RunResult | None = None
    forced_summary: str | None = None
    break_to_force_answer: bool = False


# =============================================================================
# Agent Configuration
# =============================================================================


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for STAGERAgent behavior.

    Attributes:
        max_steps: Maximum navigation steps (T in Algorithm 1).
        max_retries: Maximum consecutive errors before termination.
        budget_usd: Optional cost limit (force answer if exceeded).
        thumbnail_size: Size for initial thumbnail generation.
        force_answer_retries: Retries for forcing answer at max steps.
        strict_font_check: If True, fail if axis label fonts are missing.
        system_prompt: Optional system prompt override (reproducibility).
        enforce_fixed_iterations: If True, reject early answers before the final step.
        coord_mode: Crop coordinate mode ("pixel" baseline, "ratio",
            "center_pixel", or "center_ratio").
        crop_mode: Crop shape mode ("box" baseline, "fixed_fov", or "flex_pixel").
        history_mode: Image history mode ("full" baseline or "partial_history").
        retrieval_prior: Optional dynamic retrieval provider. Disabled by default.
        retrieval_annotation_style: Retrieval presentation/query style.
        fixed_evidence_k: If set, retrieve one question-only ranking and execute
            its first K patches in order, ignoring per-step evidence requests.
    """

    max_steps: int = field(default_factory=lambda: settings.MAX_ITERATIONS)
    max_retries: int = 3
    budget_usd: float | None = None
    thumbnail_size: int = field(default_factory=lambda: settings.THUMBNAIL_SIZE)
    force_answer_retries: int = 3
    strict_font_check: bool = False
    system_prompt: str | None = None
    enforce_fixed_iterations: bool = False
    coord_mode: str = "pixel"
    crop_mode: str = "box"
    history_mode: str = "full"
    retrieval_prior: RetrievalPriorProtocol | None = None
    reasoning_only: bool = False
    fixed_evidence_k: int | None = None
    retrieval_annotation_style: str = "box"
    retrieval_filter_selected_candidates: bool = False
    retrieval_candidate_limit: int | None = None
    retrieval_candidate_preview_count: int = 0
    retrieval_candidate_preview_target_size: int = 512

    def __post_init__(self) -> None:
        if self.reasoning_only and self.retrieval_prior is None:
            raise ValueError("reasoning_only requires retrieval_prior")
        if self.fixed_evidence_k is not None:
            if not self.reasoning_only:
                raise ValueError("fixed_evidence_k requires reasoning_only")
            if self.fixed_evidence_k <= 0:
                raise ValueError("fixed_evidence_k must be positive")
            expected_steps = self.fixed_evidence_k + 1
            if self.max_steps != expected_steps:
                raise ValueError(
                    f"fixed-evidence runs require max_steps={expected_steps}"
                )
        if self.budget_usd is not None and self.budget_usd < 0.0:
            raise ValueError("budget_usd must be non-negative")
        if self.retrieval_annotation_style not in {
            "box",
            "point",
            "no_annotation",
            "evidence_need",
            "evidence_need_discrete",
        }:
            raise ValueError(
                "retrieval_annotation_style must be box, point, "
                "no_annotation, evidence_need, or evidence_need_discrete"
            )
        if self.retrieval_annotation_style in {
            "no_annotation",
            "evidence_need",
            "evidence_need_discrete",
        } and (
            self.coord_mode != "center_ratio"
            or self.crop_mode != "flex_pixel"
        ):
            raise ValueError(
                "retrieval without annotations requires center_ratio + flex_pixel"
            )
        if (
            self.retrieval_candidate_limit is not None
            and self.retrieval_candidate_limit <= 0
        ):
            raise ValueError("retrieval_candidate_limit must be positive")
        if self.retrieval_candidate_preview_count < 0:
            raise ValueError("retrieval_candidate_preview_count must be non-negative")
        if (
            self.retrieval_candidate_preview_count > 0
            and self.retrieval_prior is None
        ):
            raise ValueError(
                "retrieval_candidate_preview_count requires retrieval_prior"
            )
        if self.retrieval_candidate_preview_target_size <= 0:
            raise ValueError(
                "retrieval_candidate_preview_target_size must be positive"
            )
        validate_navigation_modes(
            coord_mode=self.coord_mode,
            crop_mode=self.crop_mode,
            history_mode=self.history_mode,
        )


# =============================================================================
# STAGER agent
# =============================================================================


@dataclass
class STAGERAgent:
    """STAGER agent for autonomous WSI navigation.

    Orchestrates the navigation loop defined in Algorithm 1:
    1. Generate thumbnail with axis guides
    2. Iteratively request crop regions from LLM
    3. Execute crops and record trajectory
    4. Handle errors with retry/recovery
    5. Force final answer at step limit

    Usage:
        provider = OpenAIProvider()
        agent = STAGERAgent(
            wsi_path="/path/to/slide.svs",
            question="Is this malignant?",
            llm_provider=provider,
        )
        result = await agent.run()
    """

    wsi_path: str | Path
    question: str
    llm_provider: LLMProvider
    config: AgentConfig = field(default_factory=AgentConfig)
    retrieval_question: str | None = None

    # Internal state
    _context: ContextManager = field(init=False, repr=False)
    _reader: WSIReader = field(init=False, repr=False)
    _crop_engine: CropEngine = field(init=False, repr=False)
    _validator: GeometryValidator = field(init=False, repr=False)
    _overlay_service: OverlayService = field(init=False, repr=False)
    _thumbnail_base64: str = field(init=False, repr=False)
    _clean_thumbnail_image: Image.Image = field(init=False, repr=False)
    _retrieval_thumbnail_base64: str | None = field(
        init=False, default=None, repr=False
    )
    _retrieval_candidate_anchors: str | None = field(
        init=False, default=None, repr=False
    )
    _retrieval_candidate_previews: list[tuple[str, str]] = field(
        init=False, default_factory=list, repr=False
    )
    _retrieval_candidate_preview_cache: dict[
        tuple[int, int, int, int], str
    ] = field(init=False, default_factory=dict, repr=False)
    _retrieval_session: RetrievalSessionProtocol | None = field(
        init=False, default=None, repr=False
    )
    _fixed_evidence_proposals: tuple[RetrievalProposal, ...] = field(
        init=False, default=(), repr=False
    )
    _retrieval_overlay: RetrievalOverlayRenderer | None = field(
        init=False, default=None, repr=False
    )
    _selected_retrieval_candidate_centers: set[tuple[str, str]] = field(
        init=False, default_factory=set, repr=False
    )
    _slide_bounds: Size = field(init=False, repr=False)
    _slide_metadata: WSIMetadata = field(init=False, repr=False)
    _total_tokens: int = field(init=False, default=0, repr=False)
    _total_cost: float = field(init=False, default=0.0, repr=False)
    _consecutive_errors: int = field(init=False, default=0, repr=False)
    _fatal_error_answer: str | None = field(init=False, default=None, repr=False)

    async def run(self) -> RunResult:
        """Execute the full navigation loop.

        This is the main entry point for the agent. It:
        1. Opens the WSI and creates the context manager
        2. Generates a thumbnail with axis guides (Turn 0)
        3. Loops through navigation steps
        4. Forces final answer at max steps
        5. Returns structured result

        Returns:
            RunResult with answer, trajectory, and metadata.

        Note:
            The WSI is opened and closed within this method.
            All errors are caught and returned in the result.
        """
        wsi_path_str = str(self.wsi_path)

        # Initialize components
        self._validator = GeometryValidator()
        overlay_style = OverlayStyle(strict_font_check=self.config.strict_font_check)
        self._overlay_service = OverlayService(
            generator=AxisGuideGenerator(style=overlay_style)
        )
        self._total_tokens = 0
        self._total_cost = 0.0
        self._consecutive_errors = 0
        self._fatal_error_answer = None
        self._retrieval_overlay = (
            None
            if self.config.reasoning_only
            or self.config.retrieval_annotation_style
            in {"no_annotation", "evidence_need", "evidence_need_discrete"}
            else RetrievalOverlayRenderer(
                annotation_style=self.config.retrieval_annotation_style
            )
        )
        self._retrieval_session = None
        self._fixed_evidence_proposals = ()
        self._retrieval_thumbnail_base64 = None
        self._retrieval_candidate_anchors = None
        self._retrieval_candidate_previews = []
        self._retrieval_candidate_preview_cache = {}
        self._selected_retrieval_candidate_centers = set()

        try:
            with WSIReader(wsi_path_str) as reader:
                self._reader = reader
                self._crop_engine = CropEngine(reader)

                # Get slide bounds for validation
                metadata = reader.get_metadata()
                self._slide_metadata = metadata
                self._slide_bounds = Size(width=metadata.width, height=metadata.height)

                # Initialize context manager
                provider_name = self._infer_provider_name()
                system_prompt = self.config.system_prompt
                if (
                    system_prompt is None
                    and self.config.fixed_evidence_k is not None
                ):
                    system_prompt = SYSTEM_PROMPT_REASONING_ONLY_FIXED_EVIDENCE
                elif system_prompt is None and not self.config.reasoning_only:
                    system_prompt = settings.get_giant_system_prompt(
                        provider=provider_name
                    )
                self._context = ContextManager(
                    wsi_path=wsi_path_str,
                    question=self.question,
                    max_steps=self.config.max_steps,
                    max_history_images=(
                        1 if self.config.history_mode == "partial_history" else None
                    ),
                    system_prompt=system_prompt,
                    enforce_fixed_iterations=self.config.enforce_fixed_iterations,
                    coord_mode=self.config.coord_mode,
                    crop_mode=self.config.crop_mode,
                    enable_retrieval_guidance=(
                        self.config.retrieval_prior is not None
                        and not self.config.reasoning_only
                    ),
                    retrieval_guidance_style=self.config.retrieval_annotation_style,
                    retrieval_encoder_name=getattr(
                        self.config.retrieval_prior, "encoder_name", "plip"
                    ),
                    include_retrieval_thumbnail=(
                        self.config.retrieval_annotation_style
                        not in {"no_annotation", "evidence_need", "evidence_need_discrete"}
                    ),
                    include_retrieval_candidate_previews=(
                        self.config.retrieval_candidate_preview_count > 0
                    ),
                    retrieval_question=(
                        self._retrieval_question_text()
                        if self._uses_evidence_need()
                        else None
                    ),
                    reasoning_only=self.config.reasoning_only,
                )

                # Step 0: Generate thumbnail with axis guides
                self._clean_thumbnail_image = self._generate_thumbnail_image(reader)
                self._thumbnail_base64 = self._encode_image_base64(
                    self._clean_thumbnail_image
                )
                self._initialize_retrieval(
                    wsi_path=wsi_path_str,
                    metadata=metadata,
                )
                # Populate visualization metadata
                self._context.trajectory.slide_width = self._slide_bounds.width
                self._context.trajectory.slide_height = self._slide_bounds.height
                self._context.trajectory.level_dimensions = metadata.level_dimensions
                self._context.trajectory.level_downsamples = metadata.level_downsamples
                self._context.trajectory.level_mpp_x = self._build_level_mpp(
                    metadata.mpp_x,
                    metadata.level_downsamples,
                )
                self._context.trajectory.level_mpp_y = self._build_level_mpp(
                    metadata.mpp_y,
                    metadata.level_downsamples,
                )
                self._context.trajectory.mpp_x = metadata.mpp_x
                self._context.trajectory.mpp_y = metadata.mpp_y
                self._context.trajectory.thumbnail_base64 = self._thumbnail_base64

                # Run navigation loop
                return await self._navigation_loop()

        except Exception as e:
            logger.exception("Agent run failed with exception")
            # Preserve partial trajectory if context was initialized
            trajectory = (
                self._context.trajectory
                if hasattr(self, "_context")
                else Trajectory(wsi_path=wsi_path_str, question=self.question)
            )
            return RunResult(
                answer="",
                trajectory=trajectory,
                total_tokens=self._total_tokens,
                total_cost=self._total_cost,
                success=False,
                error_message=f"Agent failed: {e}",
            )

    def _infer_provider_name(self) -> str | None:

        get_provider_name = getattr(self.llm_provider, "get_provider_name", None)
        if callable(get_provider_name):
            provider_name = get_provider_name()
            if isinstance(provider_name, str):
                return provider_name

        name = type(self.llm_provider).__name__.lower()
        if "openai" in name:
            return "openai"
        if "anthropic" in name:
            return "anthropic"
        if "qwen" in name:
            return "qwen"
        return None

    async def _call_llm_step(
        self, messages: list[Message]
    ) -> tuple[LLMResponse | None, str | None]:
        try:
            response = await self.llm_provider.generate_response(messages)
            self._accumulate_usage(response)
        except (LLMError, LLMParseError) as e:
            logger.warning("LLM call failed: %s", e)
            if isinstance(e, LLMParseError):
                if e.usage is not None:
                    self._accumulate_token_usage(e.usage)
            self._consecutive_errors += 1
            if self._consecutive_errors >= self.config.max_retries:
                if isinstance(e, LLMParseError) and e.raw_output is not None:
                    self._fatal_error_answer = e.raw_output
                return (
                    None,
                    f"Max retries ({self.config.max_retries}) exceeded: {e}",
                )
            return None, None

        self._consecutive_errors = 0
        return response, None

    async def _navigation_loop(self) -> RunResult:
        """Execute the main navigation loop.

        Returns:
            RunResult from completed navigation.
        """
        forced_summary: str | None = None
        final_result: RunResult | None = None

        while self._context.current_step <= self.config.max_steps:
            # Check budget constraint
            if self._is_budget_exceeded():
                break

            # Get messages and make LLM call
            messages = self._get_messages()

            response, fatal_error = await self._call_llm_step(messages)
            if fatal_error is not None:
                final_result = self._build_error_result(
                    fatal_error,
                    answer=self._fatal_error_answer or "",
                )
                break
            if response is None:
                continue

            decision = await self._handle_step_action(response.step_response, messages)
            if decision.forced_summary is not None:
                forced_summary = decision.forced_summary
            if decision.run_result is not None:
                final_result = decision.run_result
                break
            if decision.break_to_force_answer:
                break

        # Force finalization (step limit reached or loop ended).
        if final_result is not None:
            return final_result
        if self._is_budget_exceeded():
            return await self._handle_budget_exceeded()
        return await self._force_final_answer(observation_summary=forced_summary)

    async def _handle_step_action(
        self,
        step_response: StepResponse,
        messages: list[Message],
    ) -> _StepDecision:
        action = step_response.action

        decision: _StepDecision
        if isinstance(action, FinalAnswerAction):
            if self.config.enforce_fixed_iterations and not self._context.is_final_step:
                logger.warning(
                    "Model returned early answer at step %d/%d (fixed-iteration mode)",
                    self._context.current_step,
                    self.config.max_steps,
                )
                decision = await self._handle_early_answer_before_final_step(messages)
            else:
                logger.warning(
                    "Model returned answer at step %d/%d",
                    self._context.current_step,
                    self.config.max_steps,
                )
                decision = _StepDecision(
                    run_result=self._handle_answer(step_response)
                )
        elif isinstance(action, BoundingBoxAction):
            decision = await self._handle_crop_action(
                step_response,
                action,
                messages,
            )
        elif isinstance(action, RetrieveAction):
            decision = await self._handle_retrieve_action(
                step_response,
                action,
            )
        elif isinstance(action, ConchAction):
            if self._context.is_final_step:
                logger.warning(
                    "Model returned conch at final step %d, forcing answer.",
                    self._context.current_step,
                )
                forced_summary = self._build_forced_summary_for_final_step(
                    "invoke CONCH"
                )
                decision = _StepDecision(
                    forced_summary=forced_summary,
                    break_to_force_answer=True,
                )
            else:
                decision = await self._handle_conch_disabled(messages)
        elif self._context.is_final_step:
            decision = _StepDecision(break_to_force_answer=True)
        else:
            decision = _StepDecision()

        return decision

    def _format_crop_action(self, action: BoundingBoxAction) -> str:
        return format_crop_action(
            action,
            coord_mode=self.config.coord_mode,
            crop_mode=self.config.crop_mode,
        )

    def _region_from_crop_action(self, action: BoundingBoxAction) -> Region:
        return region_from_crop_action(
            action,
            coord_mode=self.config.coord_mode,
            crop_mode=self.config.crop_mode,
            slide_bounds=self._slide_bounds,
            validator=self._validator,
        )

    @staticmethod
    def _build_level_mpp(
        level0_mpp: float | None,
        level_downsamples: tuple[float, ...],
    ) -> tuple[float | None, ...]:
        if level0_mpp is None:
            return tuple(None for _ in level_downsamples)
        return tuple(level0_mpp * downsample for downsample in level_downsamples)

    def _get_level_downsample(self, level: int) -> float | None:
        if level < 0 or level >= len(self._slide_metadata.level_downsamples):
            return None
        return self._slide_metadata.level_downsamples[level]

    def _get_level_mpp(
        self,
        *,
        level: int,
        level0_mpp: float | None,
    ) -> float | None:
        downsample = self._get_level_downsample(level)
        if level0_mpp is None or downsample is None:
            return None
        return level0_mpp * downsample

    async def _handle_conch_disabled(self, messages: list[Message]) -> _StepDecision:
        """Reject CONCH when disabled without consuming navigation steps."""
        feedback_text = (
            "CONCH is disabled for this run.\n"
            "You MUST NOT use action_type='conch'.\n\n"
            "Return a StepResponse with action_type='crop'. "
            "Do not answer unless you are on the final step."
        )
        feedback_message = Message(
            role="user",
            content=[MessageContent(type="text", text=feedback_text)],
        )

        for attempt in range(self.config.max_retries):
            messages_with_feedback = [*messages, feedback_message]

            try:
                response = await self.llm_provider.generate_response(
                    messages_with_feedback
                )
                self._accumulate_usage(response)
            except (LLMError, LLMParseError) as e:
                logger.warning(
                    "CONCH-disabled retry LLM call failed (attempt %d/%d): %s",
                    attempt + 1,
                    self.config.max_retries,
                    e,
                )
                continue

            step_response = response.step_response
            action = step_response.action

            if isinstance(action, ConchAction):
                logger.warning(
                    "Model requested CONCH but enable_conch is False (attempt %d/%d).",
                    attempt + 1,
                    self.config.max_retries,
                )
                continue

            return await self._handle_step_action(step_response, messages_with_feedback)

        return _StepDecision(
            run_result=self._build_error_result(
                "Model requested CONCH but tool is disabled "
                f"after {self.config.max_retries} retries"
            )
        )

    async def _handle_early_answer_before_final_step(
        self, messages: list[Message]
    ) -> _StepDecision:
        """Enforce fixed-iteration contract by rejecting early answers."""
        feedback_text = EARLY_ANSWER_FEEDBACK_TEMPLATE.format(
            step=self._context.current_step,
            max_steps=self.config.max_steps,
        )
        if self.config.reasoning_only:
            feedback_text = feedback_text.replace(
                "action_type='crop' (or 'conch' if enabled)",
                "action_type='retrieve'",
            )
        feedback_message = Message(
            role="user",
            content=[MessageContent(type="text", text=feedback_text)],
        )

        for attempt in range(self.config.max_retries):
            messages_with_feedback = [*messages, feedback_message]

            try:
                response = await self.llm_provider.generate_response(
                    messages_with_feedback
                )
                self._accumulate_usage(response)
            except (LLMError, LLMParseError) as e:
                logger.warning(
                    "Early-answer retry LLM call failed (attempt %d/%d): %s",
                    attempt + 1,
                    self.config.max_retries,
                    e,
                )
                continue

            step_response = response.step_response
            action = step_response.action

            if isinstance(action, FinalAnswerAction):
                logger.warning(
                    "Model still answered early at step %d/%d (attempt %d/%d)",
                    self._context.current_step,
                    self.config.max_steps,
                    attempt + 1,
                    self.config.max_retries,
                )
                continue

            return await self._handle_step_action(step_response, messages_with_feedback)

        return _StepDecision(
            run_result=self._build_error_result(
                "Early answer rejected but model continued answering early "
                f"after {self.config.max_retries} retries"
            )
        )

    def _build_forced_summary_for_final_step(self, attempted_action: str) -> str:
        base_summary = self._build_observation_summary()
        note = (
            "\n(Note: You attempted to "
            f"{attempted_action} on the final step, but the step limit has been "
            "reached. You must answer now based on previous observations.)"
        )
        return base_summary + note

    async def _handle_crop_action(  # noqa: PLR0913
        self,
        step_response: StepResponse,
        action: BoundingBoxAction,
        messages: list[Message],
    ) -> _StepDecision:
        if self._context.is_final_step:
            logger.warning(
                "Model returned crop at final step %d, forcing answer.",
                self._context.current_step,
            )
            forced_summary = self._build_forced_summary_for_final_step("crop")
            return _StepDecision(
                forced_summary=forced_summary,
                break_to_force_answer=True,
            )

        result = await self._handle_crop(
            step_response,
            action,
            messages,
        )
        if result is not None:
            return _StepDecision(run_result=result)
        return _StepDecision()

    async def _handle_retrieve_action(
        self,
        step_response: StepResponse,
        action: RetrieveAction,
    ) -> _StepDecision:
        """Retrieve and execute the highest-ranked unvisited PLIP patch."""
        if self._context.is_final_step:
            logger.warning(
                "Model returned retrieve at final step %d, forcing answer.",
                self._context.current_step,
            )
            return _StepDecision(
                forced_summary=self._build_forced_summary_for_final_step(
                    "retrieve another patch"
                ),
                break_to_force_answer=True,
            )
        if self._retrieval_session is None:
            return _StepDecision(
                run_result=self._build_error_result(
                    "Reasoning-only retrieval session is unavailable"
                )
            )
        if self.config.fixed_evidence_k is not None:
            proposal_index = self._context.current_step - 1
            if proposal_index >= len(self._fixed_evidence_proposals):
                return _StepDecision(
                    run_result=self._build_error_result(
                        "Fixed-evidence sequence exhausted before the final step"
                    )
                )
            proposal = self._fixed_evidence_proposals[proposal_index]
        else:
            evidence_need = (step_response.evidence_need or "").strip()
            if not evidence_need:
                return _StepDecision(
                    run_result=self._build_error_result(
                        "Retrieve action requires a non-empty evidence_need"
                    )
                )

            query = build_evidence_retrieval_query(
                self._retrieval_question_text(), evidence_need
            )
            proposals = self._retrieval_session.retrieve(query)
            if self.config.retrieval_candidate_limit is not None:
                proposals = proposals[: self.config.retrieval_candidate_limit]
            proposals = [
                proposal
                for proposal in proposals
                if self._retrieval_candidate_key(proposal)
                not in self._selected_retrieval_candidate_centers
            ]
            if not proposals:
                summary = self._build_observation_summary()
                summary += (
                    "\n(Note: PLIP returned no unvisited patch for the latest "
                    "evidence need. Answer using the accumulated evidence.)"
                )
                return _StepDecision(
                    forced_summary=summary, break_to_force_answer=True
                )

            proposal = proposals[0]
        region = proposal.region
        try:
            cropped = self._crop_engine.crop(
                region,
                target_size=self.llm_provider.get_target_size(),
                bias=settings.OVERSAMPLING_BIAS,
            )
        except ValueError as exc:
            logger.warning("PLIP retrieval crop failed: %s", exc)
            return _StepDecision(
                run_result=self._build_error_result(
                    f"PLIP retrieval crop failed: {exc}"
                )
            )

        self._context.add_turn(
            image_base64=cropped.base64_content,
            response=step_response,
            region=region,
            read_level=cropped.read_level,
            read_downsample=self._get_level_downsample(cropped.read_level),
            read_mpp_x=self._get_level_mpp(
                level=cropped.read_level,
                level0_mpp=self._slide_metadata.mpp_x,
            ),
            read_mpp_y=self._get_level_mpp(
                level=cropped.read_level,
                level0_mpp=self._slide_metadata.mpp_y,
            ),
            output_scale_factor=cropped.scale_factor,
        )
        self._selected_retrieval_candidate_centers.add(
            self._retrieval_candidate_key(proposal)
        )
        logger.info(
            "Step %d: %s retrieved rank %d region (%d, %d, %d, %d)",
            self._context.current_step - 1,
            (
                "Fixed evidence"
                if self.config.fixed_evidence_k is not None
                else "PLIP"
            ),
            proposal.rank,
            region.x,
            region.y,
            region.width,
            region.height,
        )
        return _StepDecision()

    def _get_current_observation(self) -> tuple[str, Region | None]:
        observation_image = self._thumbnail_base64
        observation_region = None
        if self._context.trajectory.turns:
            last_turn = self._context.trajectory.turns[-1]
            observation_image = last_turn.image_base64
            observation_region = last_turn.region
        return observation_image, observation_region

    async def _handle_crop(  # noqa: PLR0913
        self,
        step_response: StepResponse,
        action: BoundingBoxAction,
        messages: list[Message],
    ) -> RunResult | None:
        """Handle a crop action from the LLM.

        Args:
            step_response: The LLM's response.
            action: The bounding box action to execute.
            messages: Current message history for error feedback.

        Returns:
            RunResult if crop fails after retries, None on success.
        """
        try:
            region = self._region_from_crop_action(action)
        except ValueError as e:
            logger.warning("Invalid crop action fields: %s", e)
            return await self._handle_invalid_region(action, messages, str(e))

        # Validate bounds
        try:
            self._validator.validate(region, self._slide_bounds, strict=True)
        except ValidationError as e:
            logger.warning("Invalid crop region: %s", e)
            return await self._handle_invalid_region(action, messages, str(e))

        # Execute crop
        target_size = self.llm_provider.get_target_size()
        try:
            cropped = self._crop_engine.crop(
                region,
                target_size=target_size,
                bias=settings.OVERSAMPLING_BIAS,
            )
        except ValueError as e:
            logger.warning("Crop failed: %s", e)
            return await self._handle_invalid_region(action, messages, str(e))

        # Record turn
        self._context.add_turn(
            image_base64=cropped.base64_content,
            response=step_response,
            region=region,
            read_level=cropped.read_level,
            read_downsample=self._get_level_downsample(cropped.read_level),
            read_mpp_x=self._get_level_mpp(
                level=cropped.read_level,
                level0_mpp=self._slide_metadata.mpp_x,
            ),
            read_mpp_y=self._get_level_mpp(
                level=cropped.read_level,
                level0_mpp=self._slide_metadata.mpp_y,
            ),
            output_scale_factor=cropped.scale_factor,
        )

        self._remember_selected_retrieval_candidate(action)
        self._refresh_retrieval_thumbnail(
            step_response.evidence_need
            if self._uses_evidence_need()
            else step_response.reasoning
        )

        logger.info(
            "Step %d: Cropped region (%d, %d, %d, %d)",
            self._context.current_step - 1,
            region.x,
            region.y,
            region.width,
            region.height,
        )

        return None

    async def _handle_invalid_region(
        self,
        action: BoundingBoxAction,
        messages: list[Message],
        error_detail: str,
    ) -> RunResult | None:
        """Handle invalid crop coordinates with iterative retry.

        Uses an iterative loop instead of recursion to handle retries.
        Each iteration asks the LLM for corrected coordinates, validates
        them, and either succeeds, continues retrying, or fails.

        Args:
            action: The invalid bounding box action.
            messages: Current message history (not mutated).
            error_detail: Description of the validation failure.

        Returns:
            RunResult if max retries exceeded or answer given, None on success.
        """
        current_action = action
        current_error = error_detail

        for attempt in range(self.config.max_retries):
            feedback = ERROR_FEEDBACK_TEMPLATE.format(
                x=current_action.x,
                y=current_action.y,
                width=current_action.width,
                height=current_action.height,
                max_width=self._slide_bounds.width,
                max_height=self._slide_bounds.height,
                issues=current_error,
            )

            error_message = Message(
                role="user",
                content=[MessageContent(type="text", text=feedback)],
            )
            messages_with_error = [*messages, error_message]

            try:
                response = await self.llm_provider.generate_response(
                    messages_with_error
                )
                self._accumulate_usage(response)
            except (LLMError, LLMParseError) as e:
                logger.warning(
                    "Retry LLM call failed (attempt %d/%d): %s",
                    attempt + 1,
                    self.config.max_retries,
                    e,
                )
                continue

            new_action = response.step_response.action

            if isinstance(new_action, ConchAction):
                current_error = (
                    "CONCH is not allowed while correcting invalid crop coordinates. "
                    "Provide corrected crop coordinates."
                )
                continue

            if isinstance(new_action, FinalAnswerAction):
                if (
                    self.config.enforce_fixed_iterations
                    and not self._context.is_final_step
                ):
                    logger.warning(
                        "Model attempted early answer while correcting invalid crop "
                        "at step %d/%d",
                        self._context.current_step,
                        self.config.max_steps,
                    )
                    current_error = (
                        "You must not answer yet. Provide corrected crop coordinates."
                    )
                    continue
                self._consecutive_errors = 0
                return self._handle_answer(response.step_response)

            if not isinstance(new_action, BoundingBoxAction):
                current_error = (
                    "Unexpected action while correcting invalid crop coordinates. "
                    "Provide corrected crop coordinates."
                )
                continue

            try:
                region = self._region_from_crop_action(new_action)
            except ValueError as e:
                current_action = new_action
                current_error = str(e)
                continue

            try:
                self._validator.validate(region, self._slide_bounds, strict=True)
            except ValidationError as e:
                logger.warning("Retry crop still invalid: %s", e)
                current_action = new_action
                current_error = str(e)
                continue

            target_size = self.llm_provider.get_target_size()
            try:
                cropped = self._crop_engine.crop(
                    region,
                    target_size=target_size,
                    bias=settings.OVERSAMPLING_BIAS,
                )
            except ValueError as e:
                logger.warning("Retry crop execution failed: %s", e)
                current_action = new_action
                current_error = str(e)
                continue

            self._context.add_turn(
                image_base64=cropped.base64_content,
                response=response.step_response,
                region=region,
                read_level=cropped.read_level,
                read_downsample=self._get_level_downsample(cropped.read_level),
                read_mpp_x=self._get_level_mpp(
                    level=cropped.read_level,
                    level0_mpp=self._slide_metadata.mpp_x,
                ),
                read_mpp_y=self._get_level_mpp(
                    level=cropped.read_level,
                    level0_mpp=self._slide_metadata.mpp_y,
                ),
                output_scale_factor=cropped.scale_factor,
            )

            self._remember_selected_retrieval_candidate(new_action)
            self._refresh_retrieval_thumbnail(
                response.step_response.evidence_need
                if self._uses_evidence_need()
                else response.step_response.reasoning
            )

            logger.info(
                "Step %d: Cropped region (%d, %d, %d, %d) after retry",
                self._context.current_step - 1,
                region.x,
                region.y,
                region.width,
                region.height,
            )

            self._consecutive_errors = 0
            return None

        return self._build_error_result(
            f"Max retries ({self.config.max_retries}) on invalid coordinates"
        )

    def _handle_answer(
        self,
        step_response: StepResponse,
    ) -> RunResult:
        """Handle a final answer action.

        Args:
            step_response: The response containing the answer.

        Returns:
            RunResult with the answer.
        """
        action = step_response.action
        if not isinstance(action, FinalAnswerAction):
            raise TypeError(f"Expected FinalAnswerAction, got {type(action).__name__}")

        # Record the answer turn with the current observation image
        observation_image, observation_region = self._get_current_observation()

        self._context.add_turn(
            image_base64=observation_image,
            response=step_response,
            region=observation_region,
        )

        logger.info("Agent provided answer: %s", action.answer_text[:100])

        return RunResult(
            answer=action.answer_text,
            trajectory=self._context.trajectory,
            total_tokens=self._total_tokens,
            total_cost=self._total_cost,
            success=True,
            error_message=None,
        )

    async def _force_final_answer(
        self,
        *,
        observation_summary: str | None = None,
    ) -> RunResult:
        """Force the agent to provide a final answer.

        Called when max steps is reached. Retries up to force_answer_retries
        times if the model keeps trying to crop.

        Returns:
            RunResult with answer (success or error).
        """
        logger.info("Forcing final answer at max steps")

        # Build observation summary from trajectory
        summary = observation_summary or self._build_observation_summary()

        force_prompt = FORCE_ANSWER_TEMPLATE.format(
            max_steps=self.config.max_steps,
            observation_summary=summary,
            question=self.question,
        )
        last_parse_raw_output = ""

        for attempt in range(self.config.force_answer_retries):
            messages = self._get_messages()
            force_message = Message(
                role="user",
                content=[MessageContent(type="text", text=force_prompt)],
            )
            messages_with_force = [*messages, force_message]

            try:
                response = await self.llm_provider.generate_response(
                    messages_with_force
                )
                self._accumulate_usage(response)
            except (LLMError, LLMParseError) as e:
                logger.warning("Force answer LLM call failed: %s", e)
                if isinstance(e, LLMParseError):
                    if e.usage is not None:
                        self._accumulate_token_usage(e.usage)
                    if e.raw_output is not None:
                        last_parse_raw_output = e.raw_output
                continue

            action = response.step_response.action

            if isinstance(action, FinalAnswerAction):
                return self._handle_answer(response.step_response)

            # Model still trying to crop, retry
            logger.warning(
                "Model attempted crop at force answer, attempt %d/%d",
                attempt + 1,
                self.config.force_answer_retries,
            )

        return self._build_error_result(
            f"Exceeded step limit after {self.config.force_answer_retries} retries",
            answer=last_parse_raw_output,
        )

    async def _handle_budget_exceeded(self) -> RunResult:
        """Handle budget exceeded by forcing an answer.

        Returns:
            RunResult with success=False and budget error.
        """
        logger.warning(
            "Budget exceeded: $%.4f >= $%.4f",
            self._total_cost,
            self.config.budget_usd,
        )

        budget_note = (
            f"Budget reached: ${self._total_cost:.4f} >= ${self.config.budget_usd:.4f}."
        )
        summary = f"{budget_note}\n\n{self._build_observation_summary()}"

        # Try to get a final answer (explicitly noting budget reached)
        result = await self._force_final_answer(observation_summary=summary)

        # Mark as failure due to budget
        return RunResult(
            answer=result.answer,
            trajectory=result.trajectory,
            total_tokens=result.total_tokens,
            total_cost=result.total_cost,
            success=False,
            error_message="Budget exceeded",
        )

    def _is_budget_exceeded(self) -> bool:
        """Check if the cost budget has been exceeded."""
        if self.config.budget_usd is None:
            return False
        return self._total_cost >= self.config.budget_usd

    def _accumulate_usage(self, response: LLMResponse) -> None:
        """Accumulate token usage from a response."""
        self._total_tokens += response.usage.total_tokens
        self._total_cost += response.usage.cost_usd

    def _accumulate_token_usage(self, usage: TokenUsage) -> None:
        """Accumulate token usage from a failed parse attempt."""
        self._total_tokens += usage.total_tokens
        self._total_cost += usage.cost_usd

    def _build_observation_summary(self) -> str:
        """Build a summary of observations for the force answer prompt."""
        if not self._context.trajectory.turns:
            return "No observations yet."

        lines = []
        for turn in self._context.trajectory.turns:
            region_str = ""
            if turn.region:
                r = turn.region
                region_str = f" at ({r.x}, {r.y}, {r.width}, {r.height})"
            reasoning = turn.response.reasoning
            lines.append(f"- Step {turn.step_index + 1}{region_str}: {reasoning}")

        return "\n".join(lines)

    def _build_error_result(self, error_message: str, *, answer: str = "") -> RunResult:
        """Build an error result with current state."""
        return RunResult(
            answer=answer,
            trajectory=self._context.trajectory,
            total_tokens=self._total_tokens,
            total_cost=self._total_cost,
            success=False,
            error_message=error_message,
        )

    def _get_messages(self) -> list[Message]:
        return self._context.get_messages(
            self._thumbnail_base64,
            self._retrieval_thumbnail_base64,
            self._retrieval_candidate_anchors,
            self._retrieval_candidate_previews,
        )

    def _initialize_retrieval(
        self,
        *,
        wsi_path: str,
        metadata: WSIMetadata,
        reasoning: str | None = None,
    ) -> None:
        if self.config.retrieval_prior is None:
            return
        self._retrieval_session = self.config.retrieval_prior.prepare_slide(
            wsi_path, metadata
        )
        if self.config.fixed_evidence_k is not None:
            query = build_evidence_retrieval_query(self._retrieval_question_text())
            proposals = self._retrieval_session.retrieve(query)
            if not proposals:
                raise ValueError("Fixed-evidence retrieval returned no patches")
            fixed_proposals = list(proposals[: self.config.fixed_evidence_k])
            missing = self.config.fixed_evidence_k - len(fixed_proposals)
            if missing > 0:
                logger.info(
                    "Fixed-evidence retrieval returned %d patches for K=%d; "
                    "repeating the final patch %d time(s)",
                    len(fixed_proposals),
                    self.config.fixed_evidence_k,
                    missing,
                )
                fixed_proposals.extend([fixed_proposals[-1]] * missing)
            self._fixed_evidence_proposals = tuple(fixed_proposals)
        if not self.config.reasoning_only:
            self._refresh_retrieval_thumbnail(reasoning)

    def _refresh_retrieval_thumbnail(self, reasoning: str | None = None) -> None:
        if self._retrieval_session is None:
            return
        query = (
            build_evidence_retrieval_query(
                self._retrieval_question_text(),
                reasoning,
            )
            if self._uses_evidence_need()
            else build_retrieval_query(self.question, reasoning)
        )
        proposals = self._retrieval_session.retrieve(query)
        if self.config.retrieval_candidate_limit is not None:
            proposals = proposals[: self.config.retrieval_candidate_limit]
        if self.config.retrieval_filter_selected_candidates:
            proposals = [
                proposal
                for proposal in proposals
                if self._retrieval_candidate_key(proposal)
                not in self._selected_retrieval_candidate_centers
            ]
        label_prefix = (
            "R" if self.config.retrieval_annotation_style == "box" else None
        )
        self._retrieval_candidate_anchors = format_candidate_anchors(
            proposals, self._slide_metadata, label_prefix=label_prefix
        )
        if (
            self.config.retrieval_filter_selected_candidates
            and not self._retrieval_candidate_anchors
        ):
            self._retrieval_candidate_anchors = NO_UNSELECTED_CANDIDATES
        self._retrieval_candidate_previews = []
        for proposal in proposals[: self.config.retrieval_candidate_preview_count]:
            region = proposal.region
            cache_key = (region.x, region.y, region.width, region.height)
            anchor = format_candidate_anchors(
                [proposal], self._slide_metadata, label_prefix=None
            )
            preview_base64 = self._retrieval_candidate_preview_cache.get(cache_key)
            if preview_base64 is None:
                preview_base64 = self._crop_engine.crop(
                    region,
                    target_size=(
                        self.config.retrieval_candidate_preview_target_size
                    ),
                ).base64_content
                self._retrieval_candidate_preview_cache[cache_key] = preview_base64
            self._retrieval_candidate_previews.append(
                (anchor, preview_base64)
            )
        if self._retrieval_overlay is None:
            self._retrieval_thumbnail_base64 = None
            return
        annotated = self._retrieval_overlay.render(
            self._clean_thumbnail_image,
            self._slide_metadata,
            proposals,
        )
        self._retrieval_thumbnail_base64 = self._encode_image_base64(annotated)

    def _remember_selected_retrieval_candidate(
        self, action: BoundingBoxAction
    ) -> None:
        if not self.config.retrieval_filter_selected_candidates:
            return
        if action.center_x_ratio is None or action.center_y_ratio is None:
            return
        self._selected_retrieval_candidate_centers.add(
            self._retrieval_anchor_key(
                action.center_x_ratio,
                action.center_y_ratio,
            )
        )

    def _retrieval_candidate_key(
        self, proposal: RetrievalProposal
    ) -> tuple[str, str]:
        center_x_ratio, center_y_ratio = candidate_center_ratios(
            proposal, self._slide_metadata
        )
        return self._retrieval_anchor_key(
            center_x_ratio,
            center_y_ratio,
        )

    @staticmethod
    def _retrieval_anchor_key(x_ratio: float, y_ratio: float) -> tuple[str, str]:
        """Match candidates at the same precision shown in the user prompt."""
        return (f"{x_ratio:.3f}", f"{y_ratio:.3f}")

    def _uses_evidence_need(self) -> bool:
        return (
            self.config.reasoning_only
            or self.config.retrieval_annotation_style
            in {"evidence_need", "evidence_need_discrete"}
        )

    def _retrieval_question_text(self) -> str:
        return self.retrieval_question or self.question

    def _generate_thumbnail_image(self, reader: WSIReader) -> Image.Image:
        """Generate a thumbnail with axis guides.

        Args:
            reader: Open WSI reader.

        Returns:
            Thumbnail image with axis guides.
        """
        max_size = (self.config.thumbnail_size, self.config.thumbnail_size)
        thumbnail = reader.get_thumbnail(max_size)
        if self.config.reasoning_only:
            return thumbnail
        metadata = reader.get_metadata()

        # Add axis guides
        navigable = self._overlay_service.create_navigable_thumbnail(
            thumbnail, metadata
        )

        return navigable

    def _encode_image_base64(
        self, image: Image.Image, quality: int | None = None
    ) -> str:
        """Encode a PIL Image to base64 JPEG.

        Args:
            image: PIL Image to encode.
            quality: JPEG quality (1-100). Defaults to settings.JPEG_QUALITY.

        Returns:
            Base64-encoded string.
        """
        if quality is None:
            quality = settings.JPEG_QUALITY
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


# Keep imports from earlier experiment code working.
GIANTAgent = STAGERAgent
