"""Prompt builder for STAGER navigation.

Constructs properly formatted messages for the LLM from templates.
Implements Spec-07 Navigation Prompt Engineering.
"""

from stager.llm.protocol import Message, MessageContent
from stager.prompts.templates import (
    CONCH_ACTION_PROMPT,
    FINAL_STEP_PROMPT,
    INITIAL_USER_PROMPT,
    RETRIEVAL_CANDIDATE_ANCHORS,
    RETRIEVAL_CANDIDATE_PREVIEW_GUIDANCE,
    RETRIEVAL_CROP_USER_PROMPT,
    RETRIEVAL_GUIDANCE,
    RETRIEVAL_IMAGE_CONTEXT,
    RETRIEVAL_LOW_RES_GUIDANCE,
    RETRIEVAL_POINT_CANDIDATE_ANCHORS,
    RETRIEVAL_POINT_GUIDANCE,
    RETRIEVAL_POINT_IMAGE_CONTEXT,
    RETRIEVAL_POINT_INITIAL_USER_PROMPT,
    RETRIEVAL_POINT_LOW_RES_GUIDANCE,
    SUBSEQUENT_USER_PROMPT,
    SUBSEQUENT_USER_PROMPT_FIXED_ITERATIONS,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_2025_ENHANCEMENTS,
    SYSTEM_PROMPT_CONSTRAINTS,
    SYSTEM_PROMPT_FIXED_ITERATIONS_CONSTRAINTS,
    SYSTEM_PROMPT_PAPER_CENTER_PIXEL_FLEX_PIXEL_CROP,
    SYSTEM_PROMPT_PAPER_CENTER_RATIO_FIXED_FOV_CROP,
    SYSTEM_PROMPT_PAPER_CENTER_RATIO_FLEX_PIXEL_CROP,
    SYSTEM_PROMPT_PAPER_FIXED_FOV_CROP,
    SYSTEM_PROMPT_PAPER_RATIO_CROP,
    SYSTEM_PROMPT_PAPER_RATIO_FLEX_PIXEL_CROP,
    SYSTEM_PROMPT_RETRIEVAL_EVIDENCE_NEED,
    SYSTEM_PROMPT_RETRIEVAL_EVIDENCE_NEED_DISCRETE,
    SYSTEM_PROMPT_RETRIEVAL_NO_ANNOTATION,
    SYSTEM_PROMPT_REASONING_ONLY,
    SYSTEM_PROMPT_REASONING_ONLY_FIXED_ITERATIONS_CONSTRAINTS,
)


class PromptBuilder:
    """Builds prompts for GIANT navigation steps.

    Responsible for:
    - Constructing the system message with navigation instructions
    - Building user messages with dynamic step state
    - Including images in the proper format

    Usage:
        builder = PromptBuilder()
        system_msg = builder.build_system_message()
        user_msg = builder.build_user_message(
            question="Is this tissue malignant?",
            step=1,
            max_steps=20,  # T=20 per GIANT paper
            context_images=[thumbnail_base64],
        )
    """

    def __init__(
        self,
        *,
        enforce_fixed_iterations: bool = False,
        coord_mode: str = "pixel",
        crop_mode: str = "box",
        enable_retrieval_guidance: bool = False,
        retrieval_guidance_style: str = "box",
        include_retrieval_candidate_previews: bool = False,
        retrieval_encoder_name: str = "plip",
        reasoning_only: bool = False,
    ) -> None:
        self._enforce_fixed_iterations = enforce_fixed_iterations
        self._reasoning_only = reasoning_only
        self._retrieval_encoder_name = retrieval_encoder_name
        self._coord_mode = coord_mode
        self._crop_mode = crop_mode
        self._enable_retrieval_guidance = enable_retrieval_guidance
        if retrieval_guidance_style not in {
            "box",
            "point",
            "no_annotation",
            "evidence_need",
            "evidence_need_discrete",
        }:
            raise ValueError(
                "retrieval_guidance_style must be box, point, no_annotation, "
                "evidence_need, or evidence_need_discrete"
            )
        self._retrieval_guidance_style = retrieval_guidance_style
        self._include_retrieval_candidate_previews = (
            include_retrieval_candidate_previews
        )

    def _default_system_prompt(self) -> str:
        if self._reasoning_only:
            if self._retrieval_encoder_name == "conch":
                return SYSTEM_PROMPT_REASONING_ONLY.replace("PLIP", "CONCH")
            return SYSTEM_PROMPT_REASONING_ONLY
        if self._retrieval_guidance_style in {
            "no_annotation",
            "evidence_need",
            "evidence_need_discrete",
        }:
            if (
                self._coord_mode != "center_ratio"
                or self._crop_mode != "flex_pixel"
            ):
                raise ValueError(
                    "retrieval without annotations requires "
                    "center_ratio + flex_pixel"
                )
            if self._retrieval_guidance_style == "evidence_need_discrete":
                return SYSTEM_PROMPT_RETRIEVAL_EVIDENCE_NEED_DISCRETE
            if self._retrieval_guidance_style == "evidence_need":
                return SYSTEM_PROMPT_RETRIEVAL_EVIDENCE_NEED
            return SYSTEM_PROMPT_RETRIEVAL_NO_ANNOTATION
        if self._coord_mode == "pixel" and self._crop_mode == "box":
            return SYSTEM_PROMPT
        elif self._coord_mode == "ratio" and self._crop_mode == "box":
            return (
                f"{SYSTEM_PROMPT_PAPER_RATIO_CROP}\n\n"
                f"{SYSTEM_PROMPT_2025_ENHANCEMENTS}\n\n"
                f"{SYSTEM_PROMPT_CONSTRAINTS}"
            )
        elif self._coord_mode == "pixel" and self._crop_mode == "fixed_fov":
            return (
                f"{SYSTEM_PROMPT_PAPER_FIXED_FOV_CROP}\n\n"
                f"{SYSTEM_PROMPT_2025_ENHANCEMENTS}\n\n"
                f"{SYSTEM_PROMPT_CONSTRAINTS}"
            )
        elif self._coord_mode == "center_ratio" and self._crop_mode == "fixed_fov":
            return (
                f"{SYSTEM_PROMPT_PAPER_CENTER_RATIO_FIXED_FOV_CROP}\n\n"
                f"{SYSTEM_PROMPT_2025_ENHANCEMENTS}\n\n"
                f"{SYSTEM_PROMPT_CONSTRAINTS}"
            )
        elif self._coord_mode == "center_pixel" and self._crop_mode == "flex_pixel":
            return (
                f"{SYSTEM_PROMPT_PAPER_CENTER_PIXEL_FLEX_PIXEL_CROP}\n\n"
                f"{SYSTEM_PROMPT_2025_ENHANCEMENTS}\n\n"
                f"{SYSTEM_PROMPT_CONSTRAINTS}"
            )
        elif self._coord_mode == "ratio" and self._crop_mode == "flex_pixel":
            return (
                f"{SYSTEM_PROMPT_PAPER_RATIO_FLEX_PIXEL_CROP}\n\n"
                f"{SYSTEM_PROMPT_2025_ENHANCEMENTS}\n\n"
                f"{SYSTEM_PROMPT_CONSTRAINTS}"
            )
        elif self._coord_mode == "center_ratio" and self._crop_mode == "flex_pixel":
            return (
                f"{SYSTEM_PROMPT_PAPER_CENTER_RATIO_FLEX_PIXEL_CROP}\n\n"
                f"{SYSTEM_PROMPT_2025_ENHANCEMENTS}\n\n"
                f"{SYSTEM_PROMPT_CONSTRAINTS}"
            )
        else:
            raise ValueError(
                "Unsupported crop mode combination: "
                f"coord_mode={self._coord_mode!r}, crop_mode={self._crop_mode!r}."
            )

    def build_system_message(
        self,
        *,
        system_prompt: str | None = None,
        enable_conch: bool = False,
    ) -> Message:
        """Build the system message with navigation instructions.

        Returns:
            Message with role='system' containing the GIANT system prompt.
        """
        prompt = system_prompt or self._default_system_prompt()
        if self._include_retrieval_candidate_previews and not system_prompt:
            prompt = prompt.replace(
                "- Candidate locations may change after each crop. Use only the current list.",
                f"{RETRIEVAL_CANDIDATE_PREVIEW_GUIDANCE}\n"
                "- Candidate locations may change after each crop. Use only the current list.",
                1,
            )
        if (
            self._enable_retrieval_guidance
            and not system_prompt
            and self._retrieval_guidance_style
            not in {"no_annotation", "evidence_need", "evidence_need_discrete"}
        ):
            if self._retrieval_guidance_style == "point":
                image_context = RETRIEVAL_POINT_IMAGE_CONTEXT
                retrieval_guidance = RETRIEVAL_POINT_GUIDANCE
                low_res_guidance = RETRIEVAL_POINT_LOW_RES_GUIDANCE
            else:
                image_context = RETRIEVAL_IMAGE_CONTEXT
                retrieval_guidance = RETRIEVAL_GUIDANCE
                low_res_guidance = RETRIEVAL_LOW_RES_GUIDANCE
            prompt = prompt.replace(
                "- The current view is either a low-resolution thumbnail or a "
                "zoomed-in crop.",
                image_context,
                1,
            )
            prompt = prompt.replace(
                "\n\nACTIONS:",
                f"\n\n{retrieval_guidance}\n\nACTIONS:",
                1,
            )
            prompt = prompt.replace(
                "   - Low-Res (Thumbnail): Look for architectural patterns, "
                "tissue boundaries, staining intensity, and regions of interest "
                "(ROI).",
                low_res_guidance,
                1,
            )
        if self._enforce_fixed_iterations:
            fixed_constraints = (
                SYSTEM_PROMPT_REASONING_ONLY_FIXED_ITERATIONS_CONSTRAINTS
                if self._reasoning_only
                else SYSTEM_PROMPT_FIXED_ITERATIONS_CONSTRAINTS
            )
            prompt = f"{prompt}\n\n{fixed_constraints}"
        if enable_conch:
            prompt = f"{prompt}\n\n{CONCH_ACTION_PROMPT}"

        return Message(
            role="system",
            content=[
                MessageContent(
                    type="text",
                    text=prompt,
                )
            ],
        )

    def build_user_message(
        self,
        question: str,
        step: int,
        max_steps: int,
        context_images: list[str],
        last_region: str | None = None,
        retrieval_candidate_anchors: str | None = None,
    ) -> Message:
        """Build the user message for a navigation step.

        Args:
            question: The diagnostic question to answer.
            step: Current step number (1-indexed).
            max_steps: Total number of steps allowed.
            context_images: List of base64-encoded images to include.
            last_region: String description of the last cropped region
                (e.g., "(1000, 2000, 500, 500)") for subsequent steps.
            retrieval_candidate_anchors: Current ranked candidate-center anchors.

        Returns:
            Message with role='user' containing text and images.

        Raises:
            ValueError: If inputs are invalid (empty question, step out of range).
        """
        # Validate inputs
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if step < 1:
            raise ValueError("step must be at least 1")
        if step > max_steps:
            raise ValueError(f"step ({step}) cannot exceed max_steps ({max_steps})")

        # Build text content
        text = self._build_prompt_text(question, step, max_steps, last_region)
        if self._enable_retrieval_guidance and retrieval_candidate_anchors:
            anchors_template = (
                RETRIEVAL_POINT_CANDIDATE_ANCHORS
                if self._retrieval_guidance_style
                in {"point", "no_annotation", "evidence_need", "evidence_need_discrete"}
                else RETRIEVAL_CANDIDATE_ANCHORS
            )
            anchors_text = anchors_template.format(
                candidate_anchors=retrieval_candidate_anchors
            )
            text = f"{text}\n\n{anchors_text}"

        # Build message content list
        content: list[MessageContent] = [
            MessageContent(type="text", text=text),
        ]

        # Add images
        for image_base64 in context_images:
            content.append(
                MessageContent(
                    type="image",
                    image_base64=image_base64,
                    media_type="image/jpeg",
                )
            )

        return Message(role="user", content=content)

    def _build_prompt_text(
        self,
        question: str,
        step: int,
        max_steps: int,
        last_region: str | None,
    ) -> str:
        """Build the appropriate prompt text based on step state.

        Args:
            question: The diagnostic question.
            step: Current step (1-indexed).
            max_steps: Total steps allowed.
            last_region: Description of last cropped region (for subsequent steps).

        Returns:
            Formatted prompt text string.
        """
        remaining_crops = max_steps - step

        # Final step - must answer
        if step == max_steps:
            return FINAL_STEP_PROMPT.format(
                question=question,
                step=step,
                max_steps=max_steps,
            )

        # Initial step (step 1)
        if step == 1:
            initial_template = (
                RETRIEVAL_POINT_INITIAL_USER_PROMPT
                if self._reasoning_only
                or (
                    self._enable_retrieval_guidance
                    and self._retrieval_guidance_style
                    in {
                        "point",
                        "no_annotation",
                        "evidence_need",
                        "evidence_need_discrete",
                    }
                )
                else INITIAL_USER_PROMPT
            )
            text = initial_template.format(
                question=question,
                step=step,
                max_steps=max_steps,
                remaining_crops=remaining_crops,
            )
            if self._enforce_fixed_iterations:
                text += (
                    "\n\nIMPORTANT: Do NOT answer yet. You must answer only on the "
                    "final step."
                )
            return text

        # Subsequent steps (2 to max_steps-1)
        if self._reasoning_only or self._enable_retrieval_guidance:
            return RETRIEVAL_CROP_USER_PROMPT.format(
                step=step,
                max_steps=max_steps,
                remaining_crops=remaining_crops,
            )

        template = (
            SUBSEQUENT_USER_PROMPT_FIXED_ITERATIONS
            if self._enforce_fixed_iterations
            else SUBSEQUENT_USER_PROMPT
        )
        return template.format(
            question=question,
            step=step,
            max_steps=max_steps,
            remaining_crops=remaining_crops,
            last_region=last_region or "unknown",
        )
