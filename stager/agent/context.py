"""Context manager for STAGER navigation.

Manages conversation state and message construction for the LLM.
Implements Spec-08 Conversation Context Manager.

The ContextManager:
- Tracks the full navigation trajectory
- Constructs properly formatted messages for the LLM
- Optionally prunes old images to manage context window size
"""

from __future__ import annotations

from dataclasses import dataclass, field

from stager.agent.actions import format_action_for_prompt
from stager.agent.trajectory import ProblemCropRecovery, Trajectory, Turn
from stager.slides.primitives import Region
from stager.llm.protocol import (
    BoundingBoxAction,
    ConchAction,
    FinalAnswerAction,
    Message,
    MessageContent,
    RetrieveAction,
    StepResponse,
)
from stager.prompts.builder import PromptBuilder


@dataclass
class ContextManager:
    """Manages navigation context and message history.

    Responsible for:
    - Tracking the agent's trajectory (observations, reasoning, actions)
    - Constructing LLM messages with proper alternation (user/assistant)
    - Pruning old images when history limit is exceeded

    Usage:
        ctx = ContextManager(
            wsi_path="/slide.svs",
            question="Is this malignant?",
            max_steps=20,  # T=20 per GIANT paper
        )
        ctx.add_turn(image_base64=thumbnail, response=response)
        messages = ctx.get_messages(thumbnail_base64=thumbnail)
    """

    wsi_path: str
    question: str
    max_steps: int
    max_history_images: int | None = None
    system_prompt: str | None = None
    enable_conch: bool = False
    enforce_fixed_iterations: bool = False
    coord_mode: str = "pixel"
    crop_mode: str = "box"
    enable_retrieval_guidance: bool = False
    retrieval_guidance_style: str = "box"
    include_retrieval_thumbnail: bool = True
    include_retrieval_candidate_previews: bool = False
    retrieval_question: str | None = None
    retrieval_encoder_name: str = "plip"
    reasoning_only: bool = False

    trajectory: Trajectory = field(init=False)
    _prompt_builder: PromptBuilder = field(init=False, repr=False)
    _retrieval_observations: dict[int, tuple[str | None, str]] = field(
        init=False, default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        """Initialize trajectory and prompt builder."""
        self.trajectory = Trajectory(
            wsi_path=self.wsi_path,
            question=self.question,
            retrieval_question=self.retrieval_question,
        )
        self._prompt_builder = PromptBuilder(
            enforce_fixed_iterations=self.enforce_fixed_iterations,
            coord_mode=self.coord_mode,
            crop_mode=self.crop_mode,
            enable_retrieval_guidance=self.enable_retrieval_guidance,
            retrieval_guidance_style=self.retrieval_guidance_style,
            include_retrieval_candidate_previews=(
                self.include_retrieval_candidate_previews
            ),
            retrieval_encoder_name=self.retrieval_encoder_name,
            reasoning_only=self.reasoning_only,
        )

    @property
    def current_step(self) -> int:
        """Get the current step number (1-indexed).

        Returns:
            Current step number starting from 1.
        """
        return len(self.trajectory.turns) + 1

    @property
    def is_final_step(self) -> bool:
        """Check if we're at the final step.

        Returns:
            True if current step equals max_steps.
        """
        return self.current_step == self.max_steps

    def set_retrieval_observation(
        self, *, step: int, thumbnail_base64: str | None, candidate_anchors: str
    ) -> None:
        """Record the retrieval guidance shown for one decision step."""
        if step < 1 or step > self.max_steps:
            raise ValueError("retrieval observation step is out of range")
        if not candidate_anchors or (
            self.include_retrieval_thumbnail and not thumbnail_base64
        ):
            raise ValueError(
                "retrieval thumbnail and candidate anchors are required"
            )
        self._retrieval_observations[step] = (thumbnail_base64, candidate_anchors)

    def _retrieval_observation_for_step(
        self, step: int
    ) -> tuple[str | None, str] | None:
        available_steps = [
            saved_step
            for saved_step in self._retrieval_observations
            if saved_step <= step
        ]
        if not available_steps:
            return None
        return self._retrieval_observations[max(available_steps)]

    def add_turn(  # noqa: PLR0913
        self,
        image_base64: str,
        response: StepResponse,
        region: Region | None = None,
        conch_scores: list[float] | None = None,
        read_level: int | None = None,
        read_downsample: float | None = None,
        read_mpp_x: float | None = None,
        read_mpp_y: float | None = None,
        output_scale_factor: float | None = None,
        proposed_response: StepResponse | None = None,
        reflection_response: StepResponse | None = None,
        reflection_decision: str | None = None,
        turn_source: str | None = None,
        problem_crop_recovery: ProblemCropRecovery | None = None,
    ) -> None:
        """Add a navigation turn to the trajectory.

        Args:
            image_base64: Base64-encoded image for this step.
            response: The model's reasoning and action.
            region: The region that was cropped (None for thumbnail).
        """
        turn = Turn(
            step_index=len(self.trajectory.turns),
            image_base64=image_base64,
            response=response,
            region=region,
            conch_scores=conch_scores,
            read_level=read_level,
            read_downsample=read_downsample,
            read_mpp_x=read_mpp_x,
            read_mpp_y=read_mpp_y,
            output_scale_factor=output_scale_factor,
            proposed_response=proposed_response,
            reflection_response=reflection_response,
            reflection_decision=reflection_decision,
            turn_source=turn_source,
            problem_crop_recovery=problem_crop_recovery,
        )
        self.trajectory.turns.append(turn)

        # Set final answer if this was an answer action
        if isinstance(response.action, FinalAnswerAction):
            self.trajectory.final_answer = response.action.answer_text

    def get_messages(
        self,
        thumbnail_base64: str,
        retrieval_thumbnail_base64: str | None = None,
        retrieval_candidate_anchors: str | None = None,
        retrieval_candidate_previews: list[tuple[str, str]] | None = None,
    ) -> list[Message]:
        """Construct the full message history for the LLM.

        Builds a properly formatted conversation with:
        1. System message (navigation instructions)
        2. Initial user message (question + thumbnail)
        3. Alternating assistant/user messages for each turn.

        Important:
            This method returns the conversation in the exact state needed for
            the *next* LLM call. If the most recent turn was a crop, it appends
            a user message containing the resulting crop image so the model can
            decide the next action. If the most recent turn was an answer (or
            the step limit is reached), no additional user message is appended.

        Args:
            thumbnail_base64: Base64-encoded thumbnail image.

        Returns:
            List of Messages ready for the LLM provider.
        """
        messages: list[Message] = []

        if self.enable_retrieval_guidance:
            if retrieval_candidate_anchors is None or (
                self.include_retrieval_thumbnail
                and retrieval_thumbnail_base64 is None
            ):
                raise ValueError(
                    "retrieval thumbnail and candidate anchors are required "
                    "when retrieval is enabled"
                )
            if not self._retrieval_observations:
                self.set_retrieval_observation(
                    step=1,
                    thumbnail_base64=retrieval_thumbnail_base64,
                    candidate_anchors=retrieval_candidate_anchors,
                )
            self.set_retrieval_observation(
                step=self.current_step,
                thumbnail_base64=retrieval_thumbnail_base64,
                candidate_anchors=retrieval_candidate_anchors,
            )

        # 1. System message
        messages.append(
            self._prompt_builder.build_system_message(
                system_prompt=self.system_prompt,
                enable_conch=self.enable_conch,
            )
        )

        # 2. Initial user message with question and thumbnail
        initial_images = [thumbnail_base64]
        initial_candidate_anchors = None
        if self.enable_retrieval_guidance:
            initial_retrieval = self._retrieval_observation_for_step(1)
            if initial_retrieval is None:
                raise ValueError("missing retrieval observation for initial step")
            initial_retrieval_thumbnail, initial_candidate_anchors = initial_retrieval
            if initial_retrieval_thumbnail is not None:
                initial_images.append(initial_retrieval_thumbnail)

        messages.append(
            self._prompt_builder.build_user_message(
                question=self.question,
                step=1,
                max_steps=self.max_steps,
                context_images=initial_images,
                retrieval_candidate_anchors=initial_candidate_anchors,
            )
        )

        # 3. Add turns as alternating assistant/user messages.
        #
        # Each stored turn contains the model's response for the current step
        # and (for crop actions) the resulting crop image that should be shown
        # to the model on the next step.
        step = 1
        for turn in self.trajectory.turns:
            # Recovery turns are deliberately serialized as ordinary main-agent
            # assistant actions, followed by the resulting crop observation.
            # turn_source remains trajectory-only audit metadata.
            # Assistant message: reasoning + action for the current step
            messages.append(self._build_assistant_message(turn))

            action = turn.response.action

            # Terminal: model answered, no further user message needed.
            if isinstance(action, FinalAnswerAction):
                break

            # Step guard: a correction crop may consume the final navigation
            # step, but its image must still be appended for force-answer.
            if step >= self.max_steps:
                if (
                    turn.turn_source == "problem_crop_recovery"
                    and isinstance(action, BoundingBoxAction)
                ):
                    messages.append(
                        self._build_user_message_for_turn(
                            turn=turn,
                            step=self.max_steps,
                        )
                    )
                break

            # Crop: append the next user message with the resulting crop image.
            if isinstance(action, (BoundingBoxAction, RetrieveAction)):
                step += 1
                messages.append(
                    self._build_user_message_for_turn(
                        turn=turn,
                        step=step,
                    )
                )
                continue

            # CONCH: append a user message with CONCH scores and current view.
            if isinstance(action, ConchAction):
                step += 1
                messages.append(
                    self._build_user_message_for_conch_turn(
                        turn=turn,
                        step=step,
                    )
                )

        if retrieval_candidate_previews:
            if not messages or messages[-1].role != "user":
                raise ValueError(
                    "candidate previews require a current user observation"
                )
            messages[-1] = self._append_candidate_previews(
                messages[-1], retrieval_candidate_previews
            )

        # Apply image pruning if configured
        if self.max_history_images is not None:
            messages = self._apply_image_pruning(messages, thumbnail_base64)

        return messages

    @staticmethod
    def _append_candidate_previews(
        message: Message,
        previews: list[tuple[str, str]],
    ) -> Message:
        """Append ephemeral, coordinate-linked previews to the current turn."""
        content = [
            *message.content,
            MessageContent(
                type="text",
                text="Visual previews for the candidate anchors:",
            ),
        ]
        for index, (anchor, image_base64) in enumerate(previews, start=1):
            content.extend(
                [
                    MessageContent(
                        type="text",
                        text=f"Candidate {anchor}:",
                    ),
                    MessageContent(
                        type="image",
                        image_base64=image_base64,
                        media_type="image/jpeg",
                    ),
                ]
            )
        return Message(role=message.role, content=content)

    def _build_assistant_message(self, turn: Turn) -> Message:
        """Build assistant message from a turn.

        Args:
            turn: The turn to build message from.

        Returns:
            Message with role='assistant'.
        """
        # Format the assistant response as text
        action = turn.response.action
        action_text = format_action_for_prompt(
            action,
            coord_mode=self.coord_mode,
            crop_mode=self.crop_mode,
        )

        parts = [f"Reasoning: {turn.response.reasoning}"]
        if turn.response.evidence_need is not None:
            parts.append(f"Evidence Need: {turn.response.evidence_need}")
        parts.append(f"Action: {action_text}")
        text = "\n\n".join(parts)

        return Message(
            role="assistant",
            content=[MessageContent(type="text", text=text)],
        )

    def _user_observation_content(
        self, *, step: int, observation_image: str
    ) -> tuple[list[str], str | None]:
        context_images = [observation_image]
        candidate_anchors = None
        if self.enable_retrieval_guidance:
            retrieval = self._retrieval_observation_for_step(step)
            if retrieval is None:
                raise ValueError(f"missing retrieval observation for step {step}")
            retrieval_thumbnail, candidate_anchors = retrieval
            if retrieval_thumbnail is not None:
                context_images.append(retrieval_thumbnail)
        return context_images, candidate_anchors

    def _build_user_message_for_turn(self, turn: Turn, step: int) -> Message:
        """Build user message for a subsequent turn.

        Args:
            turn: The turn containing the crop image.
            step: The step number (1-indexed).

        Returns:
            Message with role='user' containing crop image.
        """
        # Format region string if available
        last_region = None
        if turn.region is not None:
            r = turn.region
            last_region = f"({r.x}, {r.y}, {r.width}, {r.height})"

        context_images, candidate_anchors = self._user_observation_content(
            step=step, observation_image=turn.image_base64
        )

        message = self._prompt_builder.build_user_message(
            question=self.question,
            step=step,
            max_steps=self.max_steps,
            context_images=context_images,
            last_region=last_region,
            retrieval_candidate_anchors=candidate_anchors,
        )
        recovery = turn.problem_crop_recovery
        if (
            recovery is None
            or recovery.status != "advice"
            or not recovery.assessment_reasoning
        ):
            return message

        first = message.content[0]
        if first.type != "text" or first.text is None:
            raise ValueError("Expected navigation user message to start with text")
        advice_text = (
            f"{first.text}\n\n"
            f"Another agent thinks: {recovery.assessment_reasoning}\n\n"
            "What do you think?"
        )
        return Message(
            role="user",
            content=[
                MessageContent(type="text", text=advice_text),
                *message.content[1:],
            ],
        )


    def _build_user_message_for_conch_turn(self, turn: Turn, step: int) -> Message:
        action = turn.response.action
        if not isinstance(action, ConchAction):
            raise TypeError(f"Expected ConchAction, got {type(action).__name__}")

        if not self.enable_conch:
            conch_summary = (
                "CONCH is disabled for this run. Do not request conch; choose "
                "crop(...) or answer(...)."
            )
        else:
            conch_scores = turn.conch_scores
            if conch_scores is None or len(conch_scores) != len(action.hypotheses):
                conch_summary = "CONCH scores unavailable."
            else:
                lines = ["CONCH similarity scores (higher = more similar):"]
                for hypothesis, score in zip(
                    action.hypotheses, conch_scores, strict=True
                ):
                    lines.append(f"- {hypothesis}: {score:.4f}")
                conch_summary = "\n".join(lines)

        last_region = None
        if turn.region is not None:
            r = turn.region
            last_region = f"({r.x}, {r.y}, {r.width}, {r.height})"

        context_images, candidate_anchors = self._user_observation_content(
            step=step, observation_image=turn.image_base64
        )

        msg = self._prompt_builder.build_user_message(
            question=self.question,
            step=step,
            max_steps=self.max_steps,
            context_images=context_images,
            last_region=last_region,
            retrieval_candidate_anchors=candidate_anchors,
        )

        if (
            not msg.content
            or msg.content[0].type != "text"
            or msg.content[0].text is None
        ):
            raise ValueError("Expected user message to start with text content")
        new_content: list[MessageContent] = [
            MessageContent(
                type="text",
                text=f"{conch_summary}\n\n{msg.content[0].text}",
            ),
            *msg.content[1:],
        ]
        return Message(role=msg.role, content=new_content)

    def _apply_image_pruning(
        self,
        messages: list[Message],
        thumbnail_base64: str,
    ) -> list[Message]:
        """Apply image pruning to keep context window manageable.

        Keeps:
        - Thumbnail (always, in first user message)
        - Last N crop images (where N = max_history_images)

        Replaces pruned images with placeholder text.

        Args:
            messages: List of messages to prune.
            thumbnail_base64: Thumbnail to always keep.

        Returns:
            Pruned message list.
        """
        if self.max_history_images is None:
            return messages

        user_message_indices = [
            i for i, msg in enumerate(messages) if msg.role == "user"
        ]
        if not user_message_indices:
            return messages

        # First user message always contains the thumbnail; never prune it.
        crop_user_message_indices = user_message_indices[1:]
        if len(crop_user_message_indices) <= self.max_history_images:
            return messages

        indices_to_prune = set(crop_user_message_indices[: -self.max_history_images])

        pruned_messages: list[Message] = []
        # 0-based index among user messages (0 = thumbnail prompt; 1+ = crop prompts)
        user_msg_index = 0

        for i, msg in enumerate(messages):
            if msg.role != "user":
                pruned_messages.append(msg)
                continue

            if user_msg_index == 0:
                pruned_messages.append(msg)
                user_msg_index += 1
                continue

            if i in indices_to_prune:
                pruned_messages.append(
                    self._prune_images_from_message(msg, user_msg_index)
                )
            else:
                pruned_messages.append(msg)

            user_msg_index += 1

        return pruned_messages

    def _prune_images_from_message(self, msg: Message, step_index: int) -> Message:
        """Replace images in a message with placeholder text.

        Args:
            msg: Message to prune images from.
            step_index: Step index for placeholder text.

        Returns:
            New message with images replaced by placeholder.
        """
        new_content: list[MessageContent] = []

        for content in msg.content:
            if content.type == "image":
                # Replace with placeholder text
                placeholder = (
                    f"[Image from Step {step_index + 1} removed to save context]"
                )
                new_content.append(MessageContent(type="text", text=placeholder))
            else:
                new_content.append(content)

        return Message(role=msg.role, content=new_content)
