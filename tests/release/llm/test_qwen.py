"Tests for stager.llm.qwen_client module."

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from stager.config import Settings
from stager.llm.protocol import (
    LLMError,
    LLMParseError,
    Message,
    MessageContent,
    TokenUsage,
)
from stager.llm.qwen_client import (
    QwenProvider,
    _allows_generic_crop_fallback_from_env,
    _build_qwen_extra_body,
    _build_qwen_response_format,
    _calculate_qwen_usage_and_cost,
    _messages_to_qwen_chat,
    _parse_qwen_step_response,
    _record_qwen_raw_output,
)


@pytest.fixture
def test_settings() -> Settings:
    """Create test settings for the self-hosted Qwen provider."""
    return Settings(
        QWEN_API_KEY="test-qwen-key",
        QWEN_BASE_URL="http://localhost:8000/v1",
        QWEN_RPM=1000,
        QWEN_USE_RESPONSE_FORMAT=True,
        QWEN_USE_GUIDED_JSON=True,
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def sample_messages() -> list[Message]:
    """Create sample multimodal messages for Qwen."""
    return [
        Message(
            role="system",
            content=[MessageContent(type="text", text="You are a pathologist.")],
        ),
        Message(
            role="user",
            content=[
                MessageContent(type="text", text="What do you see?"),
                MessageContent(
                    type="image",
                    image_base64="base64data...",
                    media_type="image/jpeg",
                ),
            ],
        ),
    ]


class TestQwenStructuredOutput:
    """Tests for Qwen/vLLM structured output request helpers."""

    def test_response_format_can_use_json_schema(self) -> None:
        """Qwen can request schema-aware response_format from compatible servers."""
        response_format = _build_qwen_response_format(use_json_schema=True)

        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["name"] == "StepResponse"
        assert response_format["json_schema"]["strict"] is True
        assert "action" in response_format["json_schema"]["schema"]["properties"]

    def test_reasoning_only_schema_excludes_bbox_fields(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True, reasoning_only=True
        )
        schema = response_format["json_schema"]["schema"]
        action = schema["properties"]["action"]
        assert action["properties"]["action_type"]["enum"] == [
            "retrieve", "answer"
        ]
        assert set(action["properties"]) == {"action_type", "answer_text"}
        assert "evidence_need" in schema["required"]

    def test_static_reasoning_schema_allows_answer_only(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True,
            reasoning_only=True,
            answer_only=True,
        )
        action = response_format["json_schema"]["schema"]["properties"]["action"]
        assert action["properties"]["action_type"]["enum"] == ["answer"]

    def test_numeric_choice_schema_requires_digits(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True,
            answer_schema_variant="numeric_choice",
            reasoning_only=True,
        )
        answer_text = (
            response_format["json_schema"]["schema"]["properties"]["action"]
            ["properties"]["answer_text"]
        )
        assert answer_text["pattern"] == "^[0-9]+$"

    def test_numeric_choice_parser_rejects_braces(self) -> None:
        output = json.dumps({
            "reasoning": "Enough evidence to answer.",
            "evidence_need": None,
            "action": {"action_type": "answer", "answer_text": "{{"},
        })
        with pytest.raises(LLMParseError, match="numeric option"):
            _parse_qwen_step_response(
                output_text=output,
                model="OpenGVLab/InternVL3-38B",
                token_usage=TokenUsage(
                    prompt_tokens=1, completion_tokens=1, total_tokens=2, cost_usd=0
                ),
                reasoning_only=True,
                answer_schema_variant="numeric_choice",
            )

    def test_numeric_choice_parser_accepts_digits(self) -> None:
        output = json.dumps({
            "reasoning": "Enough evidence to answer.",
            "evidence_need": None,
            "action": {"action_type": "answer", "answer_text": "5"},
        })
        response = _parse_qwen_step_response(
            output_text=output,
            model="OpenGVLab/InternVL3-38B",
            token_usage=TokenUsage(
                prompt_tokens=1, completion_tokens=1, total_tokens=2, cost_usd=0
            ),
            reasoning_only=True,
            answer_schema_variant="numeric_choice",
        )
        assert response.action.answer_text == "5"

    def test_numeric_choice_parser_leaves_other_models_unchanged(self) -> None:
        output = json.dumps({
            "reasoning": "Enough evidence to answer.",
            "evidence_need": None,
            "action": {"action_type": "answer", "answer_text": "{{"},
        })
        response = _parse_qwen_step_response(
            output_text=output,
            model="Qwen/Qwen3-VL-8B-Instruct",
            token_usage=TokenUsage(
                prompt_tokens=1, completion_tokens=1, total_tokens=2, cost_usd=0
            ),
            reasoning_only=True,
            answer_schema_variant="numeric_choice",
        )
        assert response.action.answer_text == "{{"

    def test_reasoning_only_retrieve_is_parsed(self) -> None:
        output = json.dumps({
            "reasoning": "Current evidence / observation: glands. Current hypothesis + uncertainty: uncertain. Next discriminative evidence: cribriform architecture.",
            "evidence_need": "cribriform glands with nuclear atypia",
            "action": {"action_type": "retrieve", "answer_text": None},
        })
        response = _parse_qwen_step_response(
            output_text=output,
            model="Qwen/Qwen3-VL-8B-Instruct",
            token_usage=TokenUsage(
                prompt_tokens=1, completion_tokens=1, total_tokens=2, cost_usd=0
            ),
            require_evidence_need=True,
            reasoning_only=True,
        )
        assert response.action.action_type == "retrieve"
        assert response.evidence_need == "cribriform glands with nuclear atypia"

    def test_response_format_can_fall_back_to_json_object(self) -> None:
        """Existing JSON-object mode remains available for non-vLLM gateways."""
        assert _build_qwen_response_format(use_json_schema=False) == {
            "type": "json_object"
        }

    def test_discrete_schema_requires_direction_and_zoom(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True,
            coord_mode="center_ratio",
            crop_mode="flex_pixel",
            include_evidence_need=True,
            include_spatial_intent=True,
        )
        schema = response_format["json_schema"]["schema"]
        action = schema["properties"]["action"]

        assert "direction" in action["required"]
        assert "zoom" in action["required"]
        assert "up_right" in action["properties"]["direction"]["enum"]
        assert action["properties"]["zoom"]["enum"] == [
            "none",
            "in",
            "out",
            None,
        ]

    def test_discrete_mode_parses_crop_spatial_intent(self) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )
        output = json.dumps(
            {
                "reasoning": "Inspect the upper-right tumor edge",
                "evidence_need": "Infiltrative glands at the tumor edge",
                "action": {
                    "action_type": "crop",
                    "direction": "up_right",
                    "zoom": "in",
                    "center_x_ratio": 0.72,
                    "center_y_ratio": 0.26,
                    "width": 2048,
                    "height": 2048,
                },
            }
        )

        response = _parse_qwen_step_response(
            output_text=output,
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            require_evidence_need=True,
            require_spatial_intent=True,
        )

        assert response.action.action_type == "crop"
        assert response.action.direction == "up_right"
        assert response.action.zoom == "in"

    def test_discrete_mode_rejects_crop_without_spatial_intent(self) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )
        output = json.dumps(
            {
                "reasoning": "Inspect another field",
                "evidence_need": "Atypical glands",
                "action": {
                    "action_type": "crop",
                    "center_x_ratio": 0.5,
                    "center_y_ratio": 0.5,
                    "width": 2048,
                    "height": 2048,
                },
            }
        )

        with pytest.raises(LLMParseError, match="direction and zoom"):
            _parse_qwen_step_response(
                output_text=output,
                model="Qwen3-VL-8B-Instruct",
                token_usage=usage,
                require_evidence_need=True,
                require_spatial_intent=True,
            )

    def test_extra_body_json_parses_to_request_object(self) -> None:
        """Provider-specific request controls can be passed through to vLLM."""
        assert _build_qwen_extra_body(
            '{"chat_template_kwargs":{"enable_thinking":false}}'
        ) == {"chat_template_kwargs": {"enable_thinking": False}}

    def test_extra_body_json_must_be_object(self) -> None:
        """Invalid extra body config fails before making the API request."""
        with pytest.raises(LLMError) as exc_info:
            _build_qwen_extra_body("[1, 2, 3]")

        assert "must decode to a JSON object" in str(exc_info.value)

    def test_qwen_prompt_keeps_schema_as_server_compatibility_guard(
        self, sample_messages: list[Message]
    ) -> None:
        """Qwen receives schema in the prompt because some vLLM fields vary."""
        chat_messages = _messages_to_qwen_chat(sample_messages)

        assert '"properties"' in chat_messages[0]["content"]


class TestQwenEvidenceNeed:
    def test_evidence_need_schema_is_opt_in(self) -> None:
        baseline = _build_qwen_response_format(use_json_schema=True)
        evidence = _build_qwen_response_format(
            use_json_schema=True,
            include_evidence_need=True,
        )

        baseline_schema = baseline["json_schema"]["schema"]
        evidence_schema = evidence["json_schema"]["schema"]
        assert "evidence_need" not in baseline_schema["properties"]
        assert "evidence_need" not in baseline_schema["required"]
        assert "evidence_need" in evidence_schema["properties"]
        assert "evidence_need" in evidence_schema["required"]

    def test_evidence_need_crop_is_strictly_parsed(self) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )
        output = json.dumps(
            {
                "reasoning": "Need a discriminating field",
                "evidence_need": "Keratinization and intercellular bridges",
                "action": {
                    "action_type": "crop",
                    "center_x_ratio": 0.5,
                    "center_y_ratio": 0.5,
                    "width": 4096,
                    "height": 4096,
                },
            }
        )

        response = _parse_qwen_step_response(
            output_text=output,
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            require_evidence_need=True,
        )

        assert response.evidence_need == "Keratinization and intercellular bridges"

    def test_evidence_need_mode_rejects_missing_crop_field(self) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )
        output = json.dumps(
            {
                "reasoning": "Need a discriminating field",
                "action": {
                    "action_type": "crop",
                    "center_x_ratio": 0.5,
                    "center_y_ratio": 0.5,
                    "width": 4096,
                    "height": 4096,
                },
            }
        )

        with pytest.raises(LLMParseError, match="evidence_need"):
            _parse_qwen_step_response(
                output_text=output,
                model="Qwen3-VL-8B-Instruct",
                token_usage=usage,
                require_evidence_need=True,
            )

    def test_evidence_need_mode_ignores_non_null_field_for_answer(self) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )
        output = json.dumps(
            {
                "reasoning": "Evidence is sufficient",
                "evidence_need": "More tumor",
                "action": {"action_type": "answer", "answer_text": "2"},
            }
        )

        response = _parse_qwen_step_response(
            output_text=output,
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            require_evidence_need=True,
        )
        assert response.action.action_type == "answer"
        assert response.action.answer_text == "2"
        assert response.evidence_need is None

    def test_evidence_need_mode_accepts_null_for_answer(self) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )
        output = json.dumps(
            {
                "reasoning": "Evidence is sufficient",
                "evidence_need": None,
                "action": {"action_type": "answer", "answer_text": "2"},
            }
        )

        response = _parse_qwen_step_response(
            output_text=output,
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            require_evidence_need=True,
        )
        assert response.action.action_type == "answer"
        assert response.evidence_need is None

    @pytest.mark.parametrize(("answer", "expected"), [("10", "10"), (10, "10")])
    def test_evidence_need_mode_accepts_bare_benchmark_answer(
        self, answer: str | int, expected: str
    ) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        response = _parse_qwen_step_response(
            output_text=json.dumps({"answer": answer}),
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            require_evidence_need=True,
        )

        assert response.reasoning == "Final answer selected."
        assert response.evidence_need is None
        assert response.action.action_type == "answer"
        assert response.action.answer_text == expected

    def test_other_modes_reject_bare_benchmark_answer(self) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        with pytest.raises(LLMParseError, match="Failed to parse StepResponse"):
            _parse_qwen_step_response(
                output_text='{"answer": "10"}',
                model="Qwen3-VL-8B-Instruct",
                token_usage=usage,
            )

    def test_evidence_need_mode_rejects_bare_answer_with_extra_fields(self) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        with pytest.raises(LLMParseError, match="Failed to parse StepResponse"):
            _parse_qwen_step_response(
                output_text='{"answer": "10", "note": "extra"}',
                model="Qwen3-VL-8B-Instruct",
                token_usage=usage,
                require_evidence_need=True,
            )

    def test_evidence_need_mode_accepts_more_than_twenty_words(self) -> None:
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )
        output = json.dumps(
            {
                "reasoning": "Need a discriminating field",
                "evidence_need": " ".join(["feature"] * 21),
                "action": {
                    "action_type": "crop",
                    "center_x_ratio": 0.5,
                    "center_y_ratio": 0.5,
                    "width": 4096,
                    "height": 4096,
                },
            }
        )

        response = _parse_qwen_step_response(
            output_text=output,
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            require_evidence_need=True,
        )
        assert response.evidence_need == " ".join(["feature"] * 21)


class TestQwenProviderGenerate:
    """Tests for QwenProvider.generate_response."""

    @pytest.mark.asyncio
    async def test_request_uses_json_schema_response_format_when_enabled(
        self,
        test_settings: Settings,
        sample_messages: list[Message],
    ) -> None:
        """Provider sends vLLM-supported structured-output controls."""
        provider = QwenProvider(settings=test_settings)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = (
            '{"reasoning": "Need a closer look", '
            '"action": {"action_type": "crop", '
            '"x": 100, "y": 200, "width": 300, "height": 400, '
            '"answer_text": null, "hypotheses": null}}'
        )
        mock_response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)

        with patch.object(
            provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.return_value = mock_response

            result = await provider.generate_response(sample_messages)

        assert result.step_response.action.action_type == "crop"
        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs["response_format"]["type"] == "json_schema"
        assert "max_tokens" not in call_kwargs
        assert "extra_body" not in call_kwargs

    @pytest.mark.asyncio
    async def test_item_override_disables_structured_output_and_enables_fallback(
        self,
        test_settings: Settings,
        sample_messages: list[Message],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """PANDA discrete mode can use the legacy unstructured Qwen path."""
        monkeypatch.setenv("QWEN_SFT_ALLOW_GENERIC_CROP_FALLBACK", "1")
        provider = QwenProvider(
            settings=test_settings,
            coord_mode="center_ratio",
            crop_mode="flex_pixel",
            require_evidence_need=True,
            require_spatial_intent=True,
            disable_structured_output=True,
        )

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = (
            "Reasoning: Inspect a separate tumor field.\n"
            "Evidence Need: Gleason growth pattern in viable tumor.\n"
            "Action: crop(direction=down, zoom=in, center_x_ratio=0.617, "
            "center_y_ratio=0.952, width=4096, height=4096)"
        )
        mock_response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)

        with patch.object(
            provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.return_value = mock_response
            result = await provider.generate_response(sample_messages)

        call_kwargs = mock_create.call_args.kwargs
        assert "response_format" not in call_kwargs
        assert result.step_response.evidence_need == (
            "Gleason growth pattern in viable tumor."
        )
        assert result.step_response.action.action_type == "crop"
        assert result.step_response.action.direction == "down"
        assert result.step_response.action.zoom == "in"

    @pytest.mark.asyncio
    async def test_model_io_logging_writes_request_and_response(
        self,
        test_settings: Settings,
        sample_messages: list[Message],
        tmp_path: Path,
    ) -> None:
        """Qwen provider records the API request and raw response when enabled."""
        provider = QwenProvider(
            settings=test_settings,
            log_model_io=True,
            model_io_log_dir=str(tmp_path),
        )

        raw_output = (
            '{"reasoning": "Need a closer look", '
            '"action": {"action_type": "crop", '
            '"x": 100, "y": 200, "width": 300, "height": 400, '
            '"answer_text": null, "hypotheses": null}}'
        )
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = raw_output
        mock_response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)
        mock_response.model_dump.return_value = {
            "choices": [{"message": {"content": raw_output}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

        with patch.object(
            provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.return_value = mock_response

            await provider.generate_response(sample_messages)

        record = json.loads((tmp_path / "model_io.jsonl").read_text())
        call_kwargs = mock_create.call_args.kwargs
        assert record["provider"] == "qwen"
        assert record["api"] == "chat.completions.create"
        assert record["request"] == call_kwargs
        assert record["response"]["choices"][0]["message"]["content"] == raw_output
        assert record["error"] is None

    @pytest.mark.asyncio
    async def test_request_passes_extra_body_when_configured(
        self,
        test_settings: Settings,
        sample_messages: list[Message],
    ) -> None:
        """Chat-template controls pass through to the model server."""
        settings = test_settings.model_copy(
            update={
                "QWEN_USE_RESPONSE_FORMAT": False,
                "QWEN_USE_GUIDED_JSON": False,
                "QWEN_EXTRA_BODY_JSON": (
                    '{"chat_template_kwargs":{"enable_thinking":true}}'
                ),
            }
        )
        provider = QwenProvider(settings=settings)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[
            0
        ].message.content = "reasoning: enough evidence\naction: answer(3)"
        mock_response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)

        with patch.object(
            provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.return_value = mock_response

            await provider.generate_response(sample_messages)

        assert mock_create.call_args.kwargs["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": True}
        }

    @pytest.mark.asyncio
    async def test_request_can_use_optional_max_tokens(
        self,
        test_settings: Settings,
        sample_messages: list[Message],
    ) -> None:
        """Optional max_tokens is forwarded when explicitly configured."""
        settings = test_settings.model_copy(update={"QWEN_MAX_TOKENS": 2048})
        provider = QwenProvider(settings=settings)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = (
            '{"reasoning": "Need a closer look", '
            '"action": {"action_type": "crop", '
            '"x": 100, "y": 200, "width": 300, "height": 400, '
            '"answer_text": null, "hypotheses": null}}'
        )
        mock_response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)

        with patch.object(
            provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.return_value = mock_response

            await provider.generate_response(sample_messages)

        assert mock_create.call_args.kwargs["max_tokens"] == 2048

    @pytest.mark.asyncio
    async def test_raw_output_is_logged_when_enabled(
        self,
        test_settings: Settings,
        sample_messages: list[Message],
        tmp_path: Path,
    ) -> None:
        """Raw Qwen output is appended to the configured JSONL file."""
        log_path = tmp_path / "qwen_raw_outputs.jsonl"
        settings = test_settings.model_copy(
            update={
                "QWEN_LOG_RAW_OUTPUTS": True,
                "QWEN_RAW_OUTPUT_LOG_PATH": str(log_path),
            }
        )
        provider = QwenProvider(settings=settings)

        raw_output = (
            '{"reasoning": "Need a closer look", '
            '"action": {"action_type": "crop", '
            '"x": 100, "y": 200, "width": 300, "height": 400, '
            '"answer_text": null, "hypotheses": null}}'
        )
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = raw_output
        mock_response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)

        with patch.object(
            provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.return_value = mock_response

            await provider.generate_response(sample_messages)

        record = json.loads(log_path.read_text(encoding="utf-8"))
        assert record["raw_output"] == raw_output


class TestQwenOpenAIConsistency:
    """Tests for behavior intentionally aligned with the OpenAI provider."""

    def test_structured_parsing_does_not_use_text_fallback(self) -> None:
        """Structured Qwen mode should fail like OpenAI when JSON is invalid."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        with pytest.raises(LLMParseError) as exc_info:
            _parse_qwen_step_response(
                output_text="reasoning: enough evidence\naction: answer(3)",
                model="Qwen/Qwen3.5-35B-A3B",
                token_usage=usage,
            )

        assert "Failed to parse JSON" in str(exc_info.value)

    def test_legacy_parsing_can_use_text_fallback(self) -> None:
        """Fallback remains available only for non-structured legacy Qwen mode."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        response = _parse_qwen_step_response(
            output_text="reasoning: enough evidence\naction: answer(3)",
            model="Qwen/Qwen3.5-35B-A3B",
            token_usage=usage,
            allow_text_fallback=True,
        )

        assert response.action.action_type == "answer"
        assert response.action.answer_text == "3"

    def test_internvl_parses_markdown_fenced_json(self) -> None:
        """InternVL may wrap an otherwise valid response in a JSON fence."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        response = _parse_qwen_step_response(
            output_text=(
                "```json\n"
                '{"reasoning":"enough evidence","action":'
                '{"action_type":"answer","answer_text":"3"}}\n'
                "```"
            ),
            model="OpenGVLab/InternVL3-38B",
            token_usage=usage,
        )

        assert response.action.action_type == "answer"
        assert response.action.answer_text == "3"

    def test_markdown_fenced_json_remains_invalid_for_other_models(self) -> None:
        """The model-specific fence compatibility must not change other models."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        with pytest.raises(LLMParseError, match="Failed to parse JSON"):
            _parse_qwen_step_response(
                output_text=(
                    "```json\n"
                    '{"reasoning":"enough evidence","action":'
                    '{"action_type":"answer","answer_text":"3"}}\n'
                    "```"
                ),
                model="Qwen3-VL-8B-Instruct",
                token_usage=usage,
            )

    def test_legacy_parsing_handles_pixel_box_crop_by_default(self) -> None:
        """Default fallback crop parsing preserves the original pixel-box behavior."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        response = _parse_qwen_step_response(
            output_text=(
                "Reasoning: Need a clearer diagnostic region.\n\n"
                "Action: crop(x=100, y=200, width=300, height=400)"
            ),
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            allow_text_fallback=True,
        )

        assert response.action.action_type == "crop"
        assert response.action.x == 100
        assert response.action.y == 200
        assert response.action.width == 300
        assert response.action.height == 400

    def test_evidence_need_mode_parses_legacy_crop_sections(self) -> None:
        """Evidence mode recovers its short field from legacy text output."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        response = _parse_qwen_step_response(
            output_text=(
                "Reasoning: The tumor remains difficult to classify.\n\n"
                "Evidence Need: High-resolution view of mitotic figures and "
                "nuclear atypia.\n\n"
                "Action: crop(center_x_ratio=0.727, center_y_ratio=0.399, "
                "width=1000, height=1000)"
            ),
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            allow_text_fallback=True,
            allow_generic_crop_fallback=True,
            require_evidence_need=True,
        )

        assert response.reasoning == "The tumor remains difficult to classify."
        assert response.evidence_need == (
            "High-resolution view of mitotic figures and nuclear atypia."
        )
        assert response.action.action_type == "crop"
        assert response.action.center_x_ratio == 0.727
        assert response.action.center_y_ratio == 0.399

    def test_evidence_need_mode_rejects_legacy_crop_without_field(self) -> None:
        """Strict evidence validation still applies to fallback crop output."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        with pytest.raises(LLMParseError, match="evidence_need"):
            _parse_qwen_step_response(
                output_text=(
                    "Reasoning: Need another region.\n\n"
                    "Action: crop(center_x_ratio=0.5, center_y_ratio=0.5, "
                    "width=1000, height=1000)"
                ),
                model="Qwen3-VL-8B-Instruct",
                token_usage=usage,
                allow_text_fallback=True,
                allow_generic_crop_fallback=True,
                require_evidence_need=True,
            )

    def test_evidence_need_mode_parses_legacy_answer_with_null(self) -> None:
        """A legacy final answer may explicitly emit a null evidence need."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        response = _parse_qwen_step_response(
            output_text=(
                "Reasoning: The available evidence supports option 4.\n\n"
                "Evidence Need: null\n\n"
                "Action: answer(4)"
            ),
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            allow_text_fallback=True,
            require_evidence_need=True,
        )

        assert response.evidence_need is None
        assert response.action.action_type == "answer"
        assert response.action.answer_text == "4"

    def test_legacy_parsing_does_not_handle_center_pixel_flex_crop_by_default(
        self,
    ) -> None:
        """Generic crop fallback remains opt-in to preserve expert-vqa behavior."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        response = _parse_qwen_step_response(
            output_text=(
                "Reasoning: Need a clearer diagnostic region.\n\n"
                "Action: crop(center_x=24981, center_y=11501, "
                "width=5000, height=5000)"
            ),
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            allow_text_fallback=True,
        )

        assert response.action.action_type == "answer"
        assert response.action.answer_text == (
            "crop(center_x=24981, center_y=11501, width=5000, height=5000)"
        )

    def test_legacy_parsing_handles_center_pixel_flex_crop_when_enabled(
        self,
    ) -> None:
        """TCGA can opt in to generic ablation crop action parsing."""
        usage = TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        )

        response = _parse_qwen_step_response(
            output_text=(
                "Reasoning: Need a clearer diagnostic region.\n\n"
                "Action: crop(center_x=24981, center_y=11501, "
                "width=5000, height=5000)"
            ),
            model="Qwen3-VL-8B-Instruct",
            token_usage=usage,
            allow_text_fallback=True,
            allow_generic_crop_fallback=True,
        )

        assert response.action.action_type == "crop"
        assert response.action.center_x == 24981
        assert response.action.center_y == 11501
        assert response.action.width == 5000
        assert response.action.height == 5000

    def test_missing_usage_raises_like_openai(self) -> None:
        """Qwen should not silently record zero tokens when usage is absent."""
        with pytest.raises(LLMError) as exc_info:
            _calculate_qwen_usage_and_cost(
                response_usage=None,
                model="Qwen/Qwen3.5-35B-A3B",
            )

        assert "missing usage data" in str(exc_info.value)

    def test_none_usage_counts_raise_like_openai(self) -> None:
        """Qwen should reject partial usage data instead of coercing to zero."""
        with pytest.raises(LLMError) as exc_info:
            _calculate_qwen_usage_and_cost(
                response_usage=MagicMock(prompt_tokens=None, completion_tokens=5),
                model="Qwen/Qwen3.5-35B-A3B",
            )

        assert "None token counts" in str(exc_info.value)


class TestQwenGenericCropFallbackEnv:
    """Tests for benchmark-specific generic crop fallback gating."""

    @pytest.mark.parametrize("benchmark_name", ["tcga", "gtex"])
    def test_tcga_and_gtex_allow_generic_crop_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        benchmark_name: str,
    ) -> None:
        monkeypatch.setenv("BENCHMARK_NAME", benchmark_name)

        assert _allows_generic_crop_fallback_from_env() is True

    def test_panda_does_not_allow_generic_crop_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("BENCHMARK_NAME", "panda")

        assert _allows_generic_crop_fallback_from_env() is False

    def test_missing_benchmark_name_does_not_allow_generic_crop_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("BENCHMARK_NAME", raising=False)
        monkeypatch.delenv("QWEN_SFT_ALLOW_GENERIC_CROP_FALLBACK", raising=False)

        assert _allows_generic_crop_fallback_from_env() is False

    def test_sft_switch_allows_generic_crop_fallback_for_any_subset(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("BENCHMARK_NAME", "panda")
        monkeypatch.setenv("QWEN_SFT_ALLOW_GENERIC_CROP_FALLBACK", "1")

        assert _allows_generic_crop_fallback_from_env() is True

    def test_disabled_sft_switch_does_not_override_subset_gate(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("BENCHMARK_NAME", "panda")
        monkeypatch.setenv("QWEN_SFT_ALLOW_GENERIC_CROP_FALLBACK", "0")

        assert _allows_generic_crop_fallback_from_env() is False


class TestQwenRawOutputRecording:
    """Tests for raw Qwen output debug storage."""

    def test_record_qwen_raw_output_appends_jsonl(
        self,
        tmp_path: Path,
    ) -> None:
        """Raw output records are stored as JSONL for later inspection."""
        log_path = tmp_path / "nested" / "raw.jsonl"

        _record_qwen_raw_output(
            output_text='{"reasoning": "raw"}',
            model="Qwen/Qwen3.5-35B-A3B",
            token_usage=TokenUsage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                cost_usd=0.0,
            ),
            raw_output_log_path=str(log_path),
        )

        record = json.loads(log_path.read_text(encoding="utf-8"))
        assert record["model"] == "Qwen/Qwen3.5-35B-A3B"
        assert record["raw_output"] == '{"reasoning": "raw"}'
        assert record["prompt_tokens"] == 10


class TestQwenAblationSchemas:
    def test_response_format_uses_ratio_crop_fields(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True,
            coord_mode="ratio",
            crop_mode="box",
        )
        props = response_format["json_schema"]["schema"]["properties"]["action"][
            "properties"
        ]

        assert "x_ratio" in props
        assert "width_ratio" in props
        assert "x" not in props
        assert "width" not in props

    def test_response_format_uses_fixed_fov_crop_fields(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True,
            coord_mode="pixel",
            crop_mode="fixed_fov",
        )
        props = response_format["json_schema"]["schema"]["properties"]["action"][
            "properties"
        ]

        assert "center_x" in props
        assert "center_y" in props
        assert "fov_size" in props
        assert "width" not in props

    def test_response_format_uses_center_ratio_fixed_fov_fields(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True,
            coord_mode="center_ratio",
            crop_mode="fixed_fov",
        )
        props = response_format["json_schema"]["schema"]["properties"]["action"][
            "properties"
        ]

        assert "center_x_ratio" in props
        assert "center_y_ratio" in props
        assert "fov_size" in props
        assert "width" not in props
        assert "height" not in props
        assert "center_x" not in props
        assert "center_y" not in props

    def test_response_format_uses_center_pixel_flex_pixel_fields(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True,
            coord_mode="center_pixel",
            crop_mode="flex_pixel",
        )
        props = response_format["json_schema"]["schema"]["properties"]["action"][
            "properties"
        ]

        assert "center_x" in props
        assert "center_y" in props
        assert "width" in props
        assert "height" in props
        assert "x" not in props
        assert "fov_size" not in props

    def test_response_format_uses_ratio_flex_pixel_fields(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True,
            coord_mode="ratio",
            crop_mode="flex_pixel",
        )
        props = response_format["json_schema"]["schema"]["properties"]["action"][
            "properties"
        ]

        assert "x_ratio" in props
        assert "y_ratio" in props
        assert "width" in props
        assert "height" in props
        assert "width_ratio" not in props

    def test_response_format_uses_center_ratio_flex_pixel_fields(self) -> None:
        response_format = _build_qwen_response_format(
            use_json_schema=True,
            coord_mode="center_ratio",
            crop_mode="flex_pixel",
        )
        props = response_format["json_schema"]["schema"]["properties"]["action"][
            "properties"
        ]

        assert "center_x_ratio" in props
        assert "center_y_ratio" in props
        assert "width" in props
        assert "height" in props
        assert "center_x" not in props
