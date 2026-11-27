"""Tests for stager.agent.trajectory module.

TDD tests for Turn and Trajectory data models following Spec-08.
"""

import json

from stager.agent.trajectory import Trajectory, Turn
from stager.slides.primitives import Region
from stager.llm.protocol import BoundingBoxAction, FinalAnswerAction, StepResponse


class TestTurnModel:
    """Tests for Turn data model."""

    def test_turn_creation_with_crop_action(self) -> None:
        """Test creating a turn with crop action."""
        response = StepResponse(
            reasoning="I see a suspicious region",
            action=BoundingBoxAction(x=100, y=200, width=300, height=400),
        )
        turn = Turn(
            step_index=0,
            image_base64="base64data==",
            response=response,
            region=None,
        )
        assert turn.step_index == 0
        assert turn.image_base64 == "base64data=="
        assert turn.response.reasoning == "I see a suspicious region"
        assert turn.region is None

    def test_turn_creation_with_region(self) -> None:
        """Test creating a turn with a region reference."""
        response = StepResponse(
            reasoning="Zooming in",
            action=BoundingBoxAction(x=50, y=50, width=100, height=100),
        )
        region = Region(x=1000, y=2000, width=500, height=500)
        turn = Turn(
            step_index=1,
            image_base64="cropdata==",
            response=response,
            region=region,
        )
        assert turn.region is not None
        assert turn.region.x == 1000

    def test_turn_serialization(self) -> None:
        """Test that Turn serializes to JSON."""
        response = StepResponse(
            reasoning="Analysis",
            action=FinalAnswerAction(answer_text="Benign"),
        )
        turn = Turn(
            step_index=2,
            image_base64="data==",
            response=response,
        )
        json_str = turn.model_dump_json()
        assert "step_index" in json_str
        assert "Benign" in json_str

    def test_turn_serializes_read_level_metadata(self) -> None:
        """Test that crop read-level metadata is preserved."""
        response = StepResponse(
            reasoning="Zooming",
            action=BoundingBoxAction(x=0, y=0, width=100, height=100),
        )
        turn = Turn(
            step_index=0,
            image_base64="crop==",
            response=response,
            read_level=2,
            read_downsample=4.0,
            read_mpp_x=1.0,
            read_mpp_y=1.0,
            output_scale_factor=0.5,
        )
        parsed = json.loads(turn.model_dump_json())
        assert parsed["read_level"] == 2
        assert parsed["read_downsample"] == 4.0
        assert parsed["read_mpp_x"] == 1.0
        assert parsed["read_mpp_y"] == 1.0
        assert parsed["output_scale_factor"] == 0.5


class TestTrajectoryModel:
    """Tests for Trajectory data model."""

    def test_trajectory_creation(self) -> None:
        """Test creating an empty trajectory."""
        trajectory = Trajectory(
            wsi_path="/path/to/slide.svs",
            question="Is this malignant?",
        )
        assert trajectory.wsi_path == "/path/to/slide.svs"
        assert trajectory.question == "Is this malignant?"
        assert trajectory.turns == []
        assert trajectory.final_answer is None

    def test_trajectory_with_turns(self) -> None:
        """Test trajectory with multiple turns."""
        turn1 = Turn(
            step_index=0,
            image_base64="thumb==",
            response=StepResponse(
                reasoning="Start",
                action=BoundingBoxAction(x=100, y=100, width=200, height=200),
            ),
        )
        turn2 = Turn(
            step_index=1,
            image_base64="crop1==",
            response=StepResponse(
                reasoning="End",
                action=FinalAnswerAction(answer_text="Benign"),
            ),
            region=Region(x=100, y=100, width=200, height=200),
        )
        trajectory = Trajectory(
            wsi_path="/slide.svs",
            question="Diagnosis?",
            turns=[turn1, turn2],
            final_answer="Benign",
        )
        assert len(trajectory.turns) == 2
        assert trajectory.final_answer == "Benign"

    def test_trajectory_serialization_to_json(self) -> None:
        """Test that Trajectory serializes to valid JSON."""
        trajectory = Trajectory(
            wsi_path="/slide.svs",
            question="What is this?",
            turns=[
                Turn(
                    step_index=0,
                    image_base64="thumb==",
                    response=StepResponse(
                        reasoning="Looking",
                        action=BoundingBoxAction(x=0, y=0, width=100, height=100),
                    ),
                ),
            ],
        )
        json_str = trajectory.model_dump_json()
        # Should be valid JSON
        parsed = json.loads(json_str)
        assert parsed["wsi_path"] == "/slide.svs"
        assert len(parsed["turns"]) == 1

    def test_trajectory_serializes_pyramid_metadata(self) -> None:
        """Test that WSI pyramid metadata is preserved."""
        trajectory = Trajectory(
            wsi_path="/slide.svs",
            question="What is this?",
            slide_width=1000,
            slide_height=500,
            level_dimensions=((1000, 500), (500, 250), (250, 125)),
            level_downsamples=(1.0, 2.0, 4.0),
            level_mpp_x=(0.25, 0.5, 1.0),
            level_mpp_y=(0.25, 0.5, 1.0),
            mpp_x=0.25,
            mpp_y=0.25,
        )
        parsed = json.loads(trajectory.model_dump_json())
        assert parsed["level_dimensions"] == [[1000, 500], [500, 250], [250, 125]]
        assert parsed["level_downsamples"] == [1.0, 2.0, 4.0]
        assert parsed["level_mpp_x"] == [0.25, 0.5, 1.0]
        assert parsed["level_mpp_y"] == [0.25, 0.5, 1.0]

    def test_trajectory_deserialization_from_json(self) -> None:
        """Test that Trajectory can be loaded from JSON."""
        json_data = {
            "wsi_path": "/test.svs",
            "question": "Test?",
            "turns": [
                {
                    "step_index": 0,
                    "image_base64": "data==",
                    "response": {
                        "reasoning": "Test",
                        "action": {"action_type": "answer", "answer_text": "Done"},
                    },
                    "region": None,
                }
            ],
            "final_answer": "Done",
        }
        trajectory = Trajectory.model_validate(json_data)
        assert trajectory.wsi_path == "/test.svs"
        assert trajectory.final_answer == "Done"
        assert len(trajectory.turns) == 1
