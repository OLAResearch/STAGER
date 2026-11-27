"""Regression tests for the flattened canonical package layout."""

from __future__ import annotations

import importlib

import pytest


def test_flat_canonical_import_paths_are_available() -> None:
    from stager.agent import GIANTAgent, STAGERAgent
    from stager.agent.runner import GIANTAgent as LegacyAgent
    from stager.baselines.image_answer import BaselineRequest
    from stager.datasets.schemas import BenchmarkItem
    from stager.eval.runner import EvaluationConfig
    from stager.slides.crop_engine import CropEngine
    from stager.slides.level_selector import PyramidLevelSelector
    from stager.slides.primitives import Region
    from stager.slides.reader import WSIReader
    from stager.datasets.trajectories.trajectory_steps import trajectory_paths

    assert GIANTAgent is STAGERAgent is LegacyAgent
    assert BaselineRequest is not None
    assert BenchmarkItem is not None
    assert EvaluationConfig is not None
    assert CropEngine is not None
    assert PyramidLevelSelector is not None
    assert Region is not None
    assert WSIReader is not None
    assert trajectory_paths is not None


@pytest.mark.parametrize(
    "module_name",
    [
        "stager.benchmarks",
        "stager.core",
        "stager.data",
        "stager.geometry",
        "stager.navigation",
        "stager.training_data",
        "stager.wsi",
    ],
)
def test_removed_compatibility_import_paths_are_not_available(module_name: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)
