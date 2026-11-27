"""CLI module for STAGER (Spec-12).

Provides the command-line interface for running STAGER inference,
benchmarks, data downloads, and trajectory visualization.
"""

from __future__ import annotations

from stager.cli.main import Mode, Provider, app

__all__ = ["Mode", "Provider", "app"]
