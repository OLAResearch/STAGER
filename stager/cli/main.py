"""Command-line interface for STAGER.

Run single-slide inference and benchmark evaluations.
"""

from __future__ import annotations

import json
import signal
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer

from stager import __version__
from stager.config import settings
from stager.llm.model_registry import get_default_model
from stager.utils.logging import configure_logging, get_logger

app = typer.Typer(
    name="stager",
    help="STAGER: interactive gigapixel pathology image reasoning",
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


_PAPER_MODE_HELP = (
    "Paper modes include giant_reasoning_only (semantic retrieval), "
    "giant_reasoning_only_fixed_evidence (fixed evidence), "
    "giant (coordinate cropping), and thumbnail (single overview)."
)


class Mode(str, Enum):
    """Evaluation mode."""

    giant = "giant"  # Full agentic navigation
    giant_reasoning_only = "giant_reasoning_only"
    giant_reasoning_only_fixed_evidence = (
        "giant_reasoning_only_fixed_evidence"
    )
    thumbnail = "thumbnail"  # Single thumbnail baseline
    patch = "patch"  # Random patch sampling baseline (CLAM)
    patch_vote = "patch_vote"  # Paper-fidelity patch baseline (30 calls + vote)


class VisualizationMode(str, Enum):
    """Trajectory visualization mode."""

    giant = "giant"
    giant_reasoning_only = "giant_reasoning_only"
    giant_reasoning_only_fixed_evidence = (
        "giant_reasoning_only_fixed_evidence"
    )


class Provider(str, Enum):
    """LLM provider."""

    openai = "openai"
    anthropic = "anthropic"
    google = "google"
    gemini = "gemini"
    qwen = "qwen"


class CoordMode(str, Enum):
    """Crop coordinate mode."""

    pixel = "pixel"
    ratio = "ratio"
    center_pixel = "center_pixel"
    center_ratio = "center_ratio"


class CropMode(str, Enum):
    """Crop box mode."""

    box = "box"
    fixed_fov = "fixed_fov"
    flex_pixel = "flex_pixel"


class HistoryMode(str, Enum):
    """Image history mode."""

    full = "full"
    partial_history = "partial_history"


# =============================================================================
# Commands
# =============================================================================


@app.command()
def version(
    json_output: Annotated[bool, typer.Option("--json", help="Output as JSON")] = False,
) -> None:
    """Show version information."""
    if json_output:
        typer.echo(json.dumps({"version": __version__}))
    else:
        typer.echo(f"stager {__version__}")


@app.command()
def run(  # noqa: PLR0913
    wsi_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to WSI file (.svs, .ndpi, .tiff)",
        ),
    ],
    question: Annotated[
        str, typer.Option("--question", "-q", help="Question to answer about the slide")
    ],
    mode: Annotated[
        Mode,
        typer.Option(
            "--mode", "-m", metavar="MODE", show_choices=False, help=_PAPER_MODE_HELP
        ),
    ] = Mode.giant,
    retrieval_cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--retrieval-cache-dir",
            exists=True,
            file_okay=False,
            help="Offline patch-retrieval cache root (required for retrieval modes)",
        ),
    ] = None,
    retrieval_encoder: Annotated[
        str,
        typer.Option(
            "--retrieval-encoder",
            help="Patch retrieval encoder backend: plip or conch",
        ),
    ] = "plip",
    plip_model: Annotated[
        str | None,
        typer.Option(
            "--retrieval-model",
            "--plip-model",
            help="Retrieval checkpoint name or path",
        )
    ] = None,
    plip_device: Annotated[
        str,
        typer.Option(
            "--retrieval-device",
            "--plip-device",
            help="Retrieval text encoder device",
        )
    ] = "cpu",
    provider: Annotated[
        Provider, typer.Option("--provider", "-p", help="LLM provider")
    ] = Provider.openai,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Model name (default depends on --provider)",
        ),
    ] = None,
    max_steps: Annotated[
        int, typer.Option("--max-steps", "-T", help="Max navigation steps")
    ] = settings.MAX_ITERATIONS,
    fixed_evidence_k: Annotated[
        int,
        typer.Option(
            "--fixed-evidence-k",
            min=1,
            help="Question-only fixed evidence patches before the final answer",
        ),
    ] = 5,
    strict_font_check: Annotated[
        bool,
        typer.Option(
            "--strict-font-check/--no-strict-font-check",
            help="Fail if TrueType fonts are unavailable for axis labels",
        ),
    ] = False,
    enforce_fixed_iterations: Annotated[
        bool,
        typer.Option(
            "--enforce-fixed-iterations/--no-enforce-fixed-iterations",
            help="Reject early answers (paper-fidelity fixed-iteration mode)",
        ),
    ] = False,
    no_enable_reflection: Annotated[
        bool, typer.Option("--no-enable-reflection", hidden=True)
    ] = False,
    coord_mode: Annotated[
        CoordMode, typer.Option("--coord-mode", help="Crop coordinate mode")
    ] = CoordMode.pixel,
    crop_mode: Annotated[
        CropMode, typer.Option("--crop-mode", help="Crop box mode")
    ] = CropMode.box,
    history_mode: Annotated[
        HistoryMode, typer.Option("--history-mode", help="Image history mode")
    ] = HistoryMode.full,
    runs: Annotated[
        int, typer.Option("--runs", "-r", help="Number of runs for majority voting")
    ] = 1,
    budget_usd: Annotated[
        float,
        typer.Option(
            "--budget-usd",
            help="Stop early if total cost exceeds this USD budget (0 disables)",
        ),
    ] = 0.0,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Save trajectory to JSON")
    ] = None,
    verbose: Annotated[
        int,
        typer.Option(
            "--verbose", "-v", count=True, help="Increase verbosity (-v, -vv, -vvv)"
        ),
    ] = 0,
    json_output: Annotated[bool, typer.Option("--json", help="Output as JSON")] = False,
) -> None:
    """Run STAGER on a single WSI."""
    from stager.cli.runners import run_single_inference  # noqa: PLC0415

    _configure_logging(verbose)
    logger = get_logger(__name__)

    logger.info(
        "Starting inference",
        wsi=str(wsi_path),
        mode=mode.value,
        provider=provider.value,
    )

    try:
        result = run_single_inference(
            wsi_path=wsi_path,
            question=question,
            mode=mode,
            provider=provider,
            retrieval_cache_dir=retrieval_cache_dir,
            retrieval_encoder=retrieval_encoder,
            plip_model=plip_model,
            plip_device=plip_device,
            model=_resolve_provider_default_model(provider, model),
            max_steps=max_steps,
            fixed_evidence_k=fixed_evidence_k,
            strict_font_check=strict_font_check,
            enforce_fixed_iterations=enforce_fixed_iterations,
            coord_mode=coord_mode.value,
            crop_mode=crop_mode.value,
            history_mode=history_mode.value,
            runs=runs,
            budget_usd=budget_usd,
            verbose=verbose,
        )

        turns_count = _trajectory_turn_count(result.trajectory)

        # Save run artifact (trajectory + metadata) if requested.
        if output is not None:
            trajectory_dict = _trajectory_to_dict(result.trajectory)
            artifact = {
                **trajectory_dict,
                "answer": result.answer,
                "success": result.success,
                "total_cost": result.total_cost,
                "mode": mode.value,
                "provider": provider.value,
                "model": _resolve_provider_default_model(provider, model),
                "runs": runs,
                "agreement": result.agreement,
                "runs_answers": result.runs_answers,
            }
            output.write_text(json.dumps(artifact, indent=2))
            logger.info("Run artifact saved", path=str(output))

        # Output results
        if json_output:
            output_data = {
                "success": result.success,
                "answer": result.answer,
                "total_cost": result.total_cost,
                "agreement": result.agreement,
                "turns": turns_count,
            }
            typer.echo(json.dumps(output_data, indent=2))
        else:
            typer.echo(f"\nAnswer: {result.answer}")
            typer.echo(f"Cost: ${result.total_cost:.4f}")
            if runs > 1:
                typer.echo(f"Agreement: {result.agreement:.0%}")
            if turns_count:
                typer.echo(f"Turns: {turns_count}")

        raise typer.Exit(0 if result.success else 1)

    except typer.Exit:
        raise
    except Exception as e:
        logger.exception("Inference failed")
        if json_output:
            typer.echo(json.dumps({"error": str(e)}))
        else:
            typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None


@app.command()
def benchmark(  # noqa: PLR0913
    dataset: Annotated[
        str,
        typer.Argument(
            help=(
                "Dataset name (tcga, panda, gtex, tcga_expert_vqa, "
                "tcga_slidebench, slidebench_cptac)"
            )
        ),
    ],
    csv_path: Annotated[
        Path,
        typer.Option("--csv-path", exists=True, help="Path to MultiPathQA.csv"),
    ] = Path("data/multipathqa/MultiPathQA.csv"),
    wsi_root: Annotated[
        Path,
        typer.Option("--wsi-root", exists=True, help="Root directory containing WSIs"),
    ] = Path("data/wsi"),
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Output directory for results")
    ] = Path("results"),
    mode: Annotated[
        Mode,
        typer.Option(
            "--mode", "-m", metavar="MODE", show_choices=False, help=_PAPER_MODE_HELP
        ),
    ] = Mode.giant,
    retrieval_cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--retrieval-cache-dir",
            exists=True,
            file_okay=False,
            help="Offline patch-retrieval cache root (required for retrieval modes)",
        ),
    ] = None,
    retrieval_encoder: Annotated[
        str,
        typer.Option(
            "--retrieval-encoder",
            help="Patch retrieval encoder backend: plip or conch",
        ),
    ] = "plip",
    plip_model: Annotated[
        str | None,
        typer.Option(
            "--retrieval-model",
            "--plip-model",
            help="Retrieval checkpoint name or path",
        )
    ] = None,
    plip_device: Annotated[
        str,
        typer.Option(
            "--retrieval-device",
            "--plip-device",
            help="Retrieval text encoder device",
        )
    ] = "cpu",
    provider: Annotated[
        Provider, typer.Option("--provider", "-p", help="LLM provider")
    ] = Provider.openai,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model name (default depends on --provider)"),
    ] = None,
    max_steps: Annotated[
        int, typer.Option("--max-steps", "-T", help="Max navigation steps")
    ] = settings.MAX_ITERATIONS,
    fixed_evidence_k: Annotated[
        int,
        typer.Option(
            "--fixed-evidence-k",
            min=1,
            help="Question-only fixed evidence patches before the final answer",
        ),
    ] = 5,
    strict_font_check: Annotated[
        bool,
        typer.Option(
            "--strict-font-check/--no-strict-font-check",
            help="Fail if TrueType fonts are unavailable for axis labels",
        ),
    ] = False,
    enforce_fixed_iterations: Annotated[
        bool,
        typer.Option(
            "--enforce-fixed-iterations/--no-enforce-fixed-iterations",
            help="Reject early answers (paper-fidelity fixed-iteration mode)",
        ),
    ] = False,
    no_enable_reflection: Annotated[
        bool, typer.Option("--no-enable-reflection", hidden=True)
    ] = False,
    coord_mode: Annotated[
        CoordMode, typer.Option("--coord-mode", help="Crop coordinate mode")
    ] = CoordMode.pixel,
    crop_mode: Annotated[
        CropMode, typer.Option("--crop-mode", help="Crop box mode")
    ] = CropMode.box,
    history_mode: Annotated[
        HistoryMode, typer.Option("--history-mode", help="Image history mode")
    ] = HistoryMode.full,
    runs: Annotated[
        int, typer.Option("--runs", "-r", help="Runs per item for majority voting")
    ] = 1,
    concurrency: Annotated[
        int, typer.Option("--concurrency", "-c", help="Max concurrent API calls")
    ] = 4,
    budget_usd: Annotated[
        float,
        typer.Option(
            "--budget-usd", help="Stop early if total cost exceeds budget (0 disables)"
        ),
    ] = 0.0,
    max_items: Annotated[
        int, typer.Option("--max-items", help="Max items to evaluate (0 = all)")
    ] = 0,
    skip_missing: Annotated[
        bool,
        typer.Option("--skip-missing/--no-skip-missing", help="Skip missing WSI files"),
    ] = True,
    resume: Annotated[
        bool, typer.Option("--resume/--no-resume", help="Resume from checkpoint")
    ] = True,
    resume_run_id: Annotated[
        str | None,
        typer.Option(
            "--resume-run-id",
            help="Explicit existing benchmark run ID to resume",
        ),
    ] = None,
    log_model_io: Annotated[
        bool,
        typer.Option(
            "--log-model-io",
            help="Write model API request/response JSONL records",
        ),
    ] = False,
    model_io_log_dir: Annotated[
        Path | None,
        typer.Option(
            "--model-io-log-dir",
            help="Directory for model API JSONL records",
        ),
    ] = None,
    verbose: Annotated[
        int, typer.Option("--verbose", "-v", count=True, help="Increase verbosity")
    ] = 0,
    json_output: Annotated[bool, typer.Option("--json", help="Output as JSON")] = False,
) -> None:
    """Run the full benchmark suite on a dataset."""
    from stager.cli.runners import run_benchmark as run_benchmark_impl  # noqa: PLC0415

    _configure_logging(verbose)
    logger = get_logger(__name__)

    # Set up signal handlers for graceful shutdown (translate SIGTERM into a
    # KeyboardInterrupt so asyncio cancellation paths can checkpoint).
    def signal_handler(signum: int, frame: object) -> None:
        logger.warning("Shutdown requested", signal=signum)
        raise KeyboardInterrupt()

    original_sigint = signal.getsignal(signal.SIGINT)
    original_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    logger.info(
        "Starting benchmark",
        dataset=dataset,
        mode=mode.value,
        provider=provider.value,
        concurrency=concurrency,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = run_benchmark_impl(
            dataset=dataset,
            csv_path=csv_path,
            wsi_root=wsi_root,
            output_dir=output_dir,
            mode=mode,
            provider=provider,
            retrieval_cache_dir=retrieval_cache_dir,
            retrieval_encoder=retrieval_encoder,
            plip_model=plip_model,
            plip_device=plip_device,
            model=_resolve_provider_default_model(provider, model),
            max_steps=max_steps,
            fixed_evidence_k=fixed_evidence_k,
            strict_font_check=strict_font_check,
            enforce_fixed_iterations=enforce_fixed_iterations,
            coord_mode=coord_mode.value,
            crop_mode=crop_mode.value,
            history_mode=history_mode.value,
            runs=runs,
            concurrency=concurrency,
            budget_usd=budget_usd,
            resume=resume,
            resume_run_id=resume_run_id,
            max_items=max_items,
            skip_missing=skip_missing,
            log_model_io=log_model_io,
            model_io_log_dir=model_io_log_dir,
            verbose=verbose,
        )

        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "dataset": dataset,
                        "mode": mode.value,
                        "provider": provider.value,
                        "model": _resolve_provider_default_model(provider, model),
                        "metrics": result.metrics,
                        "total_cost": result.total_cost,
                        "n_items": result.n_items,
                        "n_errors": result.n_errors,
                        "run_id": result.run_id,
                        "results_path": str(result.results_path),
                    },
                    indent=2,
                )
            )
        else:
            typer.echo(f"\nBenchmark: {dataset}")
            typer.echo(f"Mode: {mode.value}")
            typer.echo(f"Results: {result.metrics}")
            typer.echo(f"Total cost: ${result.total_cost:.2f}")
            typer.echo(f"Run ID: {result.run_id}")
            typer.echo(f"Results file: {result.results_path}")

        raise typer.Exit(0)

    except KeyboardInterrupt:
        logger.warning("Benchmark interrupted (checkpoint saved if possible)")
        raise typer.Exit(1) from None
    except typer.Exit:
        raise
    except Exception as e:
        logger.exception("Benchmark failed")
        if json_output:
            typer.echo(json.dumps({"error": str(e)}))
        else:
            typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    finally:
        signal.signal(signal.SIGINT, original_sigint)
        signal.signal(signal.SIGTERM, original_sigterm)


@app.command()
def download(
    dataset: Annotated[
        str, typer.Argument(help="Dataset to download (multipathqa)")
    ] = "multipathqa",
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Output directory")
    ] = Path("data"),
    force: Annotated[
        bool, typer.Option("--force", help="Re-download even if file exists")
    ] = False,
    verbose: Annotated[
        int, typer.Option("--verbose", "-v", count=True, help="Increase verbosity")
    ] = 0,
    json_output: Annotated[bool, typer.Option("--json", help="Output as JSON")] = False,
) -> None:
    """Download benchmark datasets from HuggingFace."""
    from stager.cli.runners import download_dataset  # noqa: PLC0415

    _configure_logging(verbose)
    logger = get_logger(__name__)

    logger.info("Starting download", dataset=dataset, output_dir=str(output_dir))

    try:
        result = download_dataset(
            dataset=dataset,
            output_dir=output_dir,
            force=force,
            verbose=verbose,
        )

        if json_output:
            typer.echo(json.dumps(result, indent=2))
        else:
            typer.echo(f"Downloaded {dataset} to {result['path']}")

        raise typer.Exit(0)

    except typer.Exit:
        raise
    except Exception as e:
        logger.exception("Download failed")
        if json_output:
            typer.echo(json.dumps({"error": str(e)}))
        else:
            typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None


@app.command()
def check_data(
    dataset: Annotated[
        str,
        typer.Argument(
            help=(
                "Dataset name (tcga, panda, gtex, tcga_expert_vqa, "
                "tcga_slidebench, slidebench_cptac)"
            )
        ),
    ],
    csv_path: Annotated[
        Path,
        typer.Option("--csv-path", exists=True, help="Path to MultiPathQA.csv"),
    ] = Path("data/multipathqa/MultiPathQA.csv"),
    wsi_root: Annotated[
        Path,
        typer.Option("--wsi-root", exists=True, help="Root directory containing WSIs"),
    ] = Path("data/wsi"),
    verbose: Annotated[
        int, typer.Option("--verbose", "-v", count=True, help="Increase verbosity")
    ] = 0,
    json_output: Annotated[bool, typer.Option("--json", help="Output as JSON")] = False,
) -> None:
    """Validate that WSI files for a benchmark exist locally."""
    from stager.cli.runners import check_data as check_data_impl  # noqa: PLC0415

    _configure_logging(verbose)
    logger = get_logger(__name__)

    logger.info("Checking data", dataset=dataset, wsi_root=str(wsi_root))

    try:
        result = check_data_impl(
            dataset=dataset,
            csv_path=csv_path,
            wsi_root=wsi_root,
        )

        status = "success" if result.missing == 0 else "missing"
        message = result.format_message(wsi_root=wsi_root)

        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "dataset": dataset,
                        "status": status,
                        "message": message,
                        "wsi_root": str(wsi_root),
                        "csv_path": str(csv_path),
                        "rows": result.rows,
                        "total": result.total,
                        "found": result.found,
                        "missing": result.missing,
                        "missing_examples": result.missing_examples(limit=20),
                    },
                    indent=2,
                )
            )
        else:
            typer.echo(message)
            if result.missing > 0 and verbose > 0:
                examples = result.missing_examples(limit=20)
                if examples:
                    typer.echo("\nMissing examples:")
                    for missing_path in examples:
                        typer.echo(f"- {missing_path}")
                    remaining = result.missing - len(examples)
                    if remaining > 0:
                        typer.echo(f"... and {remaining} more")

        raise typer.Exit(0 if result.missing == 0 else 1)

    except typer.Exit:
        raise
    except Exception as e:
        logger.exception("Data check failed")
        if json_output:
            typer.echo(json.dumps({"error": str(e)}))
        else:
            typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None


@app.command()
def visualize(
    trajectory_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to trajectory JSON file",
        ),
    ],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Output HTML file path")
    ] = None,
    mode: Annotated[
        VisualizationMode,
        typer.Option(
            "--mode",
            metavar="MODE",
            show_choices=False,
            help="Mode used to generate the saved trajectory.",
        ),
    ] = VisualizationMode.giant,
    retrieval_cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--retrieval-cache-dir",
            exists=True,
            file_okay=False,
            help="Offline patch-retrieval cache root (required for retrieval modes)",
        ),
    ] = None,
    retrieval_encoder: Annotated[
        str,
        typer.Option(
            "--retrieval-encoder",
            help="Patch retrieval encoder backend: plip or conch",
        ),
    ] = "plip",
    plip_model: Annotated[
        str | None,
        typer.Option(
            "--retrieval-model",
            "--plip-model",
            help="Retrieval checkpoint name or path",
        )
    ] = None,
    plip_device: Annotated[
        str,
        typer.Option(
            "--retrieval-device",
            "--plip-device",
            help="Retrieval text encoder device",
        )
    ] = "cpu",
    provider: Annotated[
        Provider,
        typer.Option("--provider", help="Provider used to build the saved prompt"),
    ] = Provider.qwen,
    max_steps: Annotated[
        int, typer.Option("--max-steps", help="Max steps used in the saved run")
    ] = settings.MAX_ITERATIONS,
    coord_mode: Annotated[
        CoordMode, typer.Option("--coord-mode", help="Saved crop coordinate mode")
    ] = CoordMode.center_ratio,
    crop_mode: Annotated[
        CropMode, typer.Option("--crop-mode", help="Saved crop box mode")
    ] = CropMode.flex_pixel,
    enforce_fixed_iterations: Annotated[
        bool,
        typer.Option(
            "--enforce-fixed-iterations/--no-enforce-fixed-iterations",
            help="Whether the saved run enforced a fixed number of steps",
        ),
    ] = False,
    enable_conch: Annotated[
        bool,
        typer.Option(
            "--enable-conch/--no-enable-conch",
            help="Whether the saved prompt enabled CONCH actions",
        ),
    ] = False,
    results_json: Annotated[
        Path | None,
        typer.Option(
            "--results-json",
            exists=True,
            file_okay=True,
            dir_okay=False,
            help="Optional benchmark results JSON for ground truth",
        ),
    ] = None,
    benchmark_csv: Annotated[
        Path | None,
        typer.Option(
            "--benchmark-csv",
            exists=True,
            file_okay=True,
            dir_okay=False,
            help="Optional benchmark input CSV for answer option text",
        ),
    ] = None,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open visualization in browser")
    ] = True,
    verbose: Annotated[
        int, typer.Option("--verbose", "-v", count=True, help="Increase verbosity")
    ] = 0,
    json_output: Annotated[bool, typer.Option("--json", help="Output as JSON")] = False,
) -> None:
    """Generate interactive visualization of navigation trajectory."""
    from stager.cli.visualizer import (  # noqa: PLC0415
        NavigationPromptVisualizationConfig,
        create_trajectory_html,
    )

    _configure_logging(verbose)
    logger = get_logger(__name__)

    logger.info("Generating visualization", trajectory=str(trajectory_path))

    try:
        navigation_prompt_config = (
            NavigationPromptVisualizationConfig(
                provider=provider.value,
                max_steps=max_steps,
                coord_mode=coord_mode.value,
                crop_mode=crop_mode.value,
                enforce_fixed_iterations=enforce_fixed_iterations,
                enable_conch=enable_conch,
                retrieval_encoder_name=retrieval_encoder,
                reasoning_only=(
                    mode
                    in {
                        VisualizationMode.giant_reasoning_only,
                        VisualizationMode.giant_reasoning_only_fixed_evidence,
                    }
                ),
            )
            if mode in {
                VisualizationMode.giant_reasoning_only,
                VisualizationMode.giant_reasoning_only_fixed_evidence,
            }
            else None
        )
        html_path = create_trajectory_html(
            trajectory_path=trajectory_path,
            output_path=output,
            open_browser=open_browser,
            navigation_prompt_config=navigation_prompt_config,
            results_json=results_json,
            benchmark_csv=benchmark_csv,
        )
        if json_output:
            typer.echo(json.dumps({"html_path": str(html_path)}))
        else:
            typer.echo(f"Visualization saved to {html_path}")
        raise typer.Exit(0)

    except typer.Exit:
        raise
    except Exception as e:
        logger.exception("Visualization failed")
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """STAGER: interactive gigapixel pathology image reasoning."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


def _resolve_provider_default_model(provider: Provider, model: str | None) -> str:
    if model is not None:
        return model
    provider_key = "google" if provider == Provider.gemini else provider.value
    return get_default_model(provider_key)


def _configure_logging(verbose: int) -> None:
    """Configure logging based on verbosity level."""
    if verbose == 0:
        level = "WARNING"
    elif verbose == 1:
        level = "INFO"
    else:  # verbose >= 2
        level = "DEBUG"

    configure_logging(level=level)


def _trajectory_to_dict(trajectory: object | None) -> dict[str, object]:
    if trajectory is None:
        return {}
    if isinstance(trajectory, dict):
        return dict(trajectory)

    model_dump = getattr(trajectory, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return dumped
    return {}


def _trajectory_turn_count(trajectory: object | None) -> int:
    turns = getattr(trajectory, "turns", None)
    return len(turns) if isinstance(turns, list) else 0


if __name__ == "__main__":  # pragma: no cover
    app()
