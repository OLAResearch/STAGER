"""Trajectory visualization for STAGER CLI (Spec-12).

Generates interactive HTML visualizations of agent navigation trajectories.
"""

from __future__ import annotations

import json
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from stager.utils.logging import get_logger

if TYPE_CHECKING:
    from stager.cli.retrieval_visualization import (
        GroundTruthInfo,
        RetrievalFrame,
        RetrievalVisualizationConfig,
        RetrievalVisualizationData,
    )


@dataclass(frozen=True)
class NavigationPromptVisualizationConfig:
    '''Parameters needed to reconstruct the normal GIANT initial prompt.'''

    provider: str = "qwen"
    max_steps: int = 20
    coord_mode: str = "center_ratio"
    crop_mode: str = "flex_pixel"
    enforce_fixed_iterations: bool = False
    enable_conch: bool = False
    retrieval_encoder_name: str = "plip"
    reasoning_only: bool = False


# HTML template for trajectory visualization
_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>STAGER Trajectory Visualization</title>
    <style>
        :root {{
            --bg-primary: #1a1a2e;
            --bg-secondary: #16213e;
            --text-primary: #eee;
            --text-secondary: #aaa;
            --accent: #0f3460;
            --highlight: #e94560;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto,
                sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
        }}
        header {{
            text-align: center;
            margin-bottom: 2rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid var(--accent);
        }}
        h1 {{
            font-size: 2rem;
            margin-bottom: 0.5rem;
        }}
        .subtitle {{
            color: var(--text-secondary);
            font-size: 0.9rem;
        }}
        .summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        .summary-card {{
            background: var(--bg-secondary);
            padding: 1.5rem;
            border-radius: 8px;
            text-align: center;
        }}
        .summary-card .value {{
            font-size: 2rem;
            font-weight: bold;
            color: var(--highlight);
        }}
        .summary-card .label {{
            color: var(--text-secondary);
            font-size: 0.85rem;
        }}
        .answer-box {{
            background: var(--bg-secondary);
            padding: 1.5rem;
            border-radius: 8px;
            margin-bottom: 2rem;
            border-left: 4px solid var(--highlight);
        }}
        .answer-box h3 {{
            margin-bottom: 0.5rem;
            color: var(--highlight);
        }}
        .timeline {{
            position: relative;
        }}
        .step {{
            background: var(--bg-secondary);
            border-radius: 8px;
            margin-bottom: 1rem;
            overflow: hidden;
        }}
        .step-header {{
            background: var(--accent);
            padding: 1rem 1.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
            list-style: none;
        }}
        .step-header::-webkit-details-marker {{ display: none; }}
        .step-header:hover {{
            background: #1a4a70;
        }}
        .step-number {{
            background: var(--highlight);
            color: white;
            padding: 0.25rem 0.75rem;
            border-radius: 4px;
            font-weight: bold;
        }}
        .step-action {{
            font-weight: 500;
        }}
        .step-content {{
            padding: 1.5rem;
        }}
        .step-section {{
            margin-bottom: 1rem;
        }}
        .step-section h4, .step-section-summary {{
            color: var(--text-secondary);
            font-size: 0.85rem;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
        }}
        .step-section-summary {{
            cursor: pointer;
            font-weight: bold;
        }}
        .reasoning {{
            background: var(--bg-primary);
            padding: 1rem;
            border-radius: 4px;
            white-space: pre-wrap;
            font-family: monospace;
            font-size: 0.9rem;
        }}
        .region-info {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1rem;
        }}
        .region-info .item {{
            text-align: center;
        }}
        .region-info .value {{
            font-size: 1.25rem;
            font-weight: bold;
        }}
        .region-info .label {{
            font-size: 0.8rem;
            color: var(--text-secondary);
        }}
        .thumbnail-container {{
            position: relative;
            display: inline-block;
            margin-bottom: 2rem;
            max-width: 100%;
        }}
        .thumbnail-img {{
            max-width: 100%;
            border-radius: 8px;
            display: block;
        }}
        .crop-overlay {{
            position: absolute;
            border: 2px solid var(--highlight);
            background: rgba(233, 69, 96, 0.2);
            pointer-events: none;
        }}
        .step-image {{
            margin-top: 1rem;
            max-width: 100%;
            border-radius: 4px;
            border: 1px solid var(--accent);
        }}
        .prompt-panel, .ground-truth-box {{
            background: var(--bg-secondary);
            padding: 1.5rem;
            border-radius: 8px;
            margin-bottom: 2rem;
        }}
        .prompt-panel h2, .ground-truth-box h3 {{
            margin-bottom: 1rem;
            color: var(--highlight);
        }}
        .prompt-panel details {{ margin-bottom: 1rem; }}
        .prompt-panel summary {{
            cursor: pointer;
            color: var(--text-secondary);
            font-weight: bold;
        }}
        .prompt-text, .retrieval-query {{
            background: var(--bg-primary);
            padding: 1rem;
            border-radius: 4px;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            font-family: monospace;
            font-size: 0.9rem;
            margin-top: 0.5rem;
        }}
        .retrieval-image-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }}
        .retrieval-image-card {{
            background: var(--bg-primary);
            padding: 1rem;
            border-radius: 6px;
        }}
        .retrieval-image-card img {{
            display: block;
            width: 100%;
            border-radius: 4px;
            margin-top: 0.5rem;
        }}
        .retrieval-note {{
            color: var(--text-secondary);
            font-size: 0.85rem;
            margin-top: 1rem;
        }}
        .ground-truth-box {{ border-left: 4px solid #f5c542; }}
        .ground-truth-box p {{ margin: 0.35rem 0; }}
        .recovery-box {{
            background: var(--bg-primary);
            border-left: 4px solid #f5c542;
            padding: 1rem;
            border-radius: 4px;
        }}
        .recovery-box p {{ margin: 0.35rem 0; }}
        .recovery-candidates {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 0.75rem;
        }}
        .recovery-candidates th, .recovery-candidates td {{
            border-bottom: 1px solid var(--accent);
            padding: 0.4rem;
            text-align: left;
        }}
        .recovery-source {{ color: #f5c542; font-weight: bold; }}
        .result-correct {{ color: #65d48a; font-weight: bold; }}
        .result-incorrect {{ color: #ff7a85; font-weight: bold; }}
        .result-unknown {{ color: var(--text-secondary); font-weight: bold; }}
        footer {{
            text-align: center;
            margin-top: 2rem;
            padding-top: 1rem;
            border-top: 1px solid var(--accent);
            color: var(--text-secondary);
            font-size: 0.85rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>STAGER Navigation Trajectory</h1>
            <p class="subtitle">{wsi_name}</p>
        </header>

        <div class="summary">
            <div class="summary-card">
                <div class="value">{n_steps}</div>
                <div class="label">Navigation Steps</div>
            </div>
            <div class="summary-card">
                <div class="value">${cost:.4f}</div>
                <div class="label">Total Cost</div>
            </div>
            <div class="summary-card">
                <div class="value">{success}</div>
                <div class="label">Status</div>
            </div>
        </div>

        {retrieval_initial_html}

        {thumbnail_html}

        <div class="answer-box">
            <h3>Final Answer</h3>
            <p>{answer}</p>
        </div>

        {ground_truth_html}

        <div class="timeline">
            <h2 style="margin-bottom: 1rem;">Navigation Steps</h2>
            {steps_html}
        </div>

        <footer>
            <p>Generated by STAGER v{version}</p>
        </footer>
    </div>

</body>
</html>
"""

_STEP_TEMPLATE = """
<details class="step"{open_attribute}>
    <summary class="step-header">
        <span class="step-number">Step {step_num}</span>
        <span class="step-action">{action}</span>
    </summary>
    <div class="step-content">
        {retrieval_html}
        {user_prompt_html}
        {evidence_need_html}
        {recovery_html}
        <div class="step-section">
            <h4>Reasoning</h4>
            <div class="reasoning">{reasoning}</div>
        </div>
        {region_html}
        {image_html}
    </div>
</details>
"""

_REGION_TEMPLATE = """
<div class="step-section">
    <h4>Region</h4>
    <div class="region-info">
        <div class="item">
            <div class="value">{x}</div>
            <div class="label">X</div>
        </div>
        <div class="item">
            <div class="value">{y}</div>
            <div class="label">Y</div>
        </div>
        <div class="item">
            <div class="value">{width}</div>
            <div class="label">Width</div>
        </div>
        <div class="item">
            <div class="value">{height}</div>
            <div class="label">Height</div>
        </div>
    </div>
</div>
"""


def create_trajectory_html(
    *,
    trajectory_path: Path,
    output_path: Path | None,
    open_browser: bool,
    retrieval_config: RetrievalVisualizationConfig | None = None,
    navigation_prompt_config: NavigationPromptVisualizationConfig | None = None,
    results_json: Path | None = None,
    benchmark_csv: Path | None = None,
) -> Path:
    """Generate HTML visualization for a trajectory.

    Args:
        trajectory_path: Path to trajectory JSON file.
        output_path: Optional output HTML path. If None, uses trajectory name.
        open_browser: Whether to open the result in a browser.

    Returns:
        Path to the generated HTML file.
    """
    from stager import __version__  # noqa: PLC0415

    logger = get_logger(__name__)

    # Load trajectory with error handling
    try:
        with trajectory_path.open() as f:
            trajectory = json.load(f)
    except json.JSONDecodeError as e:
        logger.error("Invalid trajectory JSON", path=str(trajectory_path), error=str(e))
        raise ValueError(f"Invalid trajectory JSON in {trajectory_path}: {e}") from e

    # Extract data
    turns = trajectory.get("turns", [])
    answer = _get_answer(trajectory)
    wsi_path = trajectory.get("wsi_path", "Unknown")
    wsi_name = Path(wsi_path).name if wsi_path else "Unknown"
    total_cost = _get_total_cost(trajectory)
    success = _get_success_label(trajectory)

    slide_width = _safe_int(trajectory.get("slide_width"))
    slide_height = _safe_int(trajectory.get("slide_height"))
    thumbnail_base64 = trajectory.get("thumbnail_base64")

    retrieval_data = None
    initial_prompt_html = ""
    ground_truth = None
    if retrieval_config is not None:
        from stager.cli.retrieval_visualization import (  # noqa: PLC0415
            build_retrieval_visualization,
        )

        retrieval_data = build_retrieval_visualization(
            trajectory_path=trajectory_path,
            trajectory=trajectory,
            config=retrieval_config,
        )
        initial_prompt_html = _format_initial_retrieval_html(
            retrieval_data,
            str(thumbnail_base64) if thumbnail_base64 else None,
        )
        ground_truth = retrieval_data.ground_truth
    elif navigation_prompt_config is not None:
        initial_prompt_html = _format_initial_navigation_prompt_html(
            trajectory,
            navigation_prompt_config,
        )
        from stager.cli.retrieval_visualization import load_ground_truth

        ground_truth = load_ground_truth(
            trajectory_path=trajectory_path,
            results_json=results_json,
            benchmark_csv=benchmark_csv,
        )

    # Generate thumbnail HTML with overlays
    thumbnail_html = ""
    if thumbnail_base64:
        overlays = []
        for turn in turns:
            _, _, region = _extract_turn(turn)
            if region and slide_width > 0 and slide_height > 0:
                left = (region["x"] / slide_width) * 100
                top = (region["y"] / slide_height) * 100
                width = (region["width"] / slide_width) * 100
                height = (region["height"] / slide_height) * 100
                overlays.append(
                    f'<div class="crop-overlay" style="left: {left:.2f}%; '
                    f'top: {top:.2f}%; width: {width:.2f}%; height: {height:.2f}%;">'
                    "</div>"
                )

        thumbnail_html = (
            f'<div class="thumbnail-container">\n'
            f'    <img src="data:image/jpeg;base64,{thumbnail_base64}" '
            f'class="thumbnail-img" alt="WSI Thumbnail">\n'
            f"    {''.join(overlays)}\n"
            f"</div>"
        )

    # Generate steps HTML
    retrieval_frames = (
        {frame.turn_index: frame for frame in retrieval_data.frames}
        if retrieval_data is not None
        else {}
    )
    steps_html_parts = []
    for i, turn in enumerate(turns, 1):
        action, reasoning, region = _extract_turn(turn)
        if (
            isinstance(turn, dict)
            and turn.get("turn_source") == "problem_crop_recovery"
        ):
            action = f"Recovery (synthetic main-agent turn): {action}"
        evidence_need = _extract_evidence_need(turn)
        region_html = _format_region_html(region)

        # Step image
        image_html = ""
        image_base64 = turn.get("image_base64")
        if image_base64:
            image_html = (
                f'<img src="data:image/jpeg;base64,{image_base64}" '
                f'class="step-image" alt="Step View">'
            )

        step_html = _STEP_TEMPLATE.format(
            open_attribute=" open" if i == 1 else "",
            step_num=i,
            action=action,
            reasoning=_escape_html(reasoning),
            evidence_need_html=_format_evidence_need_html(evidence_need),
            recovery_html=_format_problem_crop_recovery_html(turn),
            retrieval_html=_format_turn_retrieval_html(
                retrieval_frames.get(i - 1)
            ),
            user_prompt_html=_format_turn_user_prompt_html(
                retrieval_frames.get(i - 1)
            ),
            region_html=region_html,
            image_html=image_html,
        )
        steps_html_parts.append(step_html)

    steps_html = "\n".join(steps_html_parts) or "<p>No navigation steps recorded.</p>"

    # Generate full HTML
    html = _HTML_TEMPLATE.format(
        wsi_name=_escape_html(wsi_name),
        n_steps=len(turns),
        cost=total_cost,
        success=success,
        answer=_escape_html(answer),
        steps_html=steps_html,
        thumbnail_html=thumbnail_html,
        retrieval_initial_html=initial_prompt_html,
        ground_truth_html=_format_ground_truth_html(ground_truth),
        version=__version__,
    )

    # Determine output path
    if output_path is None:
        output_path = trajectory_path.with_suffix(".html")

    # Write HTML
    output_path.write_text(html, encoding="utf-8")
    logger.info("Visualization generated", path=str(output_path))

    # Open in browser if requested
    if open_browser:
        webbrowser.open(f"file://{output_path.absolute()}")

    return output_path


def _format_initial_navigation_prompt_html(
    trajectory: dict[str, object],
    config: NavigationPromptVisualizationConfig,
) -> str:
    """Reconstruct the normal GIANT system and first user messages."""
    from stager.config import settings
    from stager.prompts.builder import PromptBuilder

    question = trajectory.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Trajectory is missing question for prompt reconstruction")
    builder = PromptBuilder(
        enforce_fixed_iterations=config.enforce_fixed_iterations,
        coord_mode=config.coord_mode,
        crop_mode=config.crop_mode,
        retrieval_encoder_name=config.retrieval_encoder_name,
        reasoning_only=config.reasoning_only,
    )
    system_prompt = (
        None
        if config.reasoning_only
        else settings.get_giant_system_prompt(provider=config.provider)
    )
    system_message = builder.build_system_message(
        system_prompt=system_prompt,
        enable_conch=config.enable_conch,
    )
    user_message = builder.build_user_message(
        question=question,
        step=1,
        max_steps=config.max_steps,
        context_images=[],
    )
    system_prompt = next(
        (item.text for item in system_message.content if item.type == "text"),
        "",
    )
    user_prompt = next(
        (item.text for item in user_message.content if item.type == "text"),
        "",
    )
    return f"""
<section class="prompt-panel">
    <h2>Reconstructed Initial Model Input</h2>
    <details>
        <summary>System message</summary>
        <div class="prompt-text">{_escape_html(system_prompt or "")}</div>
    </details>
    <details open>
        <summary>First user message</summary>
        <div class="prompt-text">{_escape_html(user_prompt or "")}</div>
    </details>
    <p class="retrieval-note">Image 1 is the clean WSI thumbnail shown below.
    Prompt text is reconstructed from the saved run parameters.</p>
</section>
"""


def _format_initial_retrieval_html(
    data: RetrievalVisualizationData | None,
    clean_thumbnail_base64: str | None,
) -> str:
    if data is None or clean_thumbnail_base64 is None:
        return ""
    image_cards = f"""
        <div class="retrieval-image-card">
            <strong>Image 1 — Clean WSI thumbnail</strong>
            <img src="data:image/jpeg;base64,{clean_thumbnail_base64}"
                 alt="Clean WSI thumbnail">
        </div>
"""
    if data.initial_image_base64 is not None:
        image_cards += f"""
        <div class="retrieval-image-card">
            <strong>Image 2 — PLIP Top-25 (or all available) proposals</strong>
            <img src="data:image/jpeg;base64,{data.initial_image_base64}"
                 alt="Initial PLIP retrieval thumbnail">
        </div>
"""
    image_cards += _format_candidate_preview_cards(
        data.initial_candidate_previews
    )
    return f"""
<section class="prompt-panel">
    <h2>Reconstructed Initial Model Input</h2>
    <details>
        <summary>System message</summary>
        <div class="prompt-text">{_escape_html(data.system_prompt)}</div>
    </details>
    <details open>
        <summary>User message</summary>
        <div class="prompt-text">{_escape_html(data.user_prompt)}</div>
    </details>
    <div class="retrieval-query"><strong>Initial retrieval query:</strong>
{_escape_html(data.initial_query)}</div>
    <div class="retrieval-image-grid">
{image_cards}
    </div>
    <p class="retrieval-note">Reconstructed from the saved clean thumbnail,
    PLIP cache, and saved trajectory retrieval context. Rankings and queries follow the agent
    logic. When a proposal image is present, its JPEG is not guaranteed to be
    byte-identical to the original request image. Provider wire-format JSON
    instructions are omitted.</p>
</section>
"""


def _format_turn_retrieval_html(frame: RetrievalFrame | None) -> str:
    if frame is None:
        return ""
    image_html = ""
    if frame.image_base64 is not None:
        image_html = f"""
    <img src="data:image/jpeg;base64,{frame.image_base64}"
         class="step-image" alt="PLIP retrieval thumbnail for this turn">
"""
    preview_html = _format_candidate_preview_cards(frame.candidate_previews)
    return f"""
<details class="step-section retrieval-context">
    <summary class="step-section-summary">PLIP Retrieval Context For This Decision</summary>
    <div class="retrieval-query">{_escape_html(frame.query)}</div>
{image_html}
    <div class="retrieval-image-grid">
{preview_html}
    </div>
</details>
"""


def _format_candidate_preview_cards(
    previews: tuple[tuple[str, str], ...],
) -> str:
    cards = []
    for index, (anchor, image_base64) in enumerate(previews, start=1):
        cards.append(
            f"""
        <div class="retrieval-image-card">
            <strong>Candidate {index} at {_escape_html(anchor)}</strong>
            <img src="data:image/jpeg;base64,{image_base64}"
                 alt="Candidate preview {index} at {_escape_html(anchor)}">
        </div>
"""
        )
    return "\n".join(cards)


def _format_turn_user_prompt_html(frame: RetrievalFrame | None) -> str:
    if frame is None:
        return ""
    return f"""
<div class="step-section">
    <h4>User Prompt For This Decision</h4>
    <div class="prompt-text">{_escape_html(frame.user_prompt)}</div>
</div>
"""


def _format_evidence_need_html(evidence_need: str | None) -> str:
    if evidence_need is None:
        return ""
    return f"""
<div class="step-section">
    <h4>Evidence Need</h4>
    <div class="reasoning">{_escape_html(evidence_need)}</div>
</div>
"""


def _format_problem_crop_recovery_html(turn: object) -> str:
    """Render saved problem-crop recovery audit data without recomputation."""
    if not isinstance(turn, dict):
        return ""
    recovery = turn.get("problem_crop_recovery")
    if not isinstance(recovery, dict):
        if turn.get("turn_source") == "problem_crop_recovery":
            return """
<div class="step-section recovery-source">
    Correction-agent recovery crop
</div>
"""
        return ""

    reasons = recovery.get("trigger_reasons")
    reason_text = (
        ", ".join(str(value) for value in reasons)
        if isinstance(reasons, list)
        else ""
    )
    fields = [
        ("Status", recovery.get("status")),
        ("Trigger reasons", reason_text),
        ("Assessment answer", recovery.get("answer")),
        ("Evidence need", recovery.get("evidence_need")),
        ("Assessment reasoning", recovery.get("assessment_reasoning")),
        ("Selection reasoning", recovery.get("selection_reasoning")),
        ("Selected candidate", recovery.get("selected_candidate")),
        ("Error", recovery.get("error")),
    ]
    field_html = "\n".join(
        f"<p><strong>{_escape_html(label)}:</strong> "
        f"{_escape_html(str(value))}</p>"
        for label, value in fields
        if value is not None and str(value) != ""
    )

    candidate_rows = []
    candidates = recovery.get("candidates")
    if isinstance(candidates, list):
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            region = candidate.get("region")
            region_dict = region if isinstance(region, dict) else {}
            candidate_rows.append(
                "<tr>"
                f"<td>{_escape_html(str(candidate.get('index', '')))}</td>"
                f"<td>{_escape_html(str(candidate.get('rank', '')))}</td>"
                f"<td>{_escape_html(str(candidate.get('score', '')))}</td>"
                f"<td>{_escape_html(str(region_dict.get('x', '')))}</td>"
                f"<td>{_escape_html(str(region_dict.get('y', '')))}</td>"
                f"<td>{_escape_html(str(region_dict.get('width', '')))}</td>"
                f"<td>{_escape_html(str(region_dict.get('height', '')))}</td>"
                "</tr>"
            )
    table_html = ""
    if candidate_rows:
        table_html = """
<table class="recovery-candidates">
    <thead>
        <tr><th>#</th><th>PLIP rank</th><th>Score</th>
        <th>X</th><th>Y</th><th>Width</th><th>Height</th></tr>
    </thead>
    <tbody>{rows}</tbody>
</table>
""".format(rows="".join(candidate_rows))

    return f"""
<div class="step-section">
    <h4>Problem-Crop Recovery</h4>
    <div class="recovery-box">
        {field_html}
        {table_html}
    </div>
</div>
"""


def _format_ground_truth_html(
    truth: GroundTruthInfo | None,
) -> str:
    if truth is None:
        return ""
    result_class = {
        "Correct": "result-correct",
        "Incorrect": "result-incorrect",
    }.get(truth.result, "result-unknown")
    if not truth.available:
        return """
<section class="ground-truth-box">
    <h3>Ground Truth</h3>
    <p>Ground truth unavailable</p>
</section>
"""
    return f"""
<section class="ground-truth-box">
    <h3>Ground Truth</h3>
    <p><strong>Model answer:</strong> {_escape_html(truth.model_answer)}</p>
    <p><strong>Correct answer:</strong> {_escape_html(truth.correct_answer)}</p>
    <p><strong>Result:</strong>
       <span class="{result_class}">{_escape_html(truth.result)}</span></p>
</section>
"""


def _escape_html(text: str) -> str:
    """Escape HTML special characters."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _get_answer(trajectory: dict[str, object]) -> str:
    answer = trajectory.get("answer")
    if isinstance(answer, str) and answer:
        return answer
    final_answer = trajectory.get("final_answer")
    if isinstance(final_answer, str) and final_answer:
        return final_answer
    return "No answer recorded"


def _get_total_cost(trajectory: dict[str, object]) -> float:
    total_cost = trajectory.get("total_cost", trajectory.get("total_cost_usd", 0.0))
    if isinstance(total_cost, (int, float)):
        return float(total_cost)
    return 0.0


def _get_success_label(trajectory: dict[str, object]) -> str:
    success_value = trajectory.get("success")
    if isinstance(success_value, bool):
        return "Success" if success_value else "Failed"
    return "Unknown"


def _extract_turn(turn: object) -> tuple[str, str, dict[str, int] | None]:
    if not isinstance(turn, dict):
        return "unknown", "No reasoning recorded", None

    response = turn.get("response")
    response_dict = response if isinstance(response, dict) else {}

    reasoning = (
        turn.get("reasoning")
        or response_dict.get("reasoning")
        or turn.get("thought")
        or "No reasoning recorded"
    )
    reasoning_text = str(reasoning)

    action = "unknown"
    raw_action = turn.get("action")
    if isinstance(raw_action, dict):
        action = _format_action_label(raw_action)
    elif isinstance(raw_action, str):
        action = raw_action
    else:
        resp_action = response_dict.get("action")
        if isinstance(resp_action, dict):
            action = _format_action_label(resp_action)

    region = turn.get("region") or turn.get("crop") or None
    if isinstance(region, dict) and region:
        return (
            action,
            reasoning_text,
            {
                "x": _safe_int(region.get("x", 0)),
                "y": _safe_int(region.get("y", 0)),
                "width": _safe_int(region.get("width", 0)),
                "height": _safe_int(region.get("height", 0)),
            },
        )

    return action, reasoning_text, None


def _format_action_label(action: dict[str, object]) -> str:
    action_type = str(action.get("action_type", "unknown"))
    if action_type != "crop":
        return action_type
    direction = action.get("direction")
    zoom = action.get("zoom")
    if direction is None and zoom is None:
        return action_type
    return f"crop (direction={direction}, zoom={zoom})"


def _extract_evidence_need(turn: object) -> str | None:
    if not isinstance(turn, dict):
        return None
    response = turn.get("response")
    response_dict = response if isinstance(response, dict) else {}
    value = turn.get("evidence_need") or response_dict.get("evidence_need")
    return str(value) if isinstance(value, str) and value else None


def _safe_int(val: object) -> int:
    """Safely convert a value to int, returning 0 on failure."""
    try:
        return int(val)  # type: ignore[call-overload, no-any-return]
    except (TypeError, ValueError):
        return 0


def _format_region_html(region: dict[str, int] | None) -> str:
    if not region:
        return ""
    return _REGION_TEMPLATE.format(
        x=region["x"],
        y=region["y"],
        width=region["width"],
        height=region["height"],
    )
