"""Reconstruct dynamic retrieval context for trajectory visualization."""

from __future__ import annotations

import base64
import csv
import json
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from stager.config import settings
from stager.eval.loader import BenchmarkItemLoader
from stager.prompts.builder import PromptBuilder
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
from stager.slides.reader import WSIReader
from stager.slides.types import WSIMetadata


@dataclass(frozen=True)
class RetrievalVisualizationConfig:
    """Inputs needed to reconstruct retrieval images and initial prompts."""

    cache_dir: Path
    encoder_name: str = "plip"
    plip_model: str | None = None
    device: str = "cpu"
    provider: str = "qwen"
    max_steps: int = 20
    coord_mode: str = "center_ratio"
    crop_mode: str = "flex_pixel"
    annotation_style: str = "box"
    filter_selected_candidates: bool = False
    candidate_limit: int | None = None
    candidate_preview_count: int = 0
    candidate_preview_target_size: int = 512
    enforce_fixed_iterations: bool = False
    enable_conch: bool = False
    results_json: Path | None = None
    benchmark_csv: Path | None = None


@dataclass(frozen=True)
class RetrievalFrame:
    """Retrieval context shown to the model for one saved turn."""

    turn_index: int
    query: str
    image_base64: str | None
    user_prompt: str
    candidate_previews: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class GroundTruthInfo:
    """Ground-truth and scored prediction associated with a trajectory."""

    available: bool
    model_answer: str = "Unavailable"
    correct_answer: str = "Unavailable"
    result: str = "Unknown"


@dataclass(frozen=True)
class RetrievalVisualizationData:
    """Fully reconstructed retrieval visualization payload."""

    system_prompt: str
    user_prompt: str
    initial_query: str
    initial_image_base64: str | None
    frames: tuple[RetrievalFrame, ...]
    ground_truth: GroundTruthInfo
    initial_candidate_previews: tuple[tuple[str, str], ...] = ()


def build_retrieval_visualization(
    *,
    trajectory_path: Path,
    trajectory: dict[str, Any],
    config: RetrievalVisualizationConfig,
    retrieval_prior: Any | None = None,
) -> RetrievalVisualizationData:
    """Reconstruct the prompt and retrieval thumbnail used for every turn."""
    question = _required_string(trajectory, "question")
    uses_evidence_need = config.annotation_style in {
        "evidence_need",
        "evidence_need_discrete",
    }
    retrieval_question = (
        _required_string(trajectory, "retrieval_question")
        if uses_evidence_need
        else question
    )
    wsi_path = _required_string(trajectory, "wsi_path")
    thumbnail_base64 = _required_string(trajectory, "thumbnail_base64")
    metadata = _metadata_from_trajectory(trajectory, wsi_path)

    if retrieval_prior is None:
        from stager.retrieval.prior import DynamicRetrievalPrior  # noqa: PLC0415

        retrieval_prior = DynamicRetrievalPrior(
            cache_root=config.cache_dir,
            encoder_name=config.encoder_name,
            model_name=config.plip_model,
            device=config.device,
            top_k=15 if config.filter_selected_candidates else 25,
        )
    session = retrieval_prior.prepare_slide(wsi_path, metadata)
    clean_thumbnail = _decode_thumbnail(thumbnail_base64)
    renderer = (
        None
        if config.annotation_style
        in {"no_annotation", "evidence_need", "evidence_need_discrete"}
        else RetrievalOverlayRenderer(annotation_style=config.annotation_style)
    )
    selected_candidate_centers: set[tuple[str, str]] = set()
    preview_cache: dict[tuple[int, int, int, int], str] = {}

    def proposal_key(proposal: Any) -> tuple[str, str]:
        center_x_ratio, center_y_ratio = candidate_center_ratios(
            proposal, metadata
        )
        return _retrieval_anchor_key(
            center_x_ratio,
            center_y_ratio,
        )

    def load_candidate_previews(
        proposals: list[Any],
    ) -> tuple[tuple[str, str], ...]:
        preview_proposals = proposals[: config.candidate_preview_count]
        missing = [
            proposal
            for proposal in preview_proposals
            if (
                proposal.region.x,
                proposal.region.y,
                proposal.region.width,
                proposal.region.height,
            )
            not in preview_cache
        ]
        if missing:
            with WSIReader(wsi_path) as reader:
                crop_engine = CropEngine(reader)
                for proposal in missing:
                    region = proposal.region
                    key = (region.x, region.y, region.width, region.height)
                    preview_cache[key] = crop_engine.crop(
                        region,
                        target_size=config.candidate_preview_target_size,
                    ).base64_content
        previews = []
        for proposal in preview_proposals:
            region = proposal.region
            key = (region.x, region.y, region.width, region.height)
            anchor = format_candidate_anchors(
                [proposal], metadata, label_prefix=None
            )
            previews.append((anchor, preview_cache[key]))
        return tuple(previews)

    def render(
        query: str,
    ) -> tuple[str | None, str, tuple[tuple[str, str], ...]]:
        proposals = session.retrieve(query)
        if config.candidate_limit is not None:
            proposals = proposals[: config.candidate_limit]
        if config.filter_selected_candidates:
            proposals = [
                proposal
                for proposal in proposals
                if proposal_key(proposal) not in selected_candidate_centers
            ]
        image_base64 = None
        if renderer is not None:
            annotated = renderer.render(clean_thumbnail, metadata, proposals)
            image_base64 = _encode_jpeg(annotated)
        candidate_anchors = format_candidate_anchors(
            proposals,
            metadata,
            label_prefix=("R" if config.annotation_style == "box" else None),
        )
        if config.filter_selected_candidates and not candidate_anchors:
            candidate_anchors = NO_UNSELECTED_CANDIDATES
        return (
            image_base64,
            candidate_anchors,
            load_candidate_previews(proposals),
        )

    prompt_builder = PromptBuilder(
        enforce_fixed_iterations=config.enforce_fixed_iterations,
        coord_mode=config.coord_mode,
        crop_mode=config.crop_mode,
        enable_retrieval_guidance=True,
        retrieval_guidance_style=config.annotation_style,
        include_retrieval_candidate_previews=(
            config.candidate_preview_count > 0
        ),
    )

    initial_query = (
        build_evidence_retrieval_query(retrieval_question)
        if uses_evidence_need
        else build_retrieval_query(question)
    )
    current_query = initial_query
    (
        initial_image,
        initial_candidate_anchors,
        initial_candidate_previews,
    ) = render(current_query)
    current_image = initial_image
    current_candidate_anchors = initial_candidate_anchors
    current_candidate_previews = initial_candidate_previews
    turns = trajectory.get("turns")
    turns_list = turns if isinstance(turns, list) else []
    frames: list[RetrievalFrame] = []
    for index, turn in enumerate(turns_list):
        turn_user_message = prompt_builder.build_user_message(
            question=question,
            step=index + 1,
            max_steps=config.max_steps,
            context_images=[],
            retrieval_candidate_anchors=current_candidate_anchors,
        )
        frames.append(
            RetrievalFrame(
                turn_index=index,
                query=current_query,
                image_base64=current_image,
                user_prompt=_with_candidate_preview_text(
                    _first_text(turn_user_message.content),
                    current_candidate_previews,
                ),
                candidate_previews=current_candidate_previews,
            )
        )
        if index + 1 < len(turns_list) and _turn_action_type(turn) == "crop":
            if config.filter_selected_candidates:
                selected_center = _turn_crop_center_key(turn)
                if selected_center is not None:
                    selected_candidate_centers.add(selected_center)
            current_query = (
                build_evidence_retrieval_query(
                    retrieval_question,
                    _turn_evidence_need(turn),
                )
                if uses_evidence_need
                else build_retrieval_query(question, _turn_reasoning(turn))
            )
            (
                current_image,
                current_candidate_anchors,
                current_candidate_previews,
            ) = render(current_query)

    system_message = prompt_builder.build_system_message(
        system_prompt=settings.get_giant_system_prompt(provider=config.provider),
        enable_conch=config.enable_conch,
    )
    user_message = prompt_builder.build_user_message(
        question=question,
        step=1,
        max_steps=config.max_steps,
        context_images=(
            [thumbnail_base64, initial_image]
            if initial_image is not None
            else [thumbnail_base64]
        ),
        retrieval_candidate_anchors=initial_candidate_anchors,
    )

    return RetrievalVisualizationData(
        system_prompt=_first_text(system_message.content),
        user_prompt=_with_candidate_preview_text(
            _first_text(user_message.content),
            initial_candidate_previews,
        ),
        initial_query=initial_query,
        initial_image_base64=initial_image,
        initial_candidate_previews=initial_candidate_previews,
        frames=tuple(frames),
        ground_truth=load_ground_truth(
            trajectory_path=trajectory_path,
            results_json=config.results_json,
            benchmark_csv=config.benchmark_csv,
        ),
    )


def _with_candidate_preview_text(
    prompt: str,
    previews: tuple[tuple[str, str], ...],
) -> str:
    if not previews:
        return prompt
    lines = [prompt, "", "Visual previews for the candidate anchors:"]
    for index, (anchor, _image_base64) in enumerate(previews, start=1):
        lines.extend(["", f"Candidate {anchor}:", "[image]"])
    return "\n".join(lines)


def load_ground_truth(
    *,
    trajectory_path: Path,
    results_json: Path | None = None,
    benchmark_csv: Path | None = None,
) -> GroundTruthInfo:
    """Find the scored result and optional answer text for a trajectory."""
    explicit_results = results_json is not None
    result_paths = (
        [results_json]
        if results_json
        else _auto_result_paths(trajectory_path)
    )
    matches: list[tuple[dict[str, Any], str | None]] = []
    item_id_hint = _item_id_from_trajectory_name(trajectory_path)

    for path in result_paths:
        if path is None:
            continue
        if not path.is_file():
            if explicit_results:
                raise ValueError(f"Results JSON not found: {path}")
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid results JSON {path}: {exc}") from exc
        benchmark_name = document.get("benchmark_name")
        records = document.get("results")
        if not isinstance(records, list):
            raise ValueError(f"Results JSON has no results list: {path}")
        for record in records:
            if isinstance(record, dict) and _result_matches_trajectory(
                record, trajectory_path, item_id_hint
            ):
                matches.append(
                    (record, str(benchmark_name) if benchmark_name else None)
                )

    if not matches:
        if explicit_results:
            raise ValueError(
                f"No result in {results_json} matches trajectory {trajectory_path.name}"
            )
        return GroundTruthInfo(available=False)
    if len(matches) != 1:
        raise ValueError(
            f"Multiple benchmark results match trajectory {trajectory_path.name}"
        )

    record, benchmark_name = matches[0]
    item_id = str(record.get("item_id") or item_id_hint or "")
    truth_label = _optional_int(record.get("truth_label"))
    predicted_label = _optional_int(record.get("predicted_label"))
    prediction = str(record.get("prediction") or "").strip()
    if truth_label is None:
        raise ValueError("Matched benchmark result is missing truth_label")

    options = _load_options(
        trajectory_path=trajectory_path,
        item_id=item_id,
        benchmark_name=benchmark_name,
        benchmark_csv=benchmark_csv,
    )
    truth_text = _format_labeled_answer(truth_label, options, benchmark_name)
    if predicted_label is not None:
        model_text = _format_labeled_answer(predicted_label, options, benchmark_name)
    else:
        model_text = prediction or "Unavailable"
    correct = record.get("correct")
    result = (
        "Correct"
        if correct is True
        else "Incorrect"
        if correct is False
        else "Unknown"
    )
    return GroundTruthInfo(
        available=True,
        model_answer=model_text,
        correct_answer=truth_text,
        result=result,
    )


def _auto_result_paths(trajectory_path: Path) -> list[Path]:
    subset_dir = trajectory_path.parent.parent
    return sorted(subset_dir.glob("*_results.json"))


def _auto_csv_paths(trajectory_path: Path) -> list[Path]:
    try:
        run_root = trajectory_path.parents[3]
        subset = trajectory_path.parent.parent.name
    except IndexError:
        return []
    return sorted((run_root / "inputs").glob(f"{subset}_split_*.csv"))


def _load_options(
    *,
    trajectory_path: Path,
    item_id: str,
    benchmark_name: str | None,
    benchmark_csv: Path | None,
) -> list[str] | None:
    explicit_csv = benchmark_csv is not None
    csv_paths = [benchmark_csv] if benchmark_csv else _auto_csv_paths(trajectory_path)
    matches: list[list[str]] = []
    for path in csv_paths:
        if path is None:
            continue
        if not path.is_file():
            if explicit_csv:
                raise ValueError(f"Benchmark CSV not found: {path}")
            continue
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                row_id = (
                    row.get("benchmark_id")
                    or row.get("id")
                    or row.get("image_path")
                )
                if str(row_id or "") != item_id:
                    continue
                if benchmark_name and row.get("benchmark_name") != benchmark_name:
                    continue
                options_text = (row.get("options") or "").strip()
                matches.append(
                    BenchmarkItemLoader.parse_options(options_text)
                    if options_text
                    else []
                )
    if not matches:
        if explicit_csv:
            raise ValueError(
                f"Item {item_id!r} not found in benchmark CSV {benchmark_csv}"
            )
        return None
    unique = {tuple(options) for options in matches}
    if len(unique) != 1:
        raise ValueError(f"Multiple benchmark CSV rows disagree for item {item_id!r}")
    options = list(next(iter(unique)))
    return options or None


def _result_matches_trajectory(
    record: dict[str, Any], trajectory_path: Path, item_id_hint: str | None
) -> bool:
    record_id = str(record.get("item_id") or "")
    record_path_text = record.get("trajectory_file")
    record_path = Path(str(record_path_text)) if record_path_text else None
    if record_path is not None:
        path_matches = record_path.name == trajectory_path.name
        try:
            path_matches = path_matches or (
                record_path.resolve() == trajectory_path.resolve()
            )
        except OSError:
            pass
        return path_matches and (
            item_id_hint is None or record_id == item_id_hint
        )
    return item_id_hint is not None and record_id == item_id_hint


def _item_id_from_trajectory_name(path: Path) -> str | None:
    match = re.fullmatch(r"(.+)_run\d+", path.stem)
    return match.group(1) if match else None


def _format_labeled_answer(
    label: int, options: list[str] | None, benchmark_name: str | None
) -> str:
    option: str | None = None
    if options:
        index = label if (benchmark_name or "").lower() == "panda" else label - 1
        if 0 <= index < len(options):
            option = options[index]
    return f"{label} — {option}" if option else str(label)


def _metadata_from_trajectory(
    trajectory: dict[str, Any], wsi_path: str
) -> WSIMetadata:
    width = _positive_int(trajectory.get("slide_width"), "slide_width")
    height = _positive_int(trajectory.get("slide_height"), "slide_height")
    raw_dimensions = trajectory.get("level_dimensions")
    dimensions = (
        tuple((int(pair[0]), int(pair[1])) for pair in raw_dimensions)
        if isinstance(raw_dimensions, list) and raw_dimensions
        else ((width, height),)
    )
    raw_downsamples = trajectory.get("level_downsamples")
    downsamples = (
        tuple(float(value) for value in raw_downsamples)
        if isinstance(raw_downsamples, list) and raw_downsamples
        else (1.0,)
    )
    return WSIMetadata(
        path=wsi_path,
        width=width,
        height=height,
        level_count=len(dimensions),
        level_dimensions=dimensions,
        level_downsamples=downsamples,
        vendor="trajectory",
        mpp_x=_optional_float(trajectory.get("mpp_x")),
        mpp_y=_optional_float(trajectory.get("mpp_y")),
    )


def _decode_thumbnail(encoded: str) -> Image.Image:
    try:
        return Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Unable to decode trajectory thumbnail: {exc}") from exc


def _encode_jpeg(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=settings.JPEG_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _turn_action_type(turn: object) -> str:
    if not isinstance(turn, dict):
        return "unknown"
    response = turn.get("response")
    response_dict = response if isinstance(response, dict) else {}
    action = response_dict.get("action", turn.get("action"))
    if isinstance(action, dict):
        return str(action.get("action_type", "unknown"))
    return str(action) if isinstance(action, str) else "unknown"



def _turn_crop_center_key(turn: object) -> tuple[str, str] | None:
    if not isinstance(turn, dict):
        return None
    response = turn.get("response")
    response_dict = response if isinstance(response, dict) else {}
    action = response_dict.get("action", turn.get("action"))
    if not isinstance(action, dict):
        return None
    center_x = _optional_float(action.get("center_x_ratio"))
    center_y = _optional_float(action.get("center_y_ratio"))
    if center_x is None or center_y is None:
        return None
    return _retrieval_anchor_key(center_x, center_y)


def _retrieval_anchor_key(x_ratio: float, y_ratio: float) -> tuple[str, str]:
    return (f"{x_ratio:.3f}", f"{y_ratio:.3f}")


def _turn_reasoning(turn: object) -> str:
    if not isinstance(turn, dict):
        return ""
    response = turn.get("response")
    response_dict = response if isinstance(response, dict) else {}
    return str(turn.get("reasoning") or response_dict.get("reasoning") or "")


def _turn_evidence_need(turn: object) -> str:
    if not isinstance(turn, dict):
        raise ValueError("Evidence Need trajectory turn must be an object")
    response = turn.get("response")
    response_dict = response if isinstance(response, dict) else {}
    evidence_need = turn.get("evidence_need") or response_dict.get("evidence_need")
    if not isinstance(evidence_need, str) or not evidence_need.strip():
        raise ValueError("Crop turn is missing evidence_need")
    return evidence_need.strip()


def _first_text(content: list[Any]) -> str:
    for item in content:
        if getattr(item, "type", None) == "text" and getattr(item, "text", None):
            return str(item.text)
    return ""


def _required_string(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Trajectory is missing {key}")
    return value


def _positive_int(value: object, field: str) -> int:
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Trajectory is missing valid {field}") from exc
    if parsed <= 0:
        raise ValueError(f"Trajectory is missing valid {field}")
    return parsed


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
