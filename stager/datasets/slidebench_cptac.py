"""SlideBench-VQA/Caption-CPTAC (TCIA PathDB) helpers for WSI acquisition.

The SlideBench-VQA-CPTAC and SlideBench-Caption-CPTAC CSVs (from the SlideChat
dataset) reference slides by CPTAC barcode (e.g. `C3L-00081-21`) plus a tumor
code (e.g. `CM`, `LSCC`, `LUAD`, `UCEC`, `CCRCC`). Unlike TCGA, these slides
are not on the GDC: the underlying whole-slide images are hosted on TCIA's
PathDB (`pathdb.cancerimagingarchive.net`), a public, unauthenticated JSON API
that is separate from TCIA's radiology-oriented NBIA REST API.

PathDB exposes an `imageid` field per slide that matches the SlideBench
barcode exactly, and a direct HTTPS URL to the original pyramidal `.svs`
file. PathDB does not publish a file size in its metadata, and a plain GET
omits `Content-Length` too, but the server does honor `Range` requests: a
`Range: bytes=0-0` probe returns a `Content-Range: bytes 0-0/<total>` header
that reveals the true size, which we use for free-space checks and
byte-exact completion verification.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import httpx

logger = logging.getLogger(__name__)

PATHDB_BASE_URL = "https://pathdb.cancerimagingarchive.net"

# TCIA PathDB taxonomy term ids for the CPTAC pathology collections referenced
# by SlideBench (verified against https://pathdb.cancerimagingarchive.net/collections).
_COLLECTION_TIDS: dict[str, int] = {
    "CCRCC": 522,
    "CM": 523,
    "LSCC": 527,
    "LUAD": 528,
    "UCEC": 532,
}

_MAX_ATTEMPTS = 8
_RETRY_BACKOFF_SECONDS = 5.0

_T = TypeVar("_T")


class _SizeMismatchError(RuntimeError):
    """A download completed but produced the wrong number of bytes."""


_RETRYABLE_EXCEPTIONS = (httpx.TransportError, httpx.HTTPStatusError, _SizeMismatchError)


def _with_retries(fn: Callable[[], _T], *, description: str) -> _T:
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            return fn()
        except _RETRYABLE_EXCEPTIONS as exc:
            if attempt == _MAX_ATTEMPTS:
                raise
            wait_seconds = _RETRY_BACKOFF_SECONDS * attempt
            logger.warning(
                "Retrying after transient PathDB error (%s): attempt %d/%d, "
                "error=%s, waiting %.1fs",
                description,
                attempt,
                _MAX_ATTEMPTS,
                exc,
                wait_seconds,
            )
            time.sleep(wait_seconds)
    raise AssertionError("unreachable")  # pragma: no cover


def _is_safe_filename(filename: str) -> bool:
    """Validate that filename is a safe basename without path components."""
    if not filename or filename in (".", ".."):
        return False
    if "/" in filename or "\\" in filename:
        return False
    if ".." in filename:
        return False
    if ":" in filename:
        return False
    return True


def read_slidebench_slides(csv_paths: list[Path]) -> dict[str, str]:
    """Return a mapping of CPTAC slide barcode -> tumor code from SlideBench CSV(s)."""
    slides: dict[str, str] = {}
    for csv_path in csv_paths:
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                slide = (row.get("Slide") or "").strip()
                tumor = (row.get("Tumor") or "").strip()
                if not slide or not tumor:
                    raise ValueError(
                        f"SlideBench-CPTAC row missing Slide or Tumor in {csv_path}"
                    )
                existing = slides.get(slide)
                if existing is not None and existing != tumor:
                    raise ValueError(
                        f"Conflicting tumor code for slide {slide!r}: "
                        f"{existing!r} vs {tumor!r}"
                    )
                slides[slide] = tumor

    if not slides:
        raise ValueError("No slide barcodes found in SlideBench-CPTAC CSV(s)")
    return slides


def _fetch_collection_images(tid: int) -> dict[str, str]:
    """Return `{barcode: wsi_download_url}` for every slide in a PathDB collection."""
    images: dict[str, str] = {}
    page = 0

    with httpx.Client(timeout=60.0) as client:
        while True:
            def _get(page: int = page) -> httpx.Response:
                resp = client.get(
                    f"{PATHDB_BASE_URL}/listofimages/{tid}",
                    params={"_format": "json", "page": page},
                )
                resp.raise_for_status()
                return resp

            resp = _with_retries(_get, description=f"PathDB listofimages tid={tid} page={page}")
            hits = resp.json()
            if not hits:
                break

            for hit in hits:
                imageid = hit.get("imageid") or []
                wsiimage = hit.get("field_wsiimage") or []
                if not imageid or not wsiimage:
                    continue
                barcode = str(imageid[0]["value"])
                url = str(wsiimage[0]["url"]).replace("http://", "https://", 1)
                images[barcode] = url

            page += 1

    return images


def fetch_pathdb_urls_by_slide(
    slide_to_tumor: dict[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Resolve slide barcodes to PathDB download URLs via their tumor collections.

    Returns `(barcode -> download_url, unresolved_barcodes)`.
    """
    unknown_tumors = sorted(set(slide_to_tumor.values()) - set(_COLLECTION_TIDS))
    if unknown_tumors:
        raise ValueError(
            f"Unknown CPTAC tumor code(s) with no known PathDB collection: {unknown_tumors}"
        )

    needed_tids = sorted({_COLLECTION_TIDS[t] for t in slide_to_tumor.values()})

    resolved: dict[str, str] = {}
    for tid in needed_tids:
        collection_images = _fetch_collection_images(tid)
        for barcode in slide_to_tumor:
            if barcode in collection_images:
                resolved[barcode] = collection_images[barcode]

    missing = [b for b in slide_to_tumor if b not in resolved]
    return resolved, missing


def _probe_size(client: httpx.Client, url: str) -> int | None:
    """Return the true file size via a `Range: bytes=0-0` probe, if supported."""
    resp = client.get(url, headers={"Range": "bytes=0-0"})
    resp.raise_for_status()
    if resp.status_code != 206:
        return None
    content_range = resp.headers.get("Content-Range", "")
    total = content_range.rsplit("/", 1)[-1] if "/" in content_range else ""
    return int(total) if total.isdigit() else None


def download_slide(
    *,
    barcode: str,
    url: str,
    out_dir: Path,
    reserve_bytes: int,
) -> Path:
    """Download one slide's `.svs` into `out_dir/<barcode>.svs`.

    Probes the true size via a `Range` request (PathDB omits `Content-Length`
    on a plain GET) and uses it for the free-space check and to verify the
    download completed with the right number of bytes.
    """
    if not _is_safe_filename(f"{barcode}.svs"):
        raise ValueError(f"Invalid slide barcode {barcode!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    dest_path = out_dir / f"{barcode}.svs"
    tmp_path = out_dir / f"{barcode}.svs.part"

    def _attempt() -> None:
        timeout = httpx.Timeout(60.0, read=None)
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            expected_size = _probe_size(client, url)

            if dest_path.exists():
                existing_size = dest_path.stat().st_size
                if expected_size is None or existing_size == expected_size:
                    return

            if expected_size is not None:
                free_bytes = shutil.disk_usage(out_dir).free
                if free_bytes < expected_size + reserve_bytes:
                    raise RuntimeError(
                        f"Not enough free space to download {barcode} "
                        f"({expected_size / 1024**3:.2f} GiB). "
                        f"Free: {free_bytes / 1024**3:.2f} GiB; "
                        f"reserve: {reserve_bytes / 1024**3:.2f} GiB."
                    )

            if tmp_path.exists():
                tmp_path.unlink()

            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            actual_size = tmp_path.stat().st_size
            if actual_size == 0 or (
                expected_size is not None and actual_size != expected_size
            ):
                tmp_path.unlink(missing_ok=True)
                raise _SizeMismatchError(
                    f"Downloaded size mismatch for {barcode}: "
                    f"expected {expected_size}, got {actual_size}"
                )

            tmp_path.replace(dest_path)

    _with_retries(_attempt, description=f"download {barcode}")
    return dest_path


SLIDEBENCH_CPTAC_BENCHMARK = "slidebench_cptac"
SLIDEBENCH_CPTAC_TUMORS = ("CM", "LSCC", "LUAD", "UCEC")
GIANT_EVAL_COLUMNS = (
    "benchmark_name",
    "benchmark_id",
    "image_path",
    "answer",
    "options",
    "image_exists",
    "patch_exists",
    "is_valid",
    "metric_type",
    "file_id",
    "prompt",
    "tumor",
    "case_prefix",
    "source_id",
)


def case_prefix_for_slide(slide: str) -> str:
    """Return the CPTAC case prefix used for clustered evaluation."""
    parts = slide.strip().split("-")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"Unexpected CPTAC slide barcode: {slide!r}")
    return "-".join(parts[:2])


def convert_slidebench_vqa_rows(
    csv_path: Path,
    *,
    wsi_root: Path | None = None,
) -> list[dict[str, str]]:
    """Convert the released SlideBench-VQA-CPTAC CSV to GIANT benchmark rows."""
    required = {
        "ID",
        "Slide",
        "Tumor",
        "Question",
        "A",
        "B",
        "C",
        "D",
        "Answer",
    }
    converted: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_slides: set[str] = set()
    missing_wsis: list[str] = []

    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing_columns = sorted(required - set(reader.fieldnames or []))
        if missing_columns:
            raise ValueError(
                f"SlideBench-VQA-CPTAC CSV missing columns: {missing_columns}"
            )

        for row_number, row in enumerate(reader, start=2):
            source_id = (row.get("ID") or "").strip()
            slide = (row.get("Slide") or "").strip()
            tumor = (row.get("Tumor") or "").strip()
            question = (row.get("Question") or "").strip()
            answer_letter = (row.get("Answer") or "").strip().upper()
            options = [(row.get(letter) or "").strip() for letter in "ABCD"]

            if not source_id or not slide or not question:
                raise ValueError(
                    f"SlideBench-VQA-CPTAC row {row_number} has an empty "
                    "ID, Slide, or Question"
                )
            if source_id in seen_ids:
                raise ValueError(f"Duplicate SlideBench source ID: {source_id}")
            if slide in seen_slides:
                raise ValueError(f"Duplicate SlideBench VQA slide: {slide}")
            if tumor not in SLIDEBENCH_CPTAC_TUMORS:
                raise ValueError(
                    f"Unexpected CPTAC tumor code {tumor!r} in row {row_number}"
                )
            if any(not option for option in options):
                raise ValueError(
                    f"SlideBench-VQA-CPTAC row {row_number} has an empty option"
                )
            if answer_letter not in "ABCD":
                raise ValueError(
                    f"Invalid answer letter {answer_letter!r} in row {row_number}"
                )

            image_path = f"{slide}.svs"
            if wsi_root is not None and not (wsi_root / image_path).is_file():
                missing_wsis.append(image_path)

            seen_ids.add(source_id)
            seen_slides.add(slide)
            converted.append(
                {
                    "benchmark_name": SLIDEBENCH_CPTAC_BENCHMARK,
                    "benchmark_id": f"cptac_{source_id}",
                    "image_path": image_path,
                    "answer": str("ABCD".index(answer_letter) + 1),
                    "options": json.dumps(options, ensure_ascii=False),
                    "image_exists": "True",
                    "patch_exists": "True",
                    "is_valid": "True",
                    "metric_type": "accuracy",
                    "file_id": slide,
                    "prompt": question,
                    "tumor": tumor,
                    "case_prefix": case_prefix_for_slide(slide),
                    "source_id": source_id,
                }
            )

    if not converted:
        raise ValueError("No rows found in SlideBench-VQA-CPTAC CSV")
    if missing_wsis:
        examples = ", ".join(missing_wsis[:10])
        raise FileNotFoundError(
            f"Missing {len(missing_wsis)} CPTAC WSI file(s) under {wsi_root}; "
            f"examples: {examples}"
        )
    return converted


def write_slidebench_vqa_eval_csv(
    source_csv: Path,
    output_csv: Path,
    *,
    wsi_root: Path | None = None,
    rows: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Write deterministic GIANT-format SlideBench-CPTAC evaluation input."""
    converted = (
        rows
        if rows is not None
        else convert_slidebench_vqa_rows(source_csv, wsi_root=wsi_root)
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(GIANT_EVAL_COLUMNS))
        writer.writeheader()
        writer.writerows(converted)
    return converted


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        prog="python -m stager.datasets.slidebench_cptac",
        description="SlideBench-VQA/Caption-CPTAC (TCIA PathDB) helpers for slide acquisition.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    default_csvs = [
        Path("data/slidebench_vqa_cptac/SlideBench-VQA-CPTAC.csv"),
        Path("data/slidebench_vqa_cptac/SlideBench-Caption-CPTAC.csv"),
    ]

    resolve = sub.add_parser(
        "resolve", help="Resolve slide barcodes to PathDB download URLs."
    )
    resolve.add_argument(
        "--csv-path", type=Path, action="append", default=None, dest="csv_paths"
    )

    dl = sub.add_parser("download", help="Download slides via the TCIA PathDB API.")
    dl.add_argument(
        "--csv-path", type=Path, action="append", default=None, dest="csv_paths"
    )
    dl.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory to download into (flat <barcode>.svs layout).",
    )
    dl.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Download only the first N resolved slides (by barcode). 0 = all.",
    )
    dl.add_argument("--reserve-gib", type=float, default=5.0)
    dl.add_argument("--dry-run", action="store_true")

    prepare = sub.add_parser(
        "prepare-eval",
        help="Convert SlideBench-VQA-CPTAC into GIANT benchmark CSV format.",
    )
    prepare.add_argument(
        "--source-csv",
        type=Path,
        default=Path("data/slidebench_vqa_cptac/SlideBench-VQA-CPTAC.csv"),
    )
    prepare.add_argument("--output-csv", type=Path, required=True)
    prepare.add_argument(
        "--wsi-root",
        type=Path,
        default=None,
        help="If set, require every converted <Slide>.svs to exist here.",
    )

    args = parser.parse_args()
    if args.command == "prepare-eval":
        rows = write_slidebench_vqa_eval_csv(
            args.source_csv,
            args.output_csv,
            wsi_root=args.wsi_root,
        )
        print(f"Prepared {len(rows)} SlideBench-CPTAC VQA rows: {args.output_csv}")
        return

    csv_paths = args.csv_paths or default_csvs

    slide_to_tumor = read_slidebench_slides(csv_paths)
    resolved, missing = fetch_pathdb_urls_by_slide(slide_to_tumor)
    logger.info(
        "Resolved SlideBench-CPTAC slides via TCIA PathDB: requested=%d resolved=%d missing=%d",
        len(slide_to_tumor),
        len(resolved),
        len(missing),
    )

    if args.command == "resolve":
        print(f"Requested slides: {len(slide_to_tumor)}")
        print(f"Resolved: {len(resolved)}")
        if missing:
            print(f"\nUnresolved ({len(missing)}):")
            for b in missing:
                print(f"  {b}")
        return

    items = sorted(resolved.items())
    if args.limit > 0:
        items = items[: int(args.limit)]

    print(f"Planned downloads: {len(items)} files")
    if missing:
        print(f"Unresolved (skipped): {len(missing)}")

    if args.dry_run:
        return

    reserve_bytes = int(float(args.reserve_gib) * 1024**3)
    downloaded = 0
    for barcode, url in items:
        path = download_slide(
            barcode=barcode,
            url=url,
            out_dir=args.out_dir,
            reserve_bytes=reserve_bytes,
        )
        downloaded += 1
        logger.info("Downloaded %s -> %s", barcode, path)

    logger.info("Done: downloaded=%d", downloaded)


if __name__ == "__main__":  # pragma: no cover
    main()
