from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from stager.retrieval.clam_coordinates import ClamCoordinateResult
from stager.retrieval import preprocess as preprocess_module
from stager.retrieval.preprocess import (
    NoTissuePatchesError,
    preprocess_slide,
)
from stager.slides.exceptions import WSIOpenError
from stager.slides.primitives import Region
from stager.slides.types import WSIMetadata


def _metadata(path: Path, width: int = 8192, height: int = 8192) -> WSIMetadata:
    return WSIMetadata(
        path=str(path),
        width=width,
        height=height,
        level_count=1,
        level_dimensions=((width, height),),
        level_downsamples=(1.0,),
        vendor="test",
        mpp_x=None,
        mpp_y=None,
    )


def _coordinate_result() -> ClamCoordinateResult:
    return ClamCoordinateResult(
        regions=tuple(
            Region(x=x, y=y, width=4096, height=4096)
            for y in (0, 4096)
            for x in (0, 4096)
        ),
        segmentation_level=0,
        segmentation_downsample=(1.0, 1.0),
    )


class _Encoder:
    encoder_name = "plip"
    model_name = "fake-plip"

    def __init__(self) -> None:
        self.values: list[int] = []

    def preprocess_image(self, image: Image.Image) -> int:
        value = int(image.getpixel((0, 0))[0])
        self.values.append(value)
        return value

    def encode_preprocessed_images(self, tensors: list[int]) -> np.ndarray:
        return np.asarray([[float(value + 1), 1.0] for value in tensors])


def test_preprocess_preserves_order_normalizes_and_resumes(tmp_path: Path) -> None:
    slide = tmp_path / "slide.svs"
    slide.write_bytes(b"wsi")
    reader = MagicMock()
    reader.__enter__.return_value = reader
    reader.__exit__.return_value = None
    reader.get_metadata.return_value = _metadata(slide)
    reader.get_thumbnail.return_value = Image.new("RGB", (8, 8), "white")
    reader.read_region.side_effect = [
        Image.new("RGB", (2, 2), (value, 0, 0)) for value in range(4)
    ]
    encoder = _Encoder()

    with (
        patch("stager.retrieval.preprocess.WSIReader", return_value=reader),
        patch(
            "stager.retrieval.preprocess.generate_clam_patch_regions",
            return_value=_coordinate_result(),
        ),
    ):
        target = preprocess_slide(
            slide,
            output_dir=tmp_path / "cache",
            encoder=encoder,
            batch_size=2,
        )
        resumed = preprocess_slide(
            slide,
            output_dir=tmp_path / "cache",
            encoder=encoder,
            batch_size=2,
        )

    assert resumed == target
    assert encoder.values == [0, 1, 2, 3]
    embeddings = np.load(target / "embeddings.npy", allow_pickle=False)
    assert embeddings.shape == (4, 2)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0)
    assert sorted(path.name for path in target.iterdir()) == [
        "bboxes.npy",
        "embeddings.npy",
        "metadata.json",
    ]
    metadata = json.loads((target / "metadata.json").read_text())
    assert metadata["encoder_name"] == "plip"
    assert metadata["model_name"] == "fake-plip"


def test_zero_clam_patches_does_not_publish_cache(tmp_path: Path) -> None:
    slide = tmp_path / "empty.svs"
    slide.write_bytes(b"wsi")
    reader = MagicMock()
    reader.__enter__.return_value = reader
    reader.__exit__.return_value = None
    reader.get_metadata.return_value = _metadata(slide)
    empty_result = ClamCoordinateResult(
        regions=(),
        segmentation_level=0,
        segmentation_downsample=(1.0, 1.0),
    )

    with (
        patch("stager.retrieval.preprocess.WSIReader", return_value=reader),
        patch(
            "stager.retrieval.preprocess.generate_clam_patch_regions",
            return_value=empty_result,
        ),
        pytest.raises(NoTissuePatchesError, match="No CLAM tissue patches"),
    ):
        preprocess_slide(
            slide,
            output_dir=tmp_path / "cache",
            encoder=_Encoder(),
        )

    assert not (tmp_path / "cache" / slide.stem).exists()


class _CoordinateReader:
    instances: list[_CoordinateReader] = []

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.closed = False
        self.instances.append(self)

    def __enter__(self) -> _CoordinateReader:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True

    def get_metadata(self) -> WSIMetadata:
        return _metadata(self.path)

    def get_thumbnail(self, _size: tuple[int, int]) -> Image.Image:
        return Image.new("RGB", (8, 8), "white")

    def read_region(
        self,
        location: tuple[int, int],
        *,
        level: int,
        size: tuple[int, int],
    ) -> Image.Image:
        assert level == 0
        assert size == (4096, 4096)
        x, y = location
        value = y // 4096 * 2 + x // 4096
        return Image.new("RGB", (2, 2), (value, 0, 0))


def test_parallel_prefetch_preserves_order_and_closes_readers(
    tmp_path: Path,
) -> None:
    slide = tmp_path / "slide.svs"
    slide.write_bytes(b"wsi")
    encoder = _Encoder()
    _CoordinateReader.instances.clear()

    with (
        patch("stager.retrieval.preprocess.WSIReader", _CoordinateReader),
        patch(
            "stager.retrieval.preprocess.generate_clam_patch_regions",
            return_value=_coordinate_result(),
        ),
    ):
        target = preprocess_slide(
            slide,
            output_dir=tmp_path / "parallel-cache",
            encoder=encoder,
            batch_size=2,
            num_workers=2,
            prefetch_batches=1,
        )

    embeddings = np.load(target / "embeddings.npy", allow_pickle=False)
    expected = np.asarray([[value + 1.0, 1.0] for value in range(4)])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(embeddings, expected.astype(np.float32))
    assert len(_CoordinateReader.instances) >= 2
    assert all(reader.closed for reader in _CoordinateReader.instances)


def test_cli_skips_zero_patch_slide_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_slide = tmp_path / "empty.svs"
    valid_slide = tmp_path / "valid.svs"
    empty_slide.write_bytes(b"empty")
    valid_slide.write_bytes(b"valid")
    target = tmp_path / "cache" / valid_slide.stem
    preprocess_mock = MagicMock(
        side_effect=[NoTissuePatchesError("no patches"), target]
    )
    monkeypatch.setattr(
        preprocess_module,
        "discover_wsi_paths",
        lambda _path: [empty_slide, valid_slide],
    )
    monkeypatch.setattr(
        preprocess_module, "create_retrieval_encoder", MagicMock(return_value=_Encoder())
    )
    monkeypatch.setattr(preprocess_module, "preprocess_slide", preprocess_mock)
    monkeypatch.setattr(
        "sys.argv",
        [
            "preprocess",
            "--input",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "cache"),
        ],
    )

    preprocess_module.main()

    captured = capsys.readouterr()
    assert "Skipped empty.svs" in captured.err
    assert "Cached valid.svs" in captured.out
    assert "Finished: 1 cached, 1 skipped with no CLAM patches" in captured.out
    assert preprocess_mock.call_count == 2


def test_cli_skips_unreadable_slide_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken_slide = tmp_path / "broken.svs"
    valid_slide = tmp_path / "valid.svs"
    target = tmp_path / "cache" / valid_slide.stem
    preprocess_mock = MagicMock(
        side_effect=[WSIOpenError("corrupt slide", path=broken_slide), target]
    )
    monkeypatch.setattr(
        preprocess_module,
        "discover_wsi_paths",
        lambda _path: [broken_slide, valid_slide],
    )
    monkeypatch.setattr(
        preprocess_module, "create_retrieval_encoder", MagicMock(return_value=_Encoder())
    )
    monkeypatch.setattr(preprocess_module, "preprocess_slide", preprocess_mock)
    monkeypatch.setattr(
        "sys.argv",
        [
            "preprocess",
            "--input",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "cache"),
            "--skip-unreadable",
        ],
    )

    preprocess_module.main()

    captured = capsys.readouterr()
    assert "Skipped unreadable broken.svs" in captured.err
    assert "Unreadable slides:" in captured.err
    assert "Cached valid.svs" in captured.out
    assert "1 skipped as unreadable" in captured.out
    assert preprocess_mock.call_count == 2


def test_cli_unreadable_slide_fails_without_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_slide = tmp_path / "broken.svs"
    error = WSIOpenError("corrupt slide", path=broken_slide)
    monkeypatch.setattr(
        preprocess_module,
        "discover_wsi_paths",
        lambda _path: [broken_slide],
    )
    monkeypatch.setattr(
        preprocess_module, "create_retrieval_encoder", MagicMock(return_value=_Encoder())
    )
    monkeypatch.setattr(
        preprocess_module,
        "preprocess_slide",
        MagicMock(side_effect=error),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "preprocess",
            "--input",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "cache"),
        ],
    )

    with pytest.raises(WSIOpenError, match="corrupt slide"):
        preprocess_module.main()
