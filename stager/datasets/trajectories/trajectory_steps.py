"""Locate saved navigation trajectories and write their prompt images."""

from __future__ import annotations

import base64
import io


def trajectory_paths(input_path):
    if input_path.is_file():
        return [input_path]
    return sorted(input_path.rglob("trajectories/*_run*.json"))


def case_id_from_trajectory(path):
    name = path.name
    if "_run" in name:
        return name.split("_run", 1)[0]
    return path.stem


def run_id_from_trajectory(path):
    stem = path.stem
    if "_run" in stem:
        return stem.rsplit("_run", 1)[1]
    return "0"


def save_base64_image(image_b64, image_path, overwrite=False):
    if image_path.exists() and not overwrite:
        return
    image_path.parent.mkdir(parents=True, exist_ok=True)
    if not image_b64:
        raise ValueError(f"Missing image base64 for {image_path}")

    raw = base64.b64decode(image_b64)
    errors = []

    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as image:
            image.convert("RGB").save(image_path, format="PNG")
        return
    except ImportError as e:
        errors.append(f"Pillow unavailable: {e}")

    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(raw, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("cv2.imdecode returned None")
        if not cv2.imwrite(str(image_path), image):
            raise ValueError(f"cv2.imwrite failed for {image_path}")
        return
    except ImportError as e:
        errors.append(f"OpenCV/numpy unavailable: {e}")
    except Exception as e:
        errors.append(f"OpenCV failed: {e}")

    try:
        import imageio.v3 as iio

        image = iio.imread(raw)
        iio.imwrite(image_path, image)
        return
    except ImportError as e:
        errors.append(f"imageio unavailable: {e}")
    except Exception as e:
        errors.append(f"imageio failed: {e}")

    raise RuntimeError(
        "Could not save trajectory image as PNG. Install "
        "one image backend: Pillow, OpenCV+numpy, or imageio. Details: "
        + " | ".join(errors)
    )
