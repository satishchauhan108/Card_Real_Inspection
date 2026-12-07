from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any

import cv2
import numpy as np

from .config import DATA_DIR, PARTS_JSON, VIEWS, TEST_IMAGES


@dataclass
class ViewData:
    view_name: str
    cad_path: Path
    reference_path: Path
    mask_path: Path
    json_path: Path
    cad_bgr: np.ndarray
    reference_bgr: np.ndarray
    mask_rgb: np.ndarray
    parts: list[dict[str, Any]]


def read_image(path: Path) -> np.ndarray:
    """Read an image as an OpenCV BGR array and fail with a useful message."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {path}\n"
            "Check that the file exists and that its name matches exactly."
        )
    return image


def read_mask_rgb(path: Path) -> np.ndarray:
    """Read mask as RGB so the label channel is not confused with OpenCV's BGR."""
    from PIL import Image

    if not path.exists():
        raise FileNotFoundError(f"Mask file not found: {path}")
    return np.asarray(Image.open(path).convert("RGB"))


def load_parts_json(path: Path) -> list[dict[str, Any]]:
    """Load the supplied JSON format (a dictionary containing a list of parts)."""
    if not path.exists():
        raise FileNotFoundError(f"Parts JSON not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, list):
        parts = payload
    elif isinstance(payload, dict):
        parts = next((value for value in payload.values() if isinstance(value, list)), None)
    else:
        parts = None

    if not isinstance(parts, list):
        raise ValueError("Unexpected JSON structure: expected a list of component records.")

    required = {"Name", "StencilValue"}
    for index, part in enumerate(parts):
        if not isinstance(part, dict) or not required.issubset(part):
            raise ValueError(
                f"JSON component at index {index} must contain Name and StencilValue."
            )
        part["StencilValue"] = int(part["StencilValue"])

    return parts


def load_view(view_name: str, data_dir: Path = DATA_DIR) -> ViewData:
    if view_name not in VIEWS:
        raise ValueError(f"Unknown view '{view_name}'. Choose from: {', '.join(VIEWS)}")

    info = VIEWS[view_name]
    cad_path = data_dir / info["cad"]
    reference_path = data_dir / info["real_reference"]
    mask_path = data_dir / info["mask"]
    json_path = data_dir / PARTS_JSON

    return ViewData(
        view_name=view_name,
        cad_path=cad_path,
        reference_path=reference_path,
        mask_path=mask_path,
        json_path=json_path,
        cad_bgr=read_image(cad_path),
        reference_bgr=read_image(reference_path),
        mask_rgb=read_mask_rgb(mask_path),
        parts=load_parts_json(json_path),
    )


def load_test_image(filename: str, data_dir: Path = DATA_DIR) -> np.ndarray:
    return read_image(data_dir / filename)


def available_test_images(data_dir: Path = DATA_DIR) -> list[str]:
    return [name for name in TEST_IMAGES if (data_dir / name).exists()]
