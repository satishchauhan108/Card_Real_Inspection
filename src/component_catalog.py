"""Build a component-by-component inventory from the supplied CAD masks.

This module reports which JSON stencil IDs are represented in each CAD view.
It does NOT infer whether a part is physically present in the real photograph;
that requires a separately validated CAD-to-real inspection method.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DATA_DIR, PARTS_JSON, VIEWS
from .data_loader import load_parts_json, read_image, read_mask_rgb
from .mask_processor import get_label_plane, resize_label_mask, extract_part_statistics


def build_component_catalog(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Return all JSON components with their mask visibility in every view."""
    parts = load_parts_json(data_dir / PARTS_JSON)
    view_stats: dict[str, dict[int, dict[str, Any]]] = {}

    for view_name, info in VIEWS.items():
        cad_path = data_dir / info["cad"]
        mask_path = data_dir / info["mask"]
        cad = read_image(cad_path)
        mask_rgb = read_mask_rgb(mask_path)
        labels = get_label_plane(mask_rgb)
        labels = resize_label_mask(labels, (cad.shape[1], cad.shape[0]))
        stats = extract_part_statistics(labels, parts)
        view_stats[view_name] = {int(item["stencil_value"]): item for item in stats}

    output: list[dict[str, Any]] = []
    for part in parts:
        stencil = int(part["StencilValue"])
        row: dict[str, Any] = {
            "component": str(part["Name"]),
            "stencil_value": stencil,
        }
        visible_views: list[str] = []
        for view_name in VIEWS:
            item = view_stats[view_name][stencil]
            visible = int(item["area_pixels"]) > 0
            row[f"{view_name}_visible_in_mask"] = visible
            row[f"{view_name}_area_px"] = int(item["area_pixels"])
            row[f"{view_name}_bbox"] = item["bbox"]
            if visible:
                visible_views.append(view_name)
        row["represented_in_views"] = ", ".join(visible_views) if visible_views else "None"
        row["mask_view_count"] = len(visible_views)
        output.append(row)

    return output


def colorize_label_mask(label_mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Create a reproducible RGB visualization of integer stencil labels."""
    if label_mask.ndim != 2:
        raise ValueError(f"Expected a 2D label plane; received shape {label_mask.shape}")

    height, width = label_mask.shape
    color = np.zeros((height, width, 3), dtype=np.uint8)
    ids = [int(value) for value in np.unique(label_mask) if int(value) != 0]
    for stencil in ids:
        # Deterministic palette: IDs map to distinct hues across runs.
        hue = (stencil * 37) % 180
        hsv = np.zeros((1, 1, 3), dtype=np.uint8)
        hsv[0, 0] = (hue, 220, 245)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
        color[label_mask == stencil] = rgb

    return color


def overlay_mask_on_cad(cad_bgr: np.ndarray, label_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay a colored CAD label mask on its corresponding CAD render."""
    if cad_bgr.shape[:2] != label_mask.shape:
        label_mask = resize_label_mask(label_mask, (cad_bgr.shape[1], cad_bgr.shape[0]))
    cad_rgb = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2RGB)
    color = colorize_label_mask(label_mask)
    foreground = label_mask > 0
    blended = cad_rgb.copy()
    blended[foreground] = (
        (1.0 - alpha) * cad_rgb[foreground] + alpha * color[foreground]
    ).astype(np.uint8)
    return blended
