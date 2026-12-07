from pathlib import Path
from typing import Any

import cv2
import numpy as np


def get_label_plane(mask_rgb: np.ndarray) -> np.ndarray:
    """Extract the integer label plane from the uploaded RGB BMP mask.

    In the supplied files, the first RGB channel contains StencilValue and
    the other two channels are zero. The fallback below handles a different
    channel layout by selecting the channel with the most non-zero pixels.
    """
    if mask_rgb.ndim == 2:
        return mask_rgb.astype(np.uint8)
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] < 3:
        raise ValueError(f"Unsupported mask shape: {mask_rgb.shape}")

    nonzero_counts = [int(np.count_nonzero(mask_rgb[:, :, i])) for i in range(3)]
    channel_index = int(np.argmax(nonzero_counts))
    return mask_rgb[:, :, channel_index].astype(np.uint8)


def resize_label_mask(label_mask: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize label mask to (width, height), preserving integer IDs."""
    target_width, target_height = target_size
    return cv2.resize(
        label_mask,
        (target_width, target_height),
        interpolation=cv2.INTER_NEAREST,
    )


def make_part_mask(label_mask: np.ndarray, stencil_value: int) -> np.ndarray:
    return (label_mask == int(stencil_value)).astype(np.uint8) * 255


def extract_part_statistics(
    label_mask: np.ndarray,
    parts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return per-part pixel area, bounding box and centroid in CAD pixels."""
    output = []
    for part in parts:
        value = int(part["StencilValue"])
        binary = (label_mask == value).astype(np.uint8)
        ys, xs = np.where(binary > 0)

        if len(xs) == 0:
            output.append({
                "name": part["Name"],
                "stencil_value": value,
                "area_pixels": 0,
                "bbox": None,
                "centroid": None,
            })
            continue

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        output.append({
            "name": part["Name"],
            "stencil_value": value,
            "area_pixels": int(len(xs)),
            "bbox": [x_min, y_min, x_max + 1, y_max + 1],
            "centroid": [float(xs.mean()), float(ys.mean())],
        })

    return output


def build_group_mask(label_mask: np.ndarray, stencil_values: list[int]) -> np.ndarray:
    """Build a clean group mask from the largest connected region of each ID.

    The supplied BMPs contain tiny isolated label fragments in addition to the
    main component region. Keeping the largest connected component per stencil
    value prevents those fragments from expanding a component ROI across the
    complete CAD image.
    """
    group = np.zeros(label_mask.shape, dtype=np.uint8)
    for value in stencil_values:
        binary = (label_mask == int(value)).astype(np.uint8)
        count, component_labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if count <= 1:
            continue
        largest_index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        largest_area = int(stats[largest_index, cv2.CC_STAT_AREA])
        if largest_area > 0:
            group[component_labels == largest_index] = 255
    return group


def group_bbox(group_mask: np.ndarray) -> tuple[int, int, int, int] | None:
    points = cv2.findNonZero(group_mask)
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    return x, y, x + width, y + height
