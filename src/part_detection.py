from typing import Any

import cv2
import numpy as np

from .config import FRONT_FASTENER_GROUPS, ROI_PADDING
from .mask_processor import build_group_mask, group_bbox
from .image_registration import warp_mask_to_real


def build_fastener_rois(
    label_mask: np.ndarray,
    real_shape: tuple[int, ...],
    homography: np.ndarray,
    padding: int = ROI_PADDING,
) -> list[dict[str, Any]]:
    """Project the five CAD front-fastener groups into real-image coordinates."""
    height, width = real_shape[:2]
    output = []

    for group in FRONT_FASTENER_GROUPS:
        cad_group_mask = build_group_mask(label_mask, group["stencil_values"])
        real_group_mask = warp_mask_to_real(
            cad_group_mask,
            homography,
            (width, height),
        )
        bbox = group_bbox(real_group_mask)
        if bbox is None:
            output.append({**group, "bbox": None, "visible_in_cad_mask": False})
            continue

        x1, y1, x2, y2 = bbox
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(width, x2 + padding)
        y2 = min(height, y2 + padding)
        output.append({
            **group,
            "bbox": [x1, y1, x2, y2],
            "visible_in_cad_mask": True,
            "projected_mask": real_group_mask,
        })

    return output


def compare_fastener_groups(
    reference_bgr: np.ndarray,
    candidate_bgr: np.ndarray,
    rois: list[dict[str, Any]],
    compare_function,
    decision_function,
) -> list[dict[str, Any]]:
    results = []
    for roi in rois:
        if not roi.get("visible_in_cad_mask") or roi.get("bbox") is None:
            results.append({**roi, "status": "NOT_VISIBLE_IN_CAD"})
            continue

        x1, y1, x2, y2 = roi["bbox"]
        ref_crop = reference_bgr[y1:y2, x1:x2]
        cand_crop = candidate_bgr[y1:y2, x1:x2]

        # Search a wider neighbourhood so a fastener shifted slightly from its
        # nominal location can still be recognised as physically present.
        search_padding = 65
        sx1, sy1 = max(0, x1 - search_padding), max(0, y1 - search_padding)
        sx2 = min(candidate_bgr.shape[1], x2 + search_padding)
        sy2 = min(candidate_bgr.shape[0], y2 + search_padding)
        cand_search = candidate_bgr[sy1:sy2, sx1:sx2]

        metrics = compare_function(ref_crop, cand_crop)
        from .edge_matching import best_template_match
        metrics.update(best_template_match(ref_crop, cand_search))
        decision = decision_function(metrics)
        results.append({
            "key": roi["key"],
            "label": roi["label"],
            "stencil_values": roi["stencil_values"],
            "bbox": roi["bbox"],
            "status": decision["status"],
            "ssim": decision["ssim"],
            "edge_iou": decision["edge_iou"],
            "edge_density_ratio": decision["edge_density_ratio"],
            "template_match": decision["template_match"],
            "similarity": decision["similarity"],
            "template_scale": decision["template_scale"],
            # Presence and appearance anomaly are separate output fields.
            "visual_anomaly": decision.get("visual_anomaly", False),
            "appearance_status": decision.get("appearance_status", "NORMAL"),
            "anomaly_reasons": decision.get("anomaly_reasons", []),
        })
    return results
