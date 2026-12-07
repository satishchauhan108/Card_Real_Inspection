"""Presence classification and independent visual-anomaly flagging.

Presence answers: is there evidence that the expected component exists?
Visual anomaly answers: does its appearance differ from the golden reference?
These are deliberately separate decisions.
"""

from .config import (
    PRESENT_THRESHOLD,
    VISUAL_ANOMALY_SIMILARITY_THRESHOLD,
    VISUAL_ANOMALY_SSIM_THRESHOLD,
    VISUAL_ANOMALY_EDGE_IOU_THRESHOLD,
    VISUAL_ANOMALY_TEMPLATE_THRESHOLD,
)


def classify_similarity(metrics: dict) -> str:
    """Return PRESENT, ABSENT, or UNCERTAIN from local component evidence.

    The rules below are a baseline for the near-identical TestCase2 images.
    They are not production thresholds and must be calibrated with labeled data.
    """
    similarity = float(metrics.get("similarity", 0.0))
    template_match = float(metrics.get("template_match", -1.0))
    edge_ratio = float(metrics.get("edge_density_ratio", 0.0))

    # Absence is asserted only when the expected region is nearly blank and
    # neither the local appearance nor the broader template search finds it.
    if edge_ratio < 0.25 and similarity < 0.80 and template_match < 0.50:
        return "ABSENT"

    # Independent geometric/texture evidence can support presence even when
    # the appearance is unusual. This is what lets us report PRESENT + ANOMALY.
    if template_match >= 0.62:
        return "PRESENT"
    if 0.60 <= edge_ratio <= 1.70:
        return "PRESENT"
    if similarity >= PRESENT_THRESHOLD:
        return "PRESENT"

    return "UNCERTAIN"


def detect_visual_anomaly(metrics: dict, presence_status: str) -> tuple[bool, list[str]]:
    """Flag appearance differences only when at least two signals agree.

    Edge overlap alone is sensitive to resampling, image resolution and mild
    geometric registration differences. We therefore require low structural
    similarity plus either low edge overlap or a weak template match.

    This is still a small-dataset heuristic, not a certified defect classifier.
    """
    if presence_status != "PRESENT":
        return False, []

    reasons: list[str] = []
    ssim = float(metrics.get("ssim", 1.0))
    edge_iou = float(metrics.get("edge_iou", 1.0))
    template_match = float(metrics.get("template_match", 1.0))

    low_structure = ssim < VISUAL_ANOMALY_SSIM_THRESHOLD
    low_edges = edge_iou < VISUAL_ANOMALY_EDGE_IOU_THRESHOLD
    weak_template = template_match < VISUAL_ANOMALY_TEMPLATE_THRESHOLD

    # Require structural mismatch plus an independent geometric/appearance cue.
    if low_structure and low_edges:
        reasons.append(
            f"Structural similarity and edge overlap are low "
            f"(SSIM={ssim:.3f}, edge IoU={edge_iou:.3f})"
        )
    if low_structure and weak_template:
        reasons.append(
            f"Structural similarity and template match are low "
            f"(SSIM={ssim:.3f}, template={template_match:.3f})"
        )

    return bool(reasons), reasons


def add_decision(metrics: dict) -> dict:
    """Add presence and visual-anomaly decisions to the original metrics."""
    result = dict(metrics)
    status = classify_similarity(result)
    visual_anomaly, anomaly_reasons = detect_visual_anomaly(result, status)

    result["status"] = status
    result["visual_anomaly"] = visual_anomaly
    result["anomaly_reasons"] = anomaly_reasons
    result["appearance_status"] = "VISUAL_ANOMALY" if visual_anomaly else "NORMAL"
    return result
