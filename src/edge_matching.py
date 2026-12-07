import cv2
import numpy as np


def _ssim_gray(image_a: np.ndarray, image_b: np.ndarray) -> float:
    """Small dependency-free SSIM implementation for equally sized gray crops."""
    a = image_a.astype(np.float32)
    b = image_b.astype(np.float32)

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a_sq
    sigma_b_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b_sq
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab

    numerator = (2 * mu_ab + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    score_map = numerator / np.maximum(denominator, 1e-8)
    return float(np.clip(np.mean(score_map), -1.0, 1.0))


def _edge_iou(image_a: np.ndarray, image_b: np.ndarray) -> float:
    edges_a = cv2.Canny(image_a, 65, 150) > 0
    edges_b = cv2.Canny(image_b, 65, 150) > 0
    union = np.logical_or(edges_a, edges_b).sum()
    if union == 0:
        return 1.0
    intersection = np.logical_and(edges_a, edges_b).sum()
    return float(intersection / union)


def compare_patches(reference_bgr: np.ndarray, candidate_bgr: np.ndarray) -> dict:
    """Compare a real-image crop with the corresponding crop from a golden sample."""
    if reference_bgr.size == 0 or candidate_bgr.size == 0:
        return {"ssim": 0.0, "edge_iou": 0.0, "similarity": 0.0}

    if reference_bgr.shape[:2] != candidate_bgr.shape[:2]:
        candidate_bgr = cv2.resize(
            candidate_bgr,
            (reference_bgr.shape[1], reference_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    ref_gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    cand_gray = cv2.cvtColor(candidate_bgr, cv2.COLOR_BGR2GRAY)

    ssim = _ssim_gray(ref_gray, cand_gray)
    edge_iou = _edge_iou(ref_gray, cand_gray)
    ref_edges = cv2.Canny(ref_gray, 65, 150) > 0
    cand_edges = cv2.Canny(cand_gray, 65, 150) > 0
    ref_edge_density = float(ref_edges.mean())
    candidate_edge_density = float(cand_edges.mean())
    edge_density_ratio = candidate_edge_density / max(ref_edge_density, 1e-6)

    # SSIM reflects local appearance; edge IoU adds a contour check.
    # The score is a similarity metric, not a calibrated probability.
    similarity = 0.75 * max(0.0, ssim) + 0.25 * edge_iou
    return {
        "ssim": round(float(ssim), 4),
        "edge_iou": round(float(edge_iou), 4),
        "edge_density_reference": round(ref_edge_density, 4),
        "edge_density_candidate": round(candidate_edge_density, 4),
        "edge_density_ratio": round(float(edge_density_ratio), 4),
        "similarity": round(float(similarity), 4),
    }


def best_template_match(template_bgr: np.ndarray, search_bgr: np.ndarray) -> dict:
    """Look for a reference fastener patch within a larger candidate region.

    Multi-scale matching tolerates moderate size changes and translations. It is
    a practical baseline for these near-identical TestCase2 viewpoints, not a
    general CAD-to-photo detector.
    """
    template = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    search = cv2.cvtColor(search_bgr, cv2.COLOR_BGR2GRAY)
    best_score = -1.0
    best_scale = 1.0
    best_location = (0, 0)

    for scale in (0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30):
        width = max(8, int(template.shape[1] * scale))
        height = max(8, int(template.shape[0] * scale))
        if width > search.shape[1] or height > search.shape[0]:
            continue
        resized = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        result = cv2.matchTemplate(search, resized, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)
        if float(score) > best_score:
            best_score = float(score)
            best_scale = float(scale)
            best_location = (int(location[0]), int(location[1]))

    return {
        "template_match": round(float(max(-1.0, best_score)), 4),
        "template_scale": round(best_scale, 2),
        "template_location": list(best_location),
    }
