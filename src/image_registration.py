"""Image alignment helpers for the supplied CAD/real inspection dataset.

Two alignment modes are used:
- ECC translation for the three original test images, which share the golden
  photograph's image dimensions and almost the same camera framing.
- SIFT + RANSAC homography for the additional zoomed/cropped TestImage4, whose
  dimensions and framing differ from the golden photograph.

The homography aligns the 2D photograph to the golden reference. It does not
recover 3D geometry and is not a universal solution for arbitrary viewpoints.
"""

import cv2
import numpy as np

from .config import CAD_FRONT_CORNERS, REAL_FRONT_CORNERS


def estimate_front_face_homography() -> np.ndarray:
    """Return the manually calibrated CAD-front-face to reference-photo map."""
    source = np.asarray(CAD_FRONT_CORNERS, dtype=np.float32)
    destination = np.asarray(REAL_FRONT_CORNERS, dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, destination)
    if matrix is None or not np.isfinite(matrix).all():
        raise RuntimeError("Could not calculate the front-face homography.")
    return matrix


def warp_mask_to_real(
    cad_mask: np.ndarray,
    homography: np.ndarray,
    real_size: tuple[int, int],
) -> np.ndarray:
    """Project a binary CAD mask onto the real image using nearest-neighbour."""
    width, height = real_size
    return cv2.warpPerspective(
        cad_mask,
        homography,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _align_with_sift(
    reference_bgr: np.ndarray,
    test_bgr: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Map a differently framed test photograph into the reference frame.

    SIFT correspondences are estimated from the test image to the golden image.
    RANSAC rejects inconsistent correspondences. The homography is accepted
    only when there is adequate inlier support.
    """
    reference_gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY)

    # Limit the detector input size for speed, preserving the coordinate scale.
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.025)
    test_keypoints, test_descriptors = sift.detectAndCompute(test_gray, None)
    ref_keypoints, ref_descriptors = sift.detectAndCompute(reference_gray, None)

    if test_descriptors is None or ref_descriptors is None:
        raise RuntimeError("SIFT could not extract enough image features.")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(test_descriptors, ref_descriptors, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < 0.75 * n.distance]

    if len(good) < 12:
        raise RuntimeError(f"Insufficient SIFT matches: {len(good)}")

    src = np.float32([test_keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([ref_keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)

    if matrix is None or inlier_mask is None or not np.isfinite(matrix).all():
        raise RuntimeError("SIFT/RANSAC could not estimate a valid homography.")

    inliers = int(inlier_mask.sum())
    inlier_ratio = inliers / max(len(good), 1)
    if inliers < 20 or inlier_ratio < 0.25:
        raise RuntimeError(
            f"Weak SIFT registration: {inliers} inliers from {len(good)} matches."
        )

    ref_h, ref_w = reference_bgr.shape[:2]
    aligned = cv2.warpPerspective(
        test_bgr,
        matrix,
        (ref_w, ref_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    metadata = {
        "method": "SIFT_RANSAC_HOMOGRAPHY",
        "good_matches": len(good),
        "inliers": inliers,
        "inlier_ratio": round(float(inlier_ratio), 4),
        "homography": matrix.tolist(),
    }
    return aligned, metadata


def _align_with_ecc(
    reference_bgr: np.ndarray,
    test_bgr: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Align same-framing photographs using a small ECC translation."""
    if reference_bgr.shape[:2] != test_bgr.shape[:2]:
        test_bgr = cv2.resize(
            test_bgr,
            (reference_bgr.shape[1], reference_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    reference_gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY)
    reference_gray = cv2.GaussianBlur(reference_gray, (5, 5), 0)
    test_gray = cv2.GaussianBlur(test_gray, (5, 5), 0)

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        150,
        1e-6,
    )
    correlation, warp = cv2.findTransformECC(
        reference_gray,
        test_gray,
        warp,
        cv2.MOTION_TRANSLATION,
        criteria,
        None,
        5,
    )
    aligned = cv2.warpAffine(
        test_bgr,
        warp,
        (reference_bgr.shape[1], reference_bgr.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned, {
        "method": "ECC_TRANSLATION",
        "correlation": round(float(correlation), 5),
        "warp": warp.tolist(),
    }


def align_test_to_reference(
    reference_bgr: np.ndarray,
    test_bgr: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Align a test image to the golden photo and return image + diagnostics.

    Images with materially different aspect ratios or dimensions use SIFT/RANSAC.
    Similar-sized photographs first use ECC, with SIFT as a fallback.
    A failed registration raises an error rather than silently pretending the
    unaligned image is suitable for presence/absence decisions.
    """
    ref_h, ref_w = reference_bgr.shape[:2]
    test_h, test_w = test_bgr.shape[:2]
    ref_ratio = ref_w / ref_h
    test_ratio = test_w / test_h
    ratio_delta = abs(ref_ratio - test_ratio) / max(ref_ratio, 1e-8)

    use_sift_first = ratio_delta > 0.03 or max(ref_w / test_w, test_w / ref_w) > 1.5

    if use_sift_first:
        return _align_with_sift(reference_bgr, test_bgr)

    try:
        return _align_with_ecc(reference_bgr, test_bgr)
    except cv2.error as ecc_error:
        try:
            aligned, metadata = _align_with_sift(reference_bgr, test_bgr)
            metadata["fallback_reason"] = str(ecc_error)
            return aligned, metadata
        except Exception as sift_error:
            raise RuntimeError(
                "Could not align test image to the golden reference. "
                f"ECC error: {ecc_error}; SIFT error: {sift_error}"
            ) from sift_error
