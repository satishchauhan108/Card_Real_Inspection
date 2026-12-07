"""Feature matching helpers kept for the next development stage.

The supplied CAD render and physical photograph have very different local
textures. This module measures whether SIFT can provide enough matches, but
its result is diagnostic only and is not used as the sole presence decision.
"""
import cv2
import numpy as np


def sift_match_summary(image_a_bgr: np.ndarray, image_b_bgr: np.ndarray) -> dict:
    gray_a = cv2.cvtColor(image_a_bgr, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b_bgr, cv2.COLOR_BGR2GRAY)

    if not hasattr(cv2, "SIFT_create"):
        return {"available": False, "keypoints_a": 0, "keypoints_b": 0,
                "good_matches": 0, "inliers": 0}

    sift = cv2.SIFT_create(nfeatures=2500)
    keypoints_a, descriptors_a = sift.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = sift.detectAndCompute(gray_b, None)

    if descriptors_a is None or descriptors_b is None:
        return {"available": True, "keypoints_a": len(keypoints_a),
                "keypoints_b": len(keypoints_b), "good_matches": 0, "inliers": 0}

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    good = [m for m, n in pairs if m.distance < 0.72 * n.distance]
    inliers = 0

    if len(good) >= 4:
        points_a = np.float32([keypoints_a[m.queryIdx].pt for m in good])
        points_b = np.float32([keypoints_b[m.trainIdx].pt for m in good])
        _, inlier_mask = cv2.findHomography(points_a, points_b, cv2.RANSAC, 4.0)
        if inlier_mask is not None:
            inliers = int(inlier_mask.ravel().sum())

    return {
        "available": True,
        "keypoints_a": len(keypoints_a),
        "keypoints_b": len(keypoints_b),
        "good_matches": len(good),
        "inliers": inliers,
    }
