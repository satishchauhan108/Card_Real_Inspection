from pathlib import Path
import cv2
import numpy as np


STATUS_COLORS = {
    "PRESENT": (40, 180, 40),
    "ABSENT": (40, 40, 220),
    "ABSENT_OR_ALTERED": (40, 40, 220),
    "UNCERTAIN": (0, 190, 230),
    "NOT_VISIBLE_IN_CAD": (150, 150, 150),
}
ANOMALY_COLOR = (0, 210, 255)  # yellow in OpenCV BGR order


def draw_results(image_bgr: np.ndarray, results: list[dict]) -> np.ndarray:
    canvas = image_bgr.copy()
    for item in results:
        bbox = item.get("bbox")
        if not bbox:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        status = item.get("status", "UNCERTAIN")
        color = STATUS_COLORS.get(status, STATUS_COLORS["UNCERTAIN"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        label = f"{item.get('label', item.get('key', 'part'))}: {status}"
        cv2.putText(
            canvas,
            label,
            (x1, max(24, y1 - 9)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

        # A PRESENT component can also have a visual anomaly. Keep its green
        # presence box and add a separate yellow annotation for appearance.
        if item.get("visual_anomaly", False):
            anomaly_label = "VISUAL ANOMALY - REVIEW"
            label_y = min(canvas.shape[0] - 12, y2 + 25)
            cv2.putText(
                canvas,
                anomaly_label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                ANOMALY_COLOR,
                2,
                cv2.LINE_AA,
            )
            cv2.rectangle(canvas, (x1, y1), (x2, y2), ANOMALY_COLOR, 1)
    return canvas


def save_overlay(image_bgr: np.ndarray, results: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = draw_results(image_bgr, results)
    if not cv2.imwrite(str(path), overlay):
        raise OSError(f"Could not save overlay to {path}")
    return path
