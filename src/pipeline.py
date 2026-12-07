from pathlib import Path
import json
from datetime import datetime

import cv2
import numpy as np

from .config import DATA_DIR, OVERLAY_DIR, REPORT_DIR, VIEWS
from .data_loader import load_view, load_test_image, available_test_images
from .mask_processor import get_label_plane, resize_label_mask, extract_part_statistics
from .image_registration import estimate_front_face_homography, align_test_to_reference
from .part_detection import build_fastener_rois, compare_fastener_groups
from .edge_matching import compare_patches
from .scoring import add_decision
from .visualization import save_overlay


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_open_box_inspection(
    test_filename: str,
    data_dir: Path = DATA_DIR,
    output_dir: Path | None = None,
) -> dict:
    """Run the initial TestCase2 front-fastener inspection pipeline."""
    view = load_view("open_box", data_dir)
    test_bgr = load_test_image(test_filename, data_dir)

    cad_height, cad_width = view.cad_bgr.shape[:2]
    label_mask = get_label_plane(view.mask_rgb)
    label_mask = resize_label_mask(label_mask, (cad_width, cad_height))

    # Save exact CAD-mask statistics for traceability.
    part_statistics = extract_part_statistics(label_mask, view.parts)

    homography = estimate_front_face_homography()
    rois = build_fastener_rois(
        label_mask,
        view.reference_bgr.shape,
        homography,
    )

    # TestCase2 altered photos are derived from the supplied reference image.
    # ECC handles small translation shifts while preserving the same camera view.
    aligned_test, alignment_metadata = align_test_to_reference(view.reference_bgr, test_bgr)

    results = compare_fastener_groups(
        reference_bgr=view.reference_bgr,
        candidate_bgr=aligned_test,
        rois=rois,
        compare_function=compare_patches,
        decision_function=add_decision,
    )

    target_dir = output_dir or view.cad_path.parents[2] / "outputs"
    overlay_path = target_dir / "overlays" / f"{Path(test_filename).stem}_inspection.png"
    report_path = target_dir / "reports" / f"{Path(test_filename).stem}_report.json"

    save_overlay(aligned_test, results, overlay_path)

    present_count = sum(item.get("status") == "PRESENT" for item in results)
    absent_count = sum(item.get("status") == "ABSENT" for item in results)
    uncertain_count = sum(item.get("status") == "UNCERTAIN" for item in results)
    anomaly_items = [item for item in results if item.get("visual_anomaly", False)]

    # Component presence and appearance quality are reported independently.
    if absent_count > 0:
        component_presence_status = "FAIL"
    elif uncertain_count > 0:
        component_presence_status = "REVIEW"
    else:
        component_presence_status = "PASS"

    if component_presence_status == "PASS" and anomaly_items:
        overall_status = "PASS_WITH_VISUAL_ANOMALY"
    elif component_presence_status == "PASS":
        overall_status = "PASS"
    elif component_presence_status == "FAIL":
        overall_status = "FAIL"
    else:
        overall_status = "REVIEW"

    inspection_summary = {
        "components_checked": len(results),
        "present": present_count,
        "absent": absent_count,
        "uncertain": uncertain_count,
        "visual_anomalies": len(anomaly_items),
        "component_presence_status": component_presence_status,
        "overall_status": overall_status,
        "visual_anomaly_components": [item.get("label") for item in anomaly_items],
    }

    report = {
        "project": "CAD-guided visual inspection prototype",
        "inspection_summary": inspection_summary,
        "view": "open_box",
        "test_image": test_filename,
        "reference_image": view.reference_path.name,
        "cad_image": view.cad_path.name,
        "mask_image": view.mask_path.name,
        "json_file": view.json_path.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "scope_note": (
            "This first prototype checks five front-facing fastener groups against "
            "the supplied golden real photograph. ABSENT means the expected local "
            "fastener evidence is missing in this controlled photo comparison; it is "
            "not proof of a missing physical part in every camera view. The current "
            "calibration is specific to this camera view."
        ),
        "registered_front_face_homography": homography.tolist(),
        "test_to_reference_alignment": alignment_metadata,
        "cad_component_count": len(view.parts),
        "cad_component_statistics": part_statistics,
        "fastener_results": results,
        "overlay_path": str(overlay_path),
        "report_path": str(report_path),
    }
    _write_json(report_path, report)
    return report


def run_all_test_images(data_dir: Path = DATA_DIR, output_dir: Path | None = None) -> list[dict]:
    files = available_test_images(data_dir)
    if not files:
        raise FileNotFoundError(
            f"No test images found in {data_dir}. Expected BG_00_TestImage*.webp"
        )
    return [run_open_box_inspection(name, data_dir, output_dir) for name in files]
