"""Command-line entry point for the CAD-guided inspection prototype."""
from __future__ import annotations

import argparse
import json

from src.component_catalog import build_component_catalog
from src.config import DATA_DIR
from src.pipeline import run_all_test_images, run_open_box_inspection


def print_report(report: dict) -> None:
    print("\nTest image:", report["test_image"])
    print("Summary:", json.dumps(report.get("inspection_summary", {}), indent=2))
    for item in report.get("fastener_results", []):
        anomaly = " | VISUAL ANOMALY" if item.get("visual_anomaly") else ""
        print(
            f"  {item['label']:<24} {item['status']:<10} "
            f"similarity={item.get('similarity', 0):.3f}{anomaly}"
        )
    print("Overlay:", report["overlay_path"])
    print("Report:", report["report_path"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CAD-guided component inspection prototype for the supplied dataset."
    )
    parser.add_argument(
        "--image",
        help="Inspect one open-box test image, e.g. BG_00_TestImage4.webp.",
    )
    parser.add_argument(
        "--catalog",
        action="store_true",
        help="Print the per-component stencil visibility inventory for both CAD views.",
    )
    args = parser.parse_args()

    if args.catalog:
        rows = build_component_catalog(DATA_DIR)
        print(json.dumps(rows, indent=2))
        return

    reports = [run_open_box_inspection(args.image)] if args.image else run_all_test_images()
    for report in reports:
        print_report(report)


if __name__ == "__main__":
    main()
