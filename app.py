from __future__ import annotations

import json
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image

from src.config import DATA_DIR, VIEWS
from src.data_loader import available_test_images, load_view
from src.mask_processor import get_label_plane, resize_label_mask
from src.component_catalog import build_component_catalog, overlay_mask_on_cad
from src.pipeline import run_open_box_inspection


def _catalog_to_csv(rows: list[dict]) -> str:
    import csv
    import io

    if not rows:
        return ""
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()

st.set_page_config(page_title="CAD-guided Component Inspection", page_icon="🔩", layout="wide")
st.title("CAD-guided Component Inspection")
st.caption("TestCase2 prototype — CAD mask explorer and controlled open-box presence inspection.")

st.info(
    "This application has two distinct capabilities: (1) inspect the supplied CAD masks and "
    "show which of the 32 JSON components are represented in each CAD view; and (2) compare "
    "the five front-facing fastener groups in the four supplied open-box test photographs "
    "against the golden physical reference. CAD-mask visibility is not proof of physical presence."
)

tab_inspect, tab_catalog, tab_method = st.tabs(
    ["Open-box inspection", "CAD component explorer", "Method and limitations"]
)

with tab_inspect:
    st.subheader("Open-box TestCase2 inspection")
    st.warning(
        "The automated presence/anomaly baseline currently covers five front-facing fastener "
        "groups in the open-box view. Three supplied photos use the original framing; the added "
        "fourth photo is aligned using SIFT/RANSAC because it is differently cropped and scaled. The baseline remains fixed-view; it does not yet verify all 32 individual parts or arbitrary photographs."
    )

    available = available_test_images()
    if not available:
        st.error(f"No test photographs found in {DATA_DIR}. Check data/raw and filenames.")
    else:
        selected = st.selectbox("Choose a physical test photograph", available)
        run = st.button("Run inspection", type="primary", key="run_open_box")
        if run:
            with st.spinner("Comparing the five expected front-fastener regions..."):
                report = run_open_box_inspection(selected)
            st.session_state["last_inspection_report"] = report

        report = st.session_state.get("last_inspection_report")
        if report:
            summary = report.get("inspection_summary", {})
            st.divider()
            st.subheader("Inspection summary")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Present", summary.get("present", 0))
            m2.metric("Absent", summary.get("absent", 0))
            m3.metric("Uncertain", summary.get("uncertain", 0))
            m4.metric("Visual anomalies", summary.get("visual_anomalies", 0))

            presence_status = summary.get("component_presence_status", "REVIEW")
            overall_status = summary.get("overall_status", "REVIEW")
            anomalies = summary.get("visual_anomaly_components", [])
            if presence_status == "PASS":
                st.success("PASS — all five inspected front-fastener groups are classified PRESENT.")
            elif presence_status == "FAIL":
                st.error("FAIL — at least one expected front-fastener group is classified ABSENT.")
            else:
                st.warning("REVIEW — at least one component could not be classified reliably.")

            if anomalies:
                st.warning(
                    "Visual anomaly detected in: " + ", ".join(anomalies)
                    + ". These components remain PRESENT; appearance is assessed separately."
                )
            else:
                st.info("No visual anomaly was flagged by the current comparison thresholds.")
            st.caption(f"Overall report status: {overall_status}")

            left, right = st.columns([1.25, 1])
            with left:
                st.markdown("**Annotated real photograph**")
                overlay_path = Path(report["overlay_path"])
                overlay = cv2.imread(str(overlay_path))
                if overlay is not None:
                    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                    st.image(overlay_rgb, use_container_width=True)
                else:
                    st.error(f"Overlay not found: {overlay_path}")
            with right:
                st.markdown("**Component-level results**")
                for item in report.get("fastener_results", []):
                    status = item.get("status", "UNCERTAIN")
                    anomaly = item.get("visual_anomaly", False)
                    suffix = " · ⚠️ VISUAL ANOMALY" if anomaly else ""
                    st.write(
                        f"**{item.get('label', item.get('key'))}** — {status}{suffix}"
                    )
                    st.caption(
                        f"Similarity score: {item.get('similarity', 0):.3f} "
                        "(comparison score, not a probability)"
                    )
                    for reason in item.get("anomaly_reasons", []):
                        st.caption(f"• {reason}")

            st.download_button(
                "Download inspection JSON",
                data=json.dumps(report, indent=2),
                file_name=f"{Path(selected).stem}_report.json",
                mime="application/json",
            )

with tab_catalog:
    st.subheader("All 32 JSON components across both CAD views")
    st.write(
        "This explorer reads the supplied JSON and each CAD segmentation mask. "
        "A component marked visible means its stencil value has pixels in that CAD mask. "
        "It does not mean the component has been verified in the physical photograph."
    )
    try:
        catalog = build_component_catalog()
        st.metric("Components listed in JSON", len(catalog))
        view_labels = {
            "open_box": "Open-box view",
            "side_cover": "Side-cover view",
        }
        selected_view = st.selectbox(
            "Choose CAD view to visualize",
            list(VIEWS.keys()),
            format_func=lambda key: view_labels.get(key, key),
            key="catalog_view",
        )
        view = load_view(selected_view)
        labels = get_label_plane(view.mask_rgb)
        labels = resize_label_mask(labels, (view.cad_bgr.shape[1], view.cad_bgr.shape[0]))
        overlay = overlay_mask_on_cad(view.cad_bgr, labels)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**CAD render with component mask overlay**")
            st.image(overlay, use_container_width=True)
        with col2:
            st.markdown("**Supplied golden physical photograph**")
            st.image(cv2.cvtColor(view.reference_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

        visible_key = f"{selected_view}_visible_in_mask"
        area_key = f"{selected_view}_area_px"
        visible_rows = [row for row in catalog if row[visible_key]]
        hidden_rows = [row for row in catalog if not row[visible_key]]
        s1, s2, s3 = st.columns(3)
        s1.metric("Represented in this mask", len(visible_rows))
        s2.metric("Not represented in this mask", len(hidden_rows))
        s3.metric("Total JSON components", len(catalog))

        table_rows = []
        for row in catalog:
            table_rows.append({
                "Component": row["component"],
                "Stencil value": row["stencil_value"],
                "Visible in selected CAD mask": "Yes" if row[visible_key] else "No",
                "Mask area (pixels)": row[area_key],
                "Represented in views": row["represented_in_views"],
            })
        st.dataframe(table_rows, use_container_width=True, hide_index=True)
        st.download_button(
            "Download 32-component CAD mask inventory (CSV)",
            data=_catalog_to_csv(table_rows),
            file_name=f"{selected_view}_component_mask_inventory.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.exception(exc)

with tab_method:
    st.subheader("How to interpret this prototype")
    st.markdown(
        """
        **Presence and appearance are separate decisions.** A fastener may be physically
        present while its head is altered; the app can report `PRESENT` together with
        `VISUAL ANOMALY`.

        **The CAD component explorer is not a physical inspector.** It shows which stencil
        IDs are represented in each supplied CAD mask. The two views together cover the
        JSON component inventory, but that fact alone does not prove all 32 parts exist in
        a real assembly.

        **Current automated inspection scope:** five front-facing fastener groups in the
        four supplied open-box test photographs, compared with the supplied golden real
        photograph using fixed-view calibration and local image/edge/template metrics.

        **Known limitations:**
        - New camera viewpoints require new calibration.
        - A planar homography does not align every depth plane of a 3D assembly.
        - Occluded components should be reported as unobservable, not absent.
        - Similarity thresholds are demonstration values, not validated industrial limits.
        - Side-cover mask inventory is available, but automated physical presence inspection
          for that view is not implemented in this prototype.

        For a production system, collect labeled images across viewpoints and lighting
        conditions, validate precision/recall/F1 and false-negative rate, and consider
        original 3D CAD geometry with calibrated cameras or 3D scanning for dimensional checks.
        """
    )

