# CAD-guided Component Inspection

A runnable Python + Streamlit prototype built around the actual TestCase2 files supplied for the AI Developer Intern assignment.

> **Scope statement:** this is a controlled-dataset prototype. It automatically compares five front-facing fastener groups in the four supplied open-box test photos against the supplied golden physical photograph. It also provides a mask/component inventory for all 32 JSON parts across both supplied CAD views. It does **not** automatically verify all 32 physical components, arbitrary camera viewpoints, or 3D dimensions.

## Features

- Loads the provided `0000.json` part map (32 named component instances).
- Reads both CAD renders, both physical reference photographs, both BMP masks and the four TestCase2 photographs (including the additional positive-control photo).
- Extracts the mask label plane and preserves stencil IDs during resizing with nearest-neighbour interpolation.
- Produces an all-32-component inventory showing which components have mask pixels in the `open_box` and `side_cover` CAD views.
- Provides a Streamlit CAD mask explorer for both views.
- Runs a controlled open-box inspection of five front-facing fastener groups against the golden physical reference. The fourth, user-added positive-control photograph is expected to return five present, zero absent and zero visual anomalies after registration.
- Separates component presence (`PRESENT` / `ABSENT` / `UNCERTAIN`) from visual appearance (`NORMAL` / `VISUAL_ANOMALY`).
- Generates annotated overlays and JSON reports.

## Project structure

```text
cad-real-inspection-final/
├── data/
│   ├── raw/                       # supplied images, masks and JSON
│   └── processed/                 # reserved for future derived data
├── notebooks/
│   └── dataset_analysis.py
├── outputs/
│   ├── overlays/                  # generated annotated images
│   └── reports/                   # generated JSON reports
├── src/
│   ├── __init__.py
│   ├── config.py                  # paths, view definitions, calibration, thresholds
│   ├── data_loader.py             # image/mask/JSON loading
│   ├── component_catalog.py       # 32-part, two-view mask inventory and visualization
│   ├── mask_processor.py          # integer label extraction and component masks
│   ├── image_registration.py      # fixed front-face transform and ECC test alignment
│   ├── feature_matching.py        # SIFT diagnostic utility
│   ├── edge_matching.py           # SSIM/edge/template comparison metrics
│   ├── part_detection.py          # five front-facing grouped fastener checks
│   ├── scoring.py                 # presence and anomaly decisions
│   ├── visualization.py           # annotated inspection output
│   └── pipeline.py                # orchestrates inspection and writes reports
├── tests/
│   ├── test_basic.py
│   ├── test_anomaly.py
│   ├── test_dataset.py
│   └── test_component_catalog.py
├── app.py                         # Streamlit dashboard
├── main.py                        # command-line entry point
├── requirements.txt
├── README.md
└── PROJECT_GUIDE.md
```

## Setup on Windows (VS Code)

Open the extracted project root folder in VS Code (the folder containing `main.py`, `app.py`, `src` and `requirements.txt`). Open **Terminal → New Terminal** and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this in the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Python 3.11 (64-bit) is the recommended environment. The code is also tested in the packaging environment with Python 3.13.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## Run all four supplied TestCase2 inspection photographs

```powershell
python main.py
```

Run one photograph:

```powershell
python main.py --image BG_00_TestImage3.webp

Run the additional known-good positive-control photograph:

```powershell
python main.py --image BG_00_TestImage4.webp
```
```

Print the full 32-component CAD-mask inventory for both CAD views:

```powershell
python main.py --catalog
```

## Launch the dashboard

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

The dashboard has three tabs:

1. **Open-box inspection:** choose one of the four supplied real test photos, run the five-fastener comparison, view status/anomaly counts and download the JSON report.
2. **CAD component explorer:** switch between the open-box and side-cover CAD views, see the CAD mask overlay, supplied reference photograph and all 32 component stencil entries.
3. **Method and limitations:** describes what the prototype does and what remains to be validated.

## Output files

The CLI and dashboard write results into:

```text
outputs/overlays/<test_image_stem>_inspection.png
outputs/reports/<test_image_stem>_report.json
```

A report keeps presence and appearance separate. For example, a component can have `status: PRESENT` and `visual_anomaly: true`. This means evidence of the component exists, but its appearance differs from the supplied golden sample.

## Dataset observations

- The JSON contains 32 individual component names and stencil values.
- The open-box mask contains 29 non-background component IDs; the side-cover mask contains 22.
- The union of the two masks represents all 32 JSON stencil IDs.
- In the supplied masks, the label values are in the red channel. The loader detects the non-zero label channel and uses nearest-neighbour resizing to preserve discrete labels.
- A component not represented in one view's mask is not necessarily physically absent. It may be outside that view or occluded.

## Important technical limitations

- The automated physical presence baseline currently checks **five front-facing fastener groups** in the open-box view, not every individual component in the 32-part JSON.
- The side-cover view is available in the CAD mask explorer and inventory, but physical present/absent inspection for that view is not implemented in this release.
- The first three supplied test photographs share a very similar viewpoint with the supplied golden physical reference and use ECC translation alignment. The added fourth photo is differently scaled/cropped and is aligned with SIFT features plus RANSAC homography. This does not make the system view-independent: new camera angles require validation/new calibration and may require 3D-aware registration.
- A homography describes a planar surface; it does not align all depth planes of a 3D enclosure.
- The five fastener checks compare local real-image patches with a golden real photograph. This is a controlled test-set baseline, not a general CAD-render-to-real-image detector.
- The similarity score is not a calibrated probability. Thresholds in `src/config.py` are starting values and must be tuned with labeled data.
- `ABSENT` must not be reported when registration or visibility is inadequate. The prototype's labels are only intended for the supplied controlled test photographs.

## Recommended next engineering steps

1. Add click-based calibration for each view and record calibration quality.
2. Establish manually verified ground truth for all individual component instances.
3. Build per-instance real-image matching for the visible parts in both views, including occlusion handling.
4. Validate precision, recall, F1-score, false-negative rate and processing time on held-out assemblies.
5. For true dimensional inspection, obtain the original 3D CAD geometry and calibrated RGB-D/stereo/3D-scan data; a single ordinary 2D photograph cannot reliably establish true 3D dimensions without additional assumptions.
