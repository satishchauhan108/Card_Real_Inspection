# Beginner guide: CAD-guided component inspection

## What the project does

The supplied data consists of CAD renders, physical reference photographs, segmentation masks and a JSON file mapping component names to integer stencil values. The prototype has two parts:

- A CAD mask explorer that inventories all 32 JSON components across both supplied CAD views.
- A controlled open-box inspection baseline that checks five front-facing fastener groups in the four supplied test photographs against the supplied golden physical reference.

This is not yet an automated 32-component detector or a production inspection system.

## What each folder means

- `data/raw`: original company data. Keep filenames exactly as supplied.
- `data/processed`: reserved for derived images or cached data.
- `src`: Python modules that implement loading, mask processing, comparison, scoring and visualization.
- `tests`: automated checks to catch regressions.
- `notebooks`: dataset exploration utilities.
- `outputs/overlays`: annotated inspection images created by the program.
- `outputs/reports`: structured JSON reports created by the program.

## What each source file does

| File | Role |
|---|---|
| `src/config.py` | Dataset paths, CAD-view pairing, calibration coordinates and score thresholds. |
| `src/data_loader.py` | Loads the two CAD views, their real reference photos, masks and the JSON part list. |
| `src/component_catalog.py` | Builds the 32-part inventory across both masks and makes colored mask overlays. |
| `src/mask_processor.py` | Extracts the integer label channel and calculates per-part pixel statistics. |
| `src/image_registration.py` | Maps the CAD front face to the real reference and aligns the similar test photographs; differently framed images use SIFT/RANSAC alignment. |
| `src/feature_matching.py` | SIFT diagnostic experiment; not the only decision source. |
| `src/edge_matching.py` | Calculates SSIM, edge overlap, edge density and local template matching. |
| `src/part_detection.py` | Extracts and compares five front-facing fastener groups. |
| `src/scoring.py` | Separates presence decisions from visual anomaly flags. |
| `src/visualization.py` | Draws result boxes and saves annotated images. |
| `src/pipeline.py` | Runs the controlled inspection and writes JSON output. |
| `main.py` | Command-line entry point. |
| `app.py` | Streamlit dashboard. |

## Installation (Windows / PowerShell)

Run these commands from the project root folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activation command:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Test and run

```powershell
python -m unittest discover -s tests -v
python main.py
streamlit run app.py
```

To inspect only one test image:

```powershell
python main.py --image BG_00_TestImage3.webp
python main.py --image BG_00_TestImage4.webp
```

To print the 32-part mask inventory:

```powershell
python main.py --catalog
```

## How to interpret the results

- `PRESENT`: local evidence for the expected fastener was found.
- `ABSENT`: in the supplied controlled comparison, the expected local fastener evidence is missing.
- `UNCERTAIN`: evidence is inconclusive.
- `visual_anomaly: true`: the component is still classified present, but its appearance differs from the golden physical sample.

The added `BG_00_TestImage4.webp` is a positive-control photograph: the expected result is five front-facing fastener groups PRESENT, zero ABSENT, zero visual anomalies, and overall PASS. Its different framing is aligned using SIFT/RANSAC. The similarity score is not a probability. The numeric thresholds are initial demo settings and need validation on manually labeled photographs.

## How to change thresholds or calibration

Open `src/config.py`.

- `PRESENT_THRESHOLD` and `ABSENT_THRESHOLD` control the baseline decision rules.
- `VISUAL_ANOMALY_*` values control the independent appearance review flags.
- `CAD_FRONT_CORNERS` and `REAL_FRONT_CORNERS` define the fixed front-plane calibration for the supplied open-box viewpoint.

Changing these values changes the behavior of the prototype. Do not tune them only to make a particular sample pass; use a labeled validation set and report the trade-off between missed defects and false alarms.

## Known limits

The side-cover view is currently supported for mask inventory and visualization, not automated physical inspection. The open-box automated check covers five grouped front fasteners, not every individual component in the JSON. A new camera angle needs new calibration. A 2D homography only models one plane. Hidden/occluded components cannot safely be declared absent from one photograph.
