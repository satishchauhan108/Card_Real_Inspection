from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OVERLAY_DIR = OUTPUT_DIR / "overlays"
REPORT_DIR = OUTPUT_DIR / "reports"

# File pairs supplied in the assignment dataset.
VIEWS = {
    "open_box": {
        "cad": "FG_00 (1).webp",
        "real_reference": "BG_00 (1).webp",
        "mask": "Mask_00_00 (1).bmp",
        "display_name": "TestCase2 - open box",
    },
    "side_cover": {
        "cad": "FG_00.webp",
        "real_reference": "BG_00.webp",
        "mask": "Mask_00_00.bmp",
        "display_name": "Side-cover view",
    },
}

PARTS_JSON = "0000.json"
TEST_IMAGES = [
    "BG_00_TestImage.webp",
    "BG_00_TestImage2.webp",
    "BG_00_TestImage3.webp",
    "BG_00_TestImage4.webp",
]

# The open-box mask contains layered labels for the five front-facing fasteners.
# Each physical fastener is represented by more than one CAD component label
# (for example, a washer and a nut). Grouping them allows the first prototype
# to check whether the visible fastener assembly is present at that location.
FRONT_FASTENER_GROUPS = [
    {"key": "upper_left", "label": "Upper-left fastener", "stencil_values": [7, 25]},
    {"key": "upper_right", "label": "Upper-right fastener", "stencil_values": [10, 24]},
    {"key": "center", "label": "Center fastener", "stencil_values": [9, 23]},
    {"key": "bottom_left", "label": "Bottom-left fastener", "stencil_values": [6, 26]},
    {"key": "bottom_right", "label": "Bottom-right fastener", "stencil_values": [8, 22]},
]

# Manually selected corners of the FRONT FACE in the CAD render and matching
# real reference photograph. Coordinates are in the original 2048x1536 images.
# These are a starter calibration for the supplied TestCase2 pair, not universal
# camera calibration values. Recalibrate if the camera/viewpoint changes.
CAD_FRONT_CORNERS = [
    [640.0, 422.0],   # top-left
    [1556.0, 401.0],  # top-right
    [1445.0, 1040.0], # bottom-right
    [718.0, 1060.0],  # bottom-left
]
REAL_FRONT_CORNERS = [
    [640.0, 422.0],   # top-left
    [1556.0, 399.0],  # top-right
    [1460.0, 1046.0], # bottom-right
    [713.0, 1090.0],  # bottom-left
]

# Scores are starting values for this small controlled dataset. They must be
# tuned using more real photographs before any industrial/production use.
PRESENT_THRESHOLD = 0.72
ABSENT_THRESHOLD = 0.42
ROI_PADDING = 24

# Visual anomaly thresholds compare a PRESENT component with the golden sample.
# An anomaly requires low structural similarity AND corroborating low edge overlap
# or weak template matching; edge overlap alone is sensitive to resampling. These
# initial demo thresholds must be calibrated using labeled images.
VISUAL_ANOMALY_SIMILARITY_THRESHOLD = 0.72
VISUAL_ANOMALY_SSIM_THRESHOLD = 0.90
VISUAL_ANOMALY_EDGE_IOU_THRESHOLD = 0.25
VISUAL_ANOMALY_TEMPLATE_THRESHOLD = 0.70
