"""Run with: python notebooks/dataset_analysis.py (from the project root)."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_view
from src.mask_processor import get_label_plane, resize_label_mask, extract_part_statistics

view = load_view("open_box")
labels = get_label_plane(view.mask_rgb)
labels = resize_label_mask(labels, (view.cad_bgr.shape[1], view.cad_bgr.shape[0]))
stats = extract_part_statistics(labels, view.parts)

print("CAD image shape:", view.cad_bgr.shape)
print("Real image shape:", view.reference_bgr.shape)
print("Mask label shape after resize:", labels.shape)
print("Number of JSON components:", len(view.parts))
print("Stencil values present in mask:", sorted(int(v) for v in set(labels.ravel()) if v != 0))
for item in stats:
    print(item["stencil_value"], item["name"], "area=", item["area_pixels"])
