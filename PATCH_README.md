# Patch: separate component presence from visual anomalies

Copy the files in this patch over the matching files in your existing project.
The patch changes these files:

- `src/config.py`
- `src/scoring.py`
- `src/part_detection.py`
- `src/pipeline.py`
- `src/visualization.py`
- `app.py`
- `main.py`
- `tests/test_anomaly.py`

Then activate your virtual environment and run:

```powershell
python -m unittest tests.test_anomaly -v
python -m unittest discover -s tests -v
streamlit run app.py
```

Important: the thresholds in `src/config.py` are initial demo thresholds. The
project compares the candidate photograph with the supplied golden photograph.
A visual-anomaly flag means appearance differs from that reference; it is not
proof of a manufacturing defect. Calibrate thresholds using labeled normal and
abnormal examples from the company before making production decisions.

The code reports presence separately:
- `status`: PRESENT / ABSENT / UNCERTAIN
- `visual_anomaly`: true / false
- `appearance_status`: NORMAL / VISUAL_ANOMALY

A part can therefore be PRESENT and simultaneously have `visual_anomaly=true`.
