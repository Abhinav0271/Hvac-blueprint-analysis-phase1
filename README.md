# HVAC Equipment Counter — Phase 1

Automated HVAC equipment counting from mechanical engineering PDFs (blueprints). Classifies pages, detects equipment symbols using YOLOv8, and outputs counts.

## Setup

```bash
pip install -r requirements.txt
```

**Windows users:** If `pip install ultralytics` fails due to long paths, enable long paths in the Windows registry:
```
HKLM\SYSTEM\CurrentControlSet\Control\FileSystem → LongPathsEnabled = 1
```

## Usage

```bash
# Interactive mode (recommended) — opens tkinter windows for page cropping
python run.py drawings.pdf --interactive

# Batch mode (no user interaction)
python run.py drawings.pdf

# Custom output paths
python run.py drawings.pdf --interactive --excel-output results/my_report.xlsx --json-output results/output.json

# Debug logging
python run.py drawings.pdf --interactive --verbose
```

## Pipeline Flow

1. **Page Classification** — OCR reads title blocks, classifies pages as SCHEDULE / FLOOR_PLAN / LEGEND / OTHER
2. **Interactive Review** — Review and override page classifications, provide external images if needed
3. **Content Cropping** — Removes title block panel from floor plan and legend pages
4. **Interactive Crop** — Tkinter windows open for manual legend and floor plan cropping
5. **YOLO Detection** — Runs YOLOv8 on 3x3 tile grid (10% overlap) with NMS deduplication
6. **Results** — Console summary + Excel report + debug images in `debug/`

## Configuration

Edit `config.py` to change:
- Google Vision API key
- YOLO model path
- Confidence thresholds

## Output

- **Excel report:** `results/<pdf_name>.xlsx` — Summary, page classification, schedule extraction
- **Debug images:** `debug/` — Annotated tiles + full-page detection overlay
- **Console:** Classification summary + equipment counts

## Equipment Classes Detected

| Class | Color (debug) |
|-------|--------------|
| D/G (Diffuser/Grille) | Red |
| VAV | Blue |
| FPVAV | Green |
| VAV Designation Box | Orange |
| Square Supply Air Diffuser | Magenta |
