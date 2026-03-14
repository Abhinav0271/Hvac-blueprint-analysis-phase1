"""
classifier/constants.py
========================
All static keywords, prefixes, and thresholds for classification.

Sections:
    1. OCR Classification Keywords — used by ocr_classifier.py (Pass 1)
    2. Sheet Discipline Prefixes   — used by title_block.py for mechanical filtering
    3. Fallback Classification     — used by fallback_classifier.py (Pass 2)
    4. Legend Detection             — thresholds used by legend_detector.py
    5. Schedule Extraction          — used by schedule_extractor.py
"""

from __future__ import annotations

import re


# ======================================================================
# 1. OCR CLASSIFICATION KEYWORDS (Pass 1 — title block text)
# ======================================================================

# SCHEDULE: any title containing "schedule" is a schedule page
SCHEDULE_KEYWORD: str = "schedule"

# Non-HVAC schedule terms — if any of these appear alongside "schedule",
# the page is NOT an HVAC schedule (e.g., "plumbing fixture schedule")
NON_HVAC_SCHEDULE_TERMS: list[str] = [
    "plumbing", "electrical", "door", "hardware",
    "fixture", "lighting", "furniture", "fitness",
]

# FLOOR_PLAN — primary keyword pairs (checked first)
# If BOTH words are present in the title → FLOOR_PLAN
FLOOR_PLAN_PRIMARY: list[tuple[str, ...]] = [
    ("new", "mechanical"),
    ("new", "work"),
    ("new", "mech"),
]

# FLOOR_PLAN — secondary keyword pairs (checked only if primary fails)
# Requires that "demo"/"demolition" is NOT present in the title
FLOOR_PLAN_SECONDARY: list[tuple[str, ...]] = [
    ("mechanical", "plan"),
    ("mech", "plan"),
]

# Words that block secondary floor plan classification
FLOOR_PLAN_EXCLUSIONS: list[str] = [
    "demo",
    "demolition",
]

# LEGEND — primary keywords (checked first)
LEGEND_PRIMARY: list[str] = [
    "legend",
    "legends",
]

# LEGEND — secondary keywords (checked only if primary fails)
LEGEND_SECONDARY: list[str] = [
    "abbreviation",
    "abbreviations",
]


# ======================================================================
# 2. SHEET DISCIPLINE PREFIXES (title block sheet number)
# ======================================================================

MECHANICAL_SHEET_PREFIXES: frozenset[str] = frozenset({
    "M",     # Mechanical (most common in US)
    "MH",    # Mechanical / HVAC
    "MECH",  # Mechanical
    "H",     # HVAC (some firms)
    "HV",    # HVAC (some firms)
    "HVAC",  # HVAC spelled out
    "ME",    # Mechanical Engineering
    "MEP",   # Mechanical, Electrical, Plumbing (combined)
    "AC",    # Air Conditioning (some older / international firms)
})

DEMO_SHEET_PREFIXES: frozenset[str] = frozenset({
    "MD",    # Mechanical Demo (most common)
    "MX",    # Mechanical Existing / Demo (some firms)
})

# Pages with these prefixes are NOT mechanical — skip entirely.
NON_MECHANICAL_SHEET_PREFIXES: frozenset[str] = frozenset({
    "A", "AR", "ARCH",          # Architectural
    "E", "EL", "ELEC",          # Electrical
    "P", "PL", "PLMB",          # Plumbing
    "FP", "FA",                 # Fire Protection / Fire Alarm
    "S", "ST", "STR",           # Structural
    "C", "CV", "CIV",           # Civil
    "G", "GN",                  # General (cross-discipline, not mechanical)
    "L", "LS", "LAN",           # Landscape
    "I", "ID",                  # Interior Design
    "T", "TI", "TS", "TL",     # Technology / Telecom
})


# ======================================================================
# 3. FALLBACK CLASSIFICATION CONSTANTS (Pass 2 — heuristic)
# ======================================================================

# Tier 1 — HVAC schedule titles (contain "schedule")
TIER1_TITLES: list[str] = [
    "fan schedule", "supply fan schedule", "return fan schedule",
    "exhaust fan schedule", "transfer fan schedule",
    "fan coil schedule", "fan coil unit schedule",
    "ahu schedule", "air handling unit schedule", "air handling schedule",
    "vav schedule", "vav box schedule",
    "air terminal schedule", "air terminal unit schedule", "terminal unit schedule",
    "air device schedule", "grille schedule", "diffuser schedule",
    "register schedule", "louver schedule", "damper schedule",
    "unit heater schedule", "cabinet heater schedule",
    "fcu schedule", "wshp schedule", "water source heat pump schedule",
    "ptac schedule", "heat pump schedule",
    "crac schedule", "crac unit schedule", "crah schedule",
    "computer room air conditioning schedule", "computer room a/c schedule",
    "energy recovery ventilator schedule", "erv schedule",
    "hrv schedule", "heat recovery ventilator schedule",
    "split system schedule", "ductless split system schedule", "mini split schedule",
    "mechanical schedule", "hvac schedule",
    "hvac equipment schedule", "mechanical equipment schedule",
]

# Negative headings — map heading text to a page category
from classifier.models import PageCategory  # noqa: E402

NEGATIVE_HEADINGS: dict[str, PageCategory] = {
    # Compound legend headings
    "floor plan legend":          PageCategory.OTHER,
    "rcp legend":                 PageCategory.OTHER,
    "demolition rcp legend":      PageCategory.OTHER,
    "ceiling plan legend":        PageCategory.OTHER,
    "reflected ceiling legend":   PageCategory.OTHER,
    "mechanical legend":          PageCategory.OTHER,
    "hvac legend":                PageCategory.OTHER,
    # Demolition plans
    "demolition plan":               PageCategory.OTHER,
    "demolition mechanical plan":    PageCategory.OTHER,
    "mech demolition plan":          PageCategory.OTHER,
    "mechanical demolition plan":    PageCategory.OTHER,
    "demolition hvac plan":          PageCategory.OTHER,
    "hvac demolition plan":          PageCategory.OTHER,
    "demo mechanical plan":          PageCategory.OTHER,
    "demo hvac plan":                PageCategory.OTHER,
    # Floor plans — only clearly mechanical headings
    "mechanical plan":                    PageCategory.FLOOR_PLAN,
    "hvac plan":                          PageCategory.FLOOR_PLAN,
    "air distribution plan":              PageCategory.FLOOR_PLAN,
    "ductwork plan":                      PageCategory.FLOOR_PLAN,
    "ventilation plan":                   PageCategory.FLOOR_PLAN,
    "supply air plan":                    PageCategory.FLOOR_PLAN,
    "exhaust plan":                       PageCategory.FLOOR_PLAN,
    "heating and cooling plan":           PageCategory.FLOOR_PLAN,
    "mechanical ventilation plan":        PageCategory.FLOOR_PLAN,
    # Non-mechanical plans — mapped to OTHER to block false positives
    "floor plan":                         PageCategory.OTHER,
    "plan view":                          PageCategory.OTHER,
    "roof plan":                          PageCategory.OTHER,
    "demolition reflected ceiling plan":  PageCategory.OTHER,
    "reflected ceiling plan":             PageCategory.OTHER,
    # Details / Diagrams
    "detail":                        PageCategory.OTHER,
    "details":                       PageCategory.OTHER,
    "riser diagram":                 PageCategory.OTHER,
    "control diagram":               PageCategory.OTHER,
    "flow diagram":                  PageCategory.OTHER,
    "schematic diagram":             PageCategory.OTHER,
    "one-line diagram":              PageCategory.OTHER,
    # Non-airflow plans
    "piping plan":                   PageCategory.OTHER,
    "plumbing plan":                 PageCategory.OTHER,
    "fire protection plan":          PageCategory.OTHER,
    "fire sprinkler plan":           PageCategory.OTHER,
    "electrical plan":               PageCategory.OTHER,
    "hydronic plan":                 PageCategory.OTHER,
    "life safety plan":              PageCategory.OTHER,
    # Non-HVAC schedules
    "plumbing schedule":             PageCategory.OTHER,
    "plumbing fixture schedule":     PageCategory.OTHER,
    "plumbing schedules":            PageCategory.OTHER,
    "fixture schedule":              PageCategory.OTHER,
    "equipment schedule":            PageCategory.OTHER,
    "fitness equipment schedule":    PageCategory.OTHER,
    "door schedule":                 PageCategory.OTHER,
    "hardware schedule":             PageCategory.OTHER,
    "lighting schedule":             PageCategory.OTHER,
    "electrical schedule":           PageCategory.OTHER,
    "furniture schedule":            PageCategory.OTHER,
    # Specifications
    "mechanical specifications":     PageCategory.OTHER,
    "specifications":                PageCategory.OTHER,
    "general notes":                 PageCategory.OTHER,
}

# Tentative floor plan headings — require text coverage check
TENTATIVE_FLOOR_PLAN_HEADINGS: list[str] = [
    "new work plan", "new construction plan",
    "new work mechanical plan", "mechanical new work plan",
    "mechanical new plan", "new mechanical plan",
    "hvac new work plan", "new hvac plan",
    "hvac new construction plan", "new construction mechanical plan",
    "mechanical new construction plan",
    "new work - mechanical", "mechanical - new work",
    "existing mechanical plan", "existing hvac plan",
    "existing conditions mechanical", "existing conditions - mechanical",
]

# Maximum text-coverage ratio for tentative headings to confirm as FLOOR_PLAN
TENTATIVE_COVERAGE_MAX: float = 0.12


# ======================================================================
# 4. LEGEND DETECTION THRESHOLDS
# ======================================================================

LEGEND_CONFIDENCE_HIGH: float = 0.62
LEGEND_CONFIDENCE_MEDIUM: float = 0.38
LEGEND_CONFIDENCE_LOW: float = 0.15


# ======================================================================
# 5. SCHEDULE EXTRACTION CONSTANTS
# ======================================================================

# DPI for rendering schedule pages — higher than title block (150)
# because schedule table cells have smaller text
SCHEDULE_OCR_DPI: int = 200

# Detects lines like "AHU SCHEDULE", "EXHAUST FAN SCHEDULE - TYPE A"
# The group before SCHEDULE is limited to 50 chars to avoid matching sentences.
# After SCHEDULE, only allow short suffixes (e.g., "- TYPE A", "(CONT)").
SCHEDULE_HEADING_RE = re.compile(
    r"^\s*([A-Z][A-Z0-9\s/\-&\.]{0,50}?)\s+SCHEDULE\b([\s\-–—:]*[A-Z0-9\s\-().]{0,30})?\s*$",
    re.IGNORECASE,
)

# Max length for a valid schedule heading line (filters out sentences)
SCHEDULE_HEADING_MAX_LEN: int = 80

# Equipment tags: AHU-1, EF-1, P-1, VAV-A1, FCU-101, UH-1A, etc.
# Requires a dash or space separator between the letter prefix and digits.
# This avoids matching model numbers like WSNH048 or junk like MERV8.
EQUIPMENT_TAG_RE = re.compile(
    r"\b([A-Z]{1,6}[-]\d{1,4}[A-Z]?)\b"
)

# Common false-positive tag prefixes — words that happen to match
# the equipment tag pattern (e.g., NOTE-2, WITH-1, AT-4).
EQUIPMENT_TAG_BLACKLIST: frozenset[str] = frozenset({
    "NOTE", "WITH", "THAN", "FROM", "OF", "AT", "BE", "BY",
    "AND", "OR", "TO", "IN", "ON", "AS", "IF", "SO", "NO",
    "PER", "FOR", "SEE", "USE", "REF", "MAX", "MIN", "PG",
    "FIG", "SEC", "VOL", "REV", "CLASS", "CODE", "UL",
    "ITEM", "SIZE", "TYPE", "PART", "NEMA", "MERV", "ASHRAE",
    "ANSI", "ASTM", "AMCA", "IEEE", "SMACNA", "SHEET",
    "WITHIN", "SHIELD", "EXTEND", "COOLED", "AUGUST",
})

# Column header keywords — identifies the header row to skip
TABLE_HEADER_KEYWORDS: list[str] = [
    "tag", "mark", "designation", "model", "type", "size",
    "cfm", "capacity", "mfr", "manufacturer", "hp", "volts",
]

# QTY column indicators
QTY_KEYWORDS: list[str] = ["qty", "quantity", "no."]


# ======================================================================
# 6. LEGEND OCR CONSTANTS
# ======================================================================

# DPI for rendering legend pages — same as schedule (small text)
LEGEND_OCR_DPI: int = 200


# ======================================================================
# 7. CONTENT CROPPING CONSTANTS
# ======================================================================

# DPI for rendering pages during content cropping.
# 400 DPI to match YOLO training tile resolution.
CONTENT_CROP_DPI: int = 400

# Scan start: skip the rightmost 5% (page border area)
CONTENT_CROP_START_FRAC: float = 0.95

# Scan stop: if no separator found by 50% of width, give up (no crop)
CONTENT_CROP_STOP_FRAC: float = 0.50

# Separator must span at least 80% of page height.
# This filters out table borders that align vertically but have gaps.
CONTENT_CROP_MIN_SPAN_FRAC: float = 0.80

# Edge detection threshold for Sobel-X gradient.
# Low value (10) catches even very light gray separator lines.
# Separator lines vary from black to very light gray across firms.
CONTENT_CROP_EDGE_THRESHOLD: int = 10


# ======================================================================
# 8. EQUIPMENT CATEGORIES (26 total — used by VLM counter)
# ======================================================================

EQUIPMENT_CATEGORIES: list[str] = [
    "AHU/RTU",
    "DOAS",
    "RAF",
    "Fan (Belt)",
    "Fan (DD)",
    "D/G",
    "VAV w/RHC",
    "VAV",
    "FPVAV",
    "FCU 4-pipe",
    "FCU 2-pipe",
    "Pump",
    "Coil",
    "Heat Exchanger",
    "Chiller",
    "Fume Hood",
    "Cooling Tower",
    "CRAC",
    "UH",
    "Boiler",
    "MAU",
    "AFMS",
    "WSHPs",
    "Ducted SS",
    "Ductless SS",
    "Kitchen Hood",
]
