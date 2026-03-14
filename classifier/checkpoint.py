"""
classifier/checkpoint.py
=========================
Interactive user checkpoints for reviewing classification results
and staged images before sending to the VLM.

Checkpoint 1 — after classification, before processing:
    Review page classifications, override categories, provide external images.

Checkpoint 2 — after processing, before VLM:
    Review staged images (schedule OCR text + cropped floor plan/legend PNGs).
"""

from __future__ import annotations

import os
from pathlib import Path

from classifier.models import (
    ClassificationResult,
    CroppedPage,
    PageCategory,
)


# ======================================================================
# Checkpoint 1: Classification Review
# ======================================================================

def checkpoint_classification(
    result: ClassificationResult,
) -> tuple[ClassificationResult, dict[str, bytes]]:
    """Interactive review of page classifications.

    Displays all page classifications and allows the user to:
    - Override a page's category
    - Provide an external image for a missing page type

    Returns:
        Tuple of (possibly modified result, external_images dict).
        external_images maps page_type ("FLOOR_PLAN" or "LEGEND") to PNG bytes.
    """
    external_images: dict[str, bytes] = {}

    while True:
        _display_classification(result, external_images)
        choice = input(
            "[Enter] Accept  [o] Override page  "
            "[p] Provide image  [q] Quit\n> "
        ).strip().lower()

        if choice == "":
            break
        elif choice == "o":
            _handle_override(result)
        elif choice == "p":
            _handle_provide_image(external_images)
        elif choice == "q":
            raise SystemExit("User quit.")
        else:
            print(f"  Unknown option: {choice!r}\n")

    return result, external_images


def _display_classification(
    result: ClassificationResult,
    external_images: dict[str, bytes],
) -> None:
    """Print the page classification table."""
    print("\n" + "=" * 60)
    print("  Page Classification Review")
    print("=" * 60)

    for pi in result.pages:
        name = ""
        if pi.title_block and pi.title_block.sheet_name:
            name = f'"{pi.title_block.sheet_name}"'
        print(
            f"  Page {pi.page_number:>3d}: {pi.category.value:<12s} "
            f"[{pi.source:<8s}] {name}"
        )

    print()
    print(f"  Schedule:    {result.schedule_pages}")
    print(f"  Floor plan:  {result.floor_plan_pages}")
    print(f"  Legend:       {result.legend_pages}")

    missing = result.missing_types if result.missing_types else ["none"]
    print(f"  Missing:     {', '.join(missing)}")

    if external_images:
        provided = ", ".join(external_images.keys())
        print(f"  Provided:    {provided}")

    print()


# Valid categories for user override
_CATEGORY_MAP = {
    "schedule": PageCategory.SCHEDULE,
    "floor_plan": PageCategory.FLOOR_PLAN,
    "legend": PageCategory.LEGEND,
    "other": PageCategory.OTHER,
}


def _handle_override(result: ClassificationResult) -> None:
    """Prompt user to override a page's category."""
    try:
        page_str = input("  Page number: ").strip()
        page_num = int(page_str)
    except (ValueError, EOFError):
        print("  Invalid page number.\n")
        return

    page_info = None
    for pi in result.pages:
        if pi.page_number == page_num:
            page_info = pi
            break

    if page_info is None:
        print(f"  Page {page_num} not found.\n")
        return

    print(f"  Current: {page_info.category.value} [{page_info.source}]")
    options = ", ".join(_CATEGORY_MAP.keys())
    cat_str = input(f"  New category ({options}): ").strip().lower()

    if cat_str not in _CATEGORY_MAP:
        print(f"  Invalid category: {cat_str!r}\n")
        return

    page_info.category = _CATEGORY_MAP[cat_str]
    page_info.source = "user"
    page_info.reason = "User override"
    page_info.confidence = "high"

    # Rebuild page lists after override
    from classifier.pipeline import HVACClassifier
    HVACClassifier.rebuild_page_lists(result)

    print(f"  Page {page_num} → {page_info.category.value}\n")


def _handle_provide_image(external_images: dict[str, bytes]) -> None:
    """Prompt user to provide an external image for a page type."""
    type_str = input("  Page type (floor_plan / legend): ").strip().lower()

    type_map = {
        "floor_plan": "FLOOR_PLAN",
        "legend": "LEGEND",
    }
    if type_str not in type_map:
        print(f"  Invalid type: {type_str!r}. Use 'floor_plan' or 'legend'.\n")
        return

    path_str = input("  Image file path: ").strip().strip('"').strip("'")
    img_path = Path(path_str)

    if not img_path.exists():
        print(f"  File not found: {img_path}\n")
        return

    try:
        img_bytes = img_path.read_bytes()
    except Exception as exc:
        print(f"  Error reading file: {exc}\n")
        return

    page_type = type_map[type_str]
    external_images[page_type] = img_bytes
    size_kb = len(img_bytes) / 1024
    print(f"  Added {page_type} image: {img_path.name} ({size_kb:.1f} KB)\n")


# ======================================================================
# Staging: Save images/text to disk for review
# ======================================================================

def save_staging(
    result: ClassificationResult,
    staging_dir: str | Path,
) -> list[dict]:
    """Save schedule OCR text and cropped images to a staging directory.

    Returns:
        List of file metadata dicts with keys: filename, path, size_bytes,
        page_type, page_number, is_external.
    """
    staging = Path(staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    staged_files: list[dict] = []

    # Schedule OCR texts
    se = result.schedule_extraction
    if se and se.raw_ocr_texts:
        for page_num, ocr_text in sorted(se.raw_ocr_texts.items()):
            fname = f"schedule_p{page_num}_ocr.txt"
            fpath = staging / fname
            fpath.write_text(ocr_text, encoding="utf-8")
            staged_files.append({
                "filename": fname,
                "path": str(fpath),
                "size_bytes": fpath.stat().st_size,
                "page_type": "SCHEDULE",
                "page_number": page_num,
                "is_external": False,
            })

    # Legend OCR texts
    if result.legend_ocr_texts:
        for page_num, ocr_text in sorted(result.legend_ocr_texts.items()):
            fname = f"legend_p{page_num}_ocr.txt"
            fpath = staging / fname
            fpath.write_text(ocr_text, encoding="utf-8")
            staged_files.append({
                "filename": fname,
                "path": str(fpath),
                "size_bytes": fpath.stat().st_size,
                "page_type": "LEGEND",
                "page_number": page_num,
                "is_external": False,
            })

    # Cropped page images
    for cp in result.cropped_pages:
        if cp.is_external:
            fname = f"{cp.page_type.lower()}_external.png"
        else:
            fname = f"{cp.page_type.lower()}_p{cp.page_number}.png"
        fpath = staging / fname
        fpath.write_bytes(cp.image_bytes)
        staged_files.append({
            "filename": fname,
            "path": str(fpath),
            "size_bytes": len(cp.image_bytes),
            "page_type": cp.page_type,
            "page_number": cp.page_number,
            "is_external": cp.is_external,
        })

        # Save quadrant splits for FLOOR_PLAN pages
        if cp.page_type == "FLOOR_PLAN" and cp.page_number in result.quadrants:
            for quad in result.quadrants[cp.page_number]:
                q_label = quad.label.lower()  # "q1", "q2", etc.
                if cp.is_external:
                    q_fname = f"floor_plan_external_{q_label}.png"
                else:
                    q_fname = f"floor_plan_p{cp.page_number}_{q_label}.png"
                q_fpath = staging / q_fname
                q_fpath.write_bytes(quad.image_bytes)
                staged_files.append({
                    "filename": q_fname,
                    "path": str(q_fpath),
                    "size_bytes": len(quad.image_bytes),
                    "page_type": "QUADRANT",
                    "page_number": cp.page_number,
                    "is_external": cp.is_external,
                })

    return staged_files


# ======================================================================
# Checkpoint 2: Staged Images Review
# ======================================================================

def checkpoint_images(
    result: ClassificationResult,
    staging_dir: str | Path,
    staged_files: list[dict],
) -> ClassificationResult:
    """Interactive review of staged images before VLM processing.

    Allows the user to replace any staged image with an alternative file.

    Returns:
        Possibly modified ClassificationResult.
    """
    staging = Path(staging_dir)

    while True:
        _display_staged_files(staged_files, staging)
        choice = input(
            "[Enter] Accept  [r] Replace image  [q] Quit\n> "
        ).strip().lower()

        if choice == "":
            break
        elif choice == "r":
            _handle_replace(result, staging, staged_files)
        elif choice == "q":
            raise SystemExit("User quit.")
        else:
            print(f"  Unknown option: {choice!r}\n")

    return result


def _display_staged_files(
    staged_files: list[dict],
    staging: Path,
) -> None:
    """Print the staged file listing."""
    print("\n" + "=" * 60)
    print("  Staged Images")
    print("=" * 60)

    for i, sf in enumerate(staged_files, 1):
        size_kb = sf["size_bytes"] / 1024
        ext_tag = " [external]" if sf["is_external"] else ""
        page_tag = (
            f"page {sf['page_number']}"
            if sf["page_number"] > 0
            else "user-provided"
        )
        print(
            f"  {i:>2d}. {sf['filename']:<35s} "
            f"{size_kb:>8.1f} KB   [{sf['page_type']}, {page_tag}]{ext_tag}"
        )

    print(f"\n  Review files in: {staging.resolve()}\n")


def _handle_replace(
    result: ClassificationResult,
    staging: Path,
    staged_files: list[dict],
) -> None:
    """Prompt user to replace a staged file."""
    try:
        idx_str = input("  File number: ").strip()
        idx = int(idx_str) - 1
    except (ValueError, EOFError):
        print("  Invalid number.\n")
        return

    if idx < 0 or idx >= len(staged_files):
        print(f"  Number out of range (1-{len(staged_files)}).\n")
        return

    sf = staged_files[idx]
    print(f"  Replacing: {sf['filename']}")

    path_str = input("  New image file path: ").strip().strip('"').strip("'")
    img_path = Path(path_str)

    if not img_path.exists():
        print(f"  File not found: {img_path}\n")
        return

    try:
        img_bytes = img_path.read_bytes()
    except Exception as exc:
        print(f"  Error reading file: {exc}\n")
        return

    # Overwrite in staging directory
    dest = staging / sf["filename"]
    dest.write_bytes(img_bytes)
    sf["size_bytes"] = len(img_bytes)

    # Update the corresponding CroppedPage in result
    for cp in result.cropped_pages:
        matches_page = (
            cp.page_type == sf["page_type"]
            and cp.page_number == sf["page_number"]
            and cp.is_external == sf["is_external"]
        )
        if matches_page:
            cp.image_bytes = img_bytes
            break

    size_kb = len(img_bytes) / 1024
    print(f"  Replaced with: {img_path.name} ({size_kb:.1f} KB)\n")
