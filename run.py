"""
run.py — CLI entry point for HVAC equipment counting pipeline.
================================================================

Usage:
    python run.py drawings.pdf
    python run.py drawings.pdf --interactive
    python run.py drawings.pdf --verbose
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from classifier import HVACClassifier, ClassificationResult
from config import (
    GOOGLE_VISION_API_KEY,
    YOLO_MODEL_PATH,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="HVAC Equipment Counter — classify pages and count equipment from mechanical PDFs.",
    )
    p.add_argument("pdf_path", help="Path to the input PDF.")
    p.add_argument(
        "--interactive", action="store_true",
        help="Enable interactive checkpoints for classification review and cropping.",
    )
    p.add_argument(
        "--json-output", default=None,
        help="Path to write JSON result.",
    )
    p.add_argument(
        "--excel-output", default=None,
        help="Path to write Excel result (.xlsx). Defaults to results/<pdf_name>.xlsx.",
    )
    p.add_argument(
        "--verbose", action="store_true",
        help="Enable DEBUG logging.",
    )
    return p


def _result_to_dict(result: ClassificationResult) -> dict:
    """Convert ClassificationResult to a JSON-serializable dict."""
    pages = []
    for pi in result.pages:
        page_dict = {
            "page": pi.page_number,
            "category": pi.category.value,
            "confidence": pi.confidence,
            "reason": pi.reason,
            "source": pi.source,
        }
        if pi.title_block:
            page_dict["title_block"] = {
                "sheet_number": pi.title_block.sheet_number,
                "sheet_name": pi.title_block.sheet_name,
                "sheet_prefix": pi.title_block.sheet_prefix,
                "is_mechanical": pi.title_block.is_mechanical,
            }
        pages.append(page_dict)

    # Schedule extraction
    schedule_extraction = None
    se = result.schedule_extraction
    if se is not None:
        schedule_extraction = {
            "tables": [
                {
                    "heading": t.heading,
                    "count": t.count,
                    "tags": t.tags,
                    "has_qty_column": t.has_qty_column,
                    "page_number": t.page_number,
                }
                for t in se.tables
            ],
            "equipment_counts": se.equipment_counts,
            "status": se.status,
            "error": se.error,
        }

    # YOLO counting
    yolo_counting = None
    vc = result.vlm_counting
    if vc is not None:
        yolo_counting = {
            "quadrant_counts": [
                {
                    "page_number": qc.page_number,
                    "quadrant_label": qc.quadrant_label,
                    "counts": qc.counts,
                    "status": qc.status,
                    "error": qc.error,
                }
                for qc in vc.quadrant_counts
            ],
            "aggregated_counts": vc.aggregated_counts,
            "floor_plan_totals": {
                str(k): v for k, v in vc.floor_plan_totals.items()
            },
            "status": vc.status,
            "error": vc.error,
        }

    return {
        "total_pages": result.total_pages,
        "schedule_pages": result.schedule_pages,
        "floor_plan_pages": result.floor_plan_pages,
        "legend_pages": result.legend_pages,
        "skipped_pages": result.skipped_pages,
        "unclassified_pages": result.unclassified_pages,
        "missing_types": result.missing_types,
        "pages": pages,
        "schedule_extraction": schedule_extraction,
        "yolo_counting": yolo_counting,
        "status": result.status,
        "error": result.error,
    }


def _export_excel(result: ClassificationResult, output_path: Path) -> None:
    """Export results to an Excel file."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

    wb = Workbook()

    # --- Sheet 1: Summary ---
    ws_summary = wb.active
    ws_summary.title = "Summary"

    header_font = Font(bold=True, size=12)
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font_white = Font(bold=True, size=11, color="FFFFFF")
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    # Title
    ws_summary["A1"] = "HVAC Equipment Count — Summary"
    ws_summary["A1"].font = Font(bold=True, size=14)
    ws_summary.merge_cells("A1:C1")

    # Equipment counts
    vc = result.vlm_counting
    if vc and vc.aggregated_counts:
        row = 3
        ws_summary[f"A{row}"] = "Equipment Counts (YOLO)"
        ws_summary[f"A{row}"].font = header_font

        row += 1
        for col_letter, header_text in [("A", "Category"), ("B", "Count")]:
            cell = ws_summary[f"{col_letter}{row}"]
            cell.value = header_text
            cell.font = header_font_white
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")
            cell.border = thin_border

        _EXCEL_EXCLUDE = {"VAV designation box", "Square Supply Air Diffuser", "VAV w/RHC"}
        for cat, count in sorted(vc.aggregated_counts.items()):
            if count > 0 and cat not in _EXCEL_EXCLUDE:
                row += 1
                ws_summary[f"A{row}"] = cat
                ws_summary[f"A{row}"].border = thin_border
                ws_summary[f"B{row}"] = count
                ws_summary[f"B{row}"].border = thin_border
                ws_summary[f"B{row}"].alignment = Alignment(horizontal="center")

        # Total row
        dg = vc.aggregated_counts.get("D/G", 0)
        vav_total = (
            vc.aggregated_counts.get("VAV w/RHC", 0)
            + vc.aggregated_counts.get("VAV", 0)
            + vc.aggregated_counts.get("FPVAV", 0)
        )
        row += 1
        ws_summary[f"A{row}"] = "TOTAL (D/G + VAV all types)"
        ws_summary[f"A{row}"].font = Font(bold=True)
        ws_summary[f"A{row}"].border = thin_border
        ws_summary[f"B{row}"] = dg + vav_total
        ws_summary[f"B{row}"].font = Font(bold=True)
        ws_summary[f"B{row}"].border = thin_border
        ws_summary[f"B{row}"].alignment = Alignment(horizontal="center")

    # Per-page breakdown
    if vc and vc.floor_plan_totals:
        row += 2
        ws_summary[f"A{row}"] = "Per-Page Breakdown"
        ws_summary[f"A{row}"].font = header_font

        row += 1
        headers = ["Page"]
        # Get all categories that have nonzero counts on any page
        all_cats = set()
        for page_counts in vc.floor_plan_totals.values():
            for cat, count in page_counts.items():
                if count > 0 and cat not in _EXCEL_EXCLUDE:
                    all_cats.add(cat)
        all_cats = sorted(all_cats)
        headers.extend(all_cats)

        for col_idx, h in enumerate(headers):
            col_letter = chr(65 + col_idx)  # A, B, C, ...
            cell = ws_summary[f"{col_letter}{row}"]
            cell.value = h
            cell.font = header_font_white
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")
            cell.border = thin_border

        for page_num in sorted(vc.floor_plan_totals):
            row += 1
            ws_summary[f"A{row}"] = page_num
            ws_summary[f"A{row}"].border = thin_border
            ws_summary[f"A{row}"].alignment = Alignment(horizontal="center")
            page_counts = vc.floor_plan_totals[page_num]
            for col_idx, cat in enumerate(all_cats):
                col_letter = chr(66 + col_idx)  # B, C, D, ...
                cell = ws_summary[f"{col_letter}{row}"]
                cell.value = page_counts.get(cat, 0)
                cell.border = thin_border
                cell.alignment = Alignment(horizontal="center")

    # --- Sheet 2: Schedule Extraction ---
    se = result.schedule_extraction
    if se and se.tables:
        ws_sched = wb.create_sheet("Schedules")
        sched_headers = ["Heading", "Count", "Tags", "QTY Column", "Page"]
        for col_idx, h in enumerate(sched_headers):
            col_letter = chr(65 + col_idx)
            cell = ws_sched[f"{col_letter}1"]
            cell.value = h
            cell.font = header_font_white
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")
            cell.border = thin_border

        for i, tbl in enumerate(se.tables, start=2):
            ws_sched[f"A{i}"] = tbl.heading
            ws_sched[f"B{i}"] = tbl.count
            ws_sched[f"C{i}"] = ", ".join(tbl.tags)
            ws_sched[f"D{i}"] = "Yes" if tbl.has_qty_column else "No"
            ws_sched[f"E{i}"] = tbl.page_number
            for col_letter in "ABCDE":
                ws_sched[f"{col_letter}{i}"].border = thin_border

    # Auto-size columns
    for ws in wb.worksheets:
        for col in ws.columns:
            max_len = 0
            col_letter = None
            for cell in col:
                if col_letter is None and hasattr(cell, "column_letter"):
                    col_letter = cell.column_letter
                if cell.value:
                    max_len = max(max_len, len(str(cell.value)))
            if col_letter and max_len > 0:
                ws.column_dimensions[col_letter].width = min(max_len + 4, 50)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(output_path))
    logger.info("Excel report saved: %s", output_path)


def _print_summary(result: ClassificationResult) -> None:
    print("\n" + "=" * 60)
    print("  HVAC EQUIPMENT COUNTER — RESULTS")
    print("=" * 60)
    print(f"  Total Pages:       {result.total_pages}")
    print(f"  Schedule Pages:    {result.schedule_pages}")
    print(f"  Floor Plan Pages:  {result.floor_plan_pages}")
    print(f"  Legend Pages:      {result.legend_pages}")
    print(f"  Skipped Pages:     {result.skipped_pages}")
    print(f"  Status:            {result.status}")

    if result.missing_types:
        print(f"\n  Missing Types:     {result.missing_types}")

    # Per-page details
    print("\n  Per-Page Classification:")
    print("  " + "-" * 56)
    for pi in result.pages:
        src_tag = f"[{pi.source}]" if pi.source else ""
        print(
            f"  Page {pi.page_number:>3d} | {pi.category.value:<12s} "
            f"| {pi.confidence:<6s} | {src_tag}"
        )

    # Schedule extraction results
    se = result.schedule_extraction
    if se and se.tables:
        print("\n  " + "-" * 56)
        print("  Schedule Extraction:")
        print("  " + "-" * 56)
        for tbl in se.tables:
            tags_str = ", ".join(tbl.tags[:10])
            if len(tbl.tags) > 10:
                tags_str += f", ... (+{len(tbl.tags) - 10} more)"
            qty_flag = " (QTY)" if tbl.has_qty_column else ""
            print(
                f"    {tbl.heading:<30s}  {tbl.count:>3d} unit(s){qty_flag}"
                f"  [{tags_str}]"
            )

    # YOLO counting results
    vc = result.vlm_counting
    if vc is not None:
        print("  " + "-" * 56)
        print("  YOLO Equipment Counting:")
        print("  " + "-" * 56)
        print(f"    Status: {vc.status}")

        if vc.floor_plan_totals:
            for page_num in sorted(vc.floor_plan_totals):
                page_counts = vc.floor_plan_totals[page_num]
                nonzero = {k: v for k, v in page_counts.items() if v > 0}
                if nonzero:
                    print(f"\n    Page {page_num}:")
                    for cat, count in nonzero.items():
                        print(f"      {cat:<30s} {count:>4d}")

        if vc.aggregated_counts:
            agg = vc.aggregated_counts
            dg = agg.get("D/G", 0)
            vav_total = (
                agg.get("VAV w/RHC", 0)
                + agg.get("VAV", 0)
                + agg.get("FPVAV", 0)
            )
            if dg > 0 or vav_total > 0:
                print()
                print("    " + "-" * 40)
                print("    GRAND TOTAL (all pages):")
                print("    " + "-" * 40)
                if dg > 0:
                    print(f"      {'D/G':<20s} {dg:>4d}")
                if vav_total > 0:
                    print(f"      {'VAV (all types)':<20s} {vav_total:>4d}")
                print(f"      {'TOTAL':<20s} {dg + vav_total:>4d}")

    print()


def _run_interactive(clf: HVACClassifier) -> ClassificationResult:
    """Run pipeline with interactive checkpoints."""
    from classifier.checkpoint import checkpoint_classification
    from classifier.legend_cropper import crop_floor_plan_interactive
    from classifier.quadrant_splitter import QuadrantSplitter

    result = clf.classify()

    # Checkpoint 1: review classifications
    result, external_images = checkpoint_classification(result)

    # Render floor plan pages (no title block cropping)
    clf.process(result, external_images=external_images or None)

    # Interactive floor plan crop (tkinter) — user selects the relevant area
    crop_floor_plan_interactive(result)

    # Split into quadrants AFTER user crop
    splitter = QuadrantSplitter()
    for cp in result.cropped_pages:
        if cp.page_type == "FLOOR_PLAN" and cp.image_bytes:
            result.quadrants[cp.page_number] = splitter.split(cp)

    # YOLO counting
    clf.count_equipment(result)

    return result


def main() -> None:
    args = build_parser().parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    clf = HVACClassifier(
        pdf_path=args.pdf_path,
        google_vision_credentials=GOOGLE_VISION_API_KEY,
        yolo_model_path=YOLO_MODEL_PATH,
    )

    if args.interactive:
        try:
            result = _run_interactive(clf)
        except SystemExit as e:
            print(f"\n{e}")
            sys.exit(0)
        except Exception as exc:
            logger.exception("Pipeline failed.")
            result = ClassificationResult()
            result.status = "error"
            result.error = str(exc)
        finally:
            clf.close()
    else:
        try:
            result = clf.classify()
            clf.process(result)
            clf.count_equipment(result)
        except Exception as exc:
            logger.exception("Pipeline failed.")
            result = ClassificationResult()
            result.status = "error"
            result.error = str(exc)
        finally:
            clf.close()

    _print_summary(result)

    # JSON output
    json_data = _result_to_dict(result)
    if args.json_output:
        jp = Path(args.json_output)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(json_data, indent=2))
        logger.info("JSON written to %s", jp)

    # Excel output
    pdf_name = Path(args.pdf_path).stem
    excel_path = Path(args.excel_output) if args.excel_output else Path("results") / f"{pdf_name}.xlsx"
    _export_excel(result, excel_path)

    # Final combined count line
    vc = result.vlm_counting
    if vc and vc.aggregated_counts:
        dg = vc.aggregated_counts.get("D/G", 0)
        vav_total = (
            vc.aggregated_counts.get("VAV w/RHC", 0)
            + vc.aggregated_counts.get("VAV", 0)
            + vc.aggregated_counts.get("FPVAV", 0)
        )
        pages = sorted(vc.floor_plan_totals.keys())
        parts = []
        if dg > 0:
            parts.append(f"D/G={dg}")
        if vav_total > 0:
            parts.append(f"VAV(all types)={vav_total}")
        if parts:
            print(f"COMBINED COUNT (pages {pages}): {', '.join(parts)}")

    if result.status != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
