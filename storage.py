"""
storage.py
----------
Step 12: Storage Layer
  - Save extracted fields to Excel (openpyxl, formatted)
  - Save to JSON
  - Column mapping per document type
"""

import json
import logging
import os
from typing import List, Dict

logger = logging.getLogger("storage")


def save_to_excel(records: List[Dict], output_path: str) -> str:
    """
    Save list of validated field dicts to a formatted Excel file.

    Each page becomes a row; fields become columns.
    Includes: value, confidence, valid flag columns.
    """
    try:
        import openpyxl
        from openpyxl.styles import (
            Font, PatternFill, Alignment, Border, Side
        )
    except ImportError:
        raise ImportError("openpyxl required: pip install openpyxl")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Extracted Data"

    # ── Collect all unique field names ────────────────────────────────────────
    meta_keys = {"_page", "_doc_type"}
    field_names = []
    for rec in records:
        for k in rec:
            if k not in meta_keys and k not in field_names:
                field_names.append(k)

    # ── Header style ──────────────────────────────────────────────────────────
    header_fill   = PatternFill("solid", fgColor="1E293B")
    header_font   = Font(bold=True, color="38BDF8", size=11)
    center_align  = Alignment(horizontal="center", vertical="center")
    thin_border   = Border(
        left=Side(style="thin", color="334155"),
        right=Side(style="thin", color="334155"),
        top=Side(style="thin", color="334155"),
        bottom=Side(style="thin", color="334155"),
    )

    # ── Build header row ──────────────────────────────────────────────────────
    headers = ["Page", "Doc Type"] + field_names + [f"{f}_confidence" for f in field_names]
    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.font      = header_font
        cell.fill      = header_fill
        cell.alignment = center_align
        cell.border    = thin_border

    # ── Data rows ─────────────────────────────────────────────────────────────
    valid_fill   = PatternFill("solid", fgColor="0F2A1D")
    invalid_fill = PatternFill("solid", fgColor="2A0F0F")

    for row_idx, rec in enumerate(records, start=2):
        row_data = [rec.get("_page", ""), rec.get("_doc_type", "")]

        values = []
        confidences = []
        valid_flags = []

        for f in field_names:
            fdata = rec.get(f, {})
            if isinstance(fdata, dict):
                values.append(fdata.get("value", ""))
                confidences.append(fdata.get("confidence", ""))
                valid_flags.append(fdata.get("valid", True))
            else:
                values.append(str(fdata) if fdata else "")
                confidences.append("")
                valid_flags.append(True)

        row_data.extend(values)
        row_data.extend(confidences)

        for col_idx, val in enumerate(row_data, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.border = thin_border
            cell.alignment = Alignment(vertical="center")

            # Colour invalid field cells
            if col_idx >= 3 and col_idx < 3 + len(field_names):
                field_offset = col_idx - 3
                if not valid_flags[field_offset]:
                    cell.fill = invalid_fill

        # Alternating row background
        if row_idx % 2 == 0:
            for col_idx in range(1, 3):
                ws.cell(row=row_idx, column=col_idx).fill = PatternFill("solid", fgColor="111827")

    # ── Auto-width columns ────────────────────────────────────────────────────
    for col in ws.columns:
        max_len = max((len(str(cell.value or "")) for cell in col), default=10)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 40)

    # ── Freeze header row ─────────────────────────────────────────────────────
    ws.freeze_panes = "A2"

    wb.save(output_path)
    logger.info(f"[Storage] Excel saved → {output_path}")
    return output_path


def save_to_json(records: List[Dict], output_path: str) -> str:
    """Save records to a clean JSON file."""
    # Clean up non-serializable types
    clean = []
    for rec in records:
        clean_rec = {}
        for k, v in rec.items():
            if isinstance(v, dict):
                clean_rec[k] = {str(ik): str(iv) for ik, iv in v.items()}
            else:
                clean_rec[k] = str(v)
        clean.append(clean_rec)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)

    logger.info(f"[Storage] JSON saved → {output_path}")
    return output_path
