"""
structurer.py
-------------
Step 7: Text Structuring Layer
  - Sort OCR blocks top→bottom, left→right using bounding boxes
  - Group related text blocks (same row = within Y_TOLERANCE pixels)
  - Assign row/col metadata for position-based field detection
"""

import logging
from typing import List, Dict

logger = logging.getLogger("structurer")

Y_TOLERANCE = 15   # pixels — blocks within this Y range are on the same "row"
X_GAP       = 40   # pixels — max horizontal gap within a group


def structure_text(ocr_results: List[Dict]) -> List[Dict]:
    """
    Sort and group OCR results into structured rows.

    Returns:
        List of block dicts with added fields:
        - row_index: int  (row number top→bottom)
        - col_index: int  (column within row, left→right)
        - center_x, center_y: float
    """
    if not ocr_results:
        return []

    # ── Compute centers ──────────────────────────────────────────────────────
    for blk in ocr_results:
        x1, y1, x2, y2 = blk["bbox"]
        blk["center_x"] = (x1 + x2) / 2
        blk["center_y"] = (y1 + y2) / 2

    # ── Sort top→bottom, then left→right ────────────────────────────────────
    sorted_blocks = sorted(ocr_results, key=lambda b: (b["center_y"], b["center_x"]))

    # ── Assign row indices ───────────────────────────────────────────────────
    rows = []
    current_row = [sorted_blocks[0]]
    current_y = sorted_blocks[0]["center_y"]

    for blk in sorted_blocks[1:]:
        if abs(blk["center_y"] - current_y) <= Y_TOLERANCE:
            current_row.append(blk)
        else:
            rows.append(sorted(current_row, key=lambda b: b["center_x"]))
            current_row = [blk]
            current_y = blk["center_y"]
    rows.append(sorted(current_row, key=lambda b: b["center_x"]))

    # ── Flatten and annotate ─────────────────────────────────────────────────
    structured = []
    for row_idx, row in enumerate(rows):
        for col_idx, blk in enumerate(row):
            blk["row_index"] = row_idx
            blk["col_index"] = col_idx
            structured.append(blk)

    logger.info(
        f"[Structurer] {len(structured)} blocks in {len(rows)} rows "
        f"(avg {len(structured)/max(len(rows),1):.1f} blocks/row)"
    )
    return structured
