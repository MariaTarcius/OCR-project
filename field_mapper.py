"""
field_mapper.py
---------------
Step 9: Smart Field Mapping (ADVANCED)
  - Nearest-text extraction (look for value block right/below keyword block)
  - Multi-keyword handling
  - Distance-based mapping (Euclidean / axis-aligned)
  - Confidence filtering

For each detected keyword block, we look for the "value" block
that is most likely to be the actual field value.
"""

import re
import math
import logging
from typing import List, Dict, Optional

logger = logging.getLogger("field_mapper")

# How far (pixels) to look for a value relative to the keyword label
MAX_HORIZONTAL_DIST = 600
MAX_VERTICAL_DIST   = 80

# Field schemas (regex for value extraction)
from field_detector import FIELD_SCHEMA, GLOBAL_PATTERNS


def map_fields(
    candidates: Dict[str, List[Dict]],
    structured: List[Dict],
    doc_type: str,
) -> Dict[str, Dict]:
    """
    For each field, find the best value from nearby blocks.

    Returns:
        {
            "Name": {"value": "Ravi Kumar", "confidence": 0.95, "bbox": [...]},
            ...
        }
    """
    schema   = FIELD_SCHEMA.get(doc_type, FIELD_SCHEMA["Other"])
    result   = {}

    for field, keyword_blocks in candidates.items():
        cfg    = schema.get(field, {})
        regex  = cfg.get("regex") or GLOBAL_PATTERNS.get(field)
        best   = _find_best_value(field, keyword_blocks, structured, regex)
        if best:
            result[field] = best

    logger.info(f"[FieldMapper] Mapped {len(result)} fields for doc_type={doc_type}")
    return result


# ─────────────────────────────────────────────────────────────────────────────

def _find_best_value(
    field: str,
    keyword_blocks: List[Dict],
    all_blocks: List[Dict],
    regex: Optional[str],
) -> Optional[Dict]:
    """
    For each keyword block, search for the value in:
    1. The keyword block itself (inline value)
    2. Blocks to the right (same row)
    3. Blocks directly below
    Then pick the candidate with the highest confidence.
    """
    scored = []

    for kw_blk in keyword_blocks:
        kx1, ky1, kx2, ky2 = kw_blk["bbox"]
        kw_text = kw_blk["text"]

        # ── Try inline extraction (value is in same block as keyword) ────────
        inline_val = _extract_inline(kw_text, regex)
        if inline_val:
            scored.append({
                "value":      inline_val,
                "confidence": kw_blk["confidence"],
                "bbox":       kw_blk["bbox"],
                "source":     "inline",
            })

        # ── Search neighboring blocks ────────────────────────────────────────
        for blk in all_blocks:
            if blk is kw_blk:
                continue

            bx1, by1, bx2, by2 = blk["bbox"]
            b_cx = (bx1 + bx2) / 2
            b_cy = (by1 + by2) / 2
            k_cx = (kx1 + kx2) / 2
            k_cy = (ky1 + ky2) / 2

            dx = b_cx - k_cx
            dy = b_cy - k_cy

            # Right neighbor (same row)
            is_right  = 0 < dx < MAX_HORIZONTAL_DIST and abs(dy) < MAX_VERTICAL_DIST / 2
            # Below neighbor
            is_below  = 0 < dy < MAX_VERTICAL_DIST and abs(dx) < MAX_HORIZONTAL_DIST / 2

            if not (is_right or is_below):
                continue

            dist = math.sqrt(dx**2 + dy**2)
            blk_text = blk["text"].strip()

            # Skip if this block looks like another label
            if _is_likely_label(blk_text):
                continue

            # Try regex extraction
            val = _extract_inline(blk_text, regex) if regex else blk_text
            if not val:
                val = blk_text

            if val:
                proximity_score = max(0.0, 1.0 - dist / 800)
                combined_conf   = blk["confidence"] * 0.7 + proximity_score * 0.3
                scored.append({
                    "value":      val,
                    "confidence": round(combined_conf, 4),
                    "bbox":       blk["bbox"],
                    "source":     "right" if is_right else "below",
                })

    if not scored:
        return None

    # Pick highest confidence
    best = max(scored, key=lambda s: s["confidence"])
    logger.debug(f"[FieldMapper] {field} → '{best['value']}' (conf={best['confidence']}, src={best['source']})")
    return best


def _extract_inline(text: str, regex: Optional[str]) -> Optional[str]:
    """Try to extract a regex match from text. Returns stripped match or None."""
    if not regex:
        return None
    m = re.search(regex, text, re.IGNORECASE)
    return m.group(0).strip() if m else None


# Labels typically are short (≤4 words) and don't contain digits or regex values
def _is_likely_label(text: str) -> bool:
    words = text.split()
    if len(words) > 6:
        return False
    if re.search(r'\d', text):
        return False
    return len(words) <= 3 and text.endswith((":", ".", "-"))
