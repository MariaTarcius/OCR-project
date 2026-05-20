"""
cheque_extractor.py
-------------------
Cheque-specific post-processing on top of generic OCR blocks.

Goal:
- Use horizontal (row-wise) layout cues to improve fields like Pay_To, Amount_Words,
  Amount_Digits, Bank_Name, Drawer_Name.
- Avoid common false matches (e.g., "31" from MICR line becoming Drawer_Name).

Input:
- ocr_all: list of {"text","bbox","confidence"} from PaddleOCR (unfiltered).
- structured: list of blocks with row_index/col_index/center_x/center_y (from structurer.structure_text()).

Output:
- dict field -> {"value","confidence","valid"} (same shape as validator output).
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple, Optional


_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", re.IGNORECASE)
_MICR_RE = re.compile(r"\b\d{9}\b")
_AC_RE = re.compile(r"\b\d{9,18}\b")
_AMT_RE = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?(?!\d)")
_PIN_RE = re.compile(r"\b\d{6}\b")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _row_lines(structured: List[dict]) -> List[str]:
    if not structured:
        return []
    max_row = max(b.get("row_index", 0) for b in structured)
    lines: List[str] = []
    for ridx in range(max_row + 1):
        row = [b for b in structured if b.get("row_index") == ridx]
        row.sort(key=lambda b: b.get("center_x", 0))
        line = _norm(" ".join(_norm(str(b.get("text", ""))) for b in row if _norm(str(b.get("text", ""))))))
        if line:
            lines.append(line)
    return lines


def _doc_wh(ocr_all: List[dict]) -> Tuple[int, int]:
    if not ocr_all:
        return 0, 0
    max_x2 = max(int(r["bbox"][2]) for r in ocr_all if r.get("bbox"))
    max_y2 = max(int(r["bbox"][3]) for r in ocr_all if r.get("bbox"))
    return max_x2, max_y2


def _best_text_block(blocks: List[dict]) -> Optional[dict]:
    if not blocks:
        return None
    return max(blocks, key=lambda b: float(b.get("confidence", 0.0)))


def extract_cheque_overrides(ocr_all: List[dict], structured: List[dict]) -> Dict[str, Dict]:
    """
    Returns field overrides to apply after generic mapping/validation.
    """
    out: Dict[str, Dict] = {}
    lines = _row_lines(structured)
    w, h = _doc_wh(ocr_all)

    full = " ".join(_norm(r.get("text", "")) for r in ocr_all if _norm(r.get("text", "")))
    full_l = full.lower()

    # ── Bank name: top header line containing 'bank', excluding IFSC line ──
    bank_line = ""
    for ln in lines[:8]:
        lnl = ln.lower()
        if "bank" in lnl and "ifsc" not in lnl and not _IFSC_RE.search(ln):
            bank_line = ln
            break
    # Some cheques have logo word like "SyndicateBank" without space
    if not bank_line:
        for ln in lines[:8]:
            if re.search(r"[A-Za-z]+bank", ln, re.IGNORECASE) and "ifsc" not in ln.lower():
                bank_line = ln
                break
    if bank_line:
        # keep just the part around BANK word
        out["Bank_Name"] = {"value": bank_line, "confidence": 0.7, "valid": True}

    # ── IFSC: regex from full text ──
    m = _IFSC_RE.search(full.upper())
    if m:
        out["IFSC"] = {"value": m.group(0).upper(), "confidence": 0.8, "valid": True}

    # ── MICR: prefer bottom-area 9-digit blocks (avoid IFSC) ──
    micr_candidates = []
    for r in ocr_all:
        t = _norm(r.get("text", ""))
        if not t or not _MICR_RE.fullmatch(re.sub(r"\D", "", t)):
            continue
        x1, y1, x2, y2 = r["bbox"]
        if h and y1 < 0.65 * h:
            continue
        micr_candidates.append(r)
    best_micr = _best_text_block(micr_candidates)
    if best_micr:
        out["MICR"] = {
            "value": re.sub(r"\D", "", _norm(best_micr.get("text", ""))),
            "confidence": float(best_micr.get("confidence", 0.5)),
            "valid": True,
        }

    # ── Account number: long digit sequence near "a/c" label line ──
    ac_val = ""
    for ln in lines:
        lnl = ln.lower()
        if "a/c" in lnl or "ac" in lnl and "no" in lnl or "account" in lnl:
            m2 = _AC_RE.search(re.sub(r"[^\d ]", " ", ln))
            if m2:
                ac_val = m2.group(0)
                break
    if not ac_val:
        # fallback: pick longest 9-18 digit token anywhere
        all_nums = _AC_RE.findall(re.sub(r"[^\d ]", " ", full))
        if all_nums:
            ac_val = max(all_nums, key=len)
    if ac_val:
        out["Account_No"] = {"value": ac_val, "confidence": 0.7, "valid": True}

    # ── Amount digits: right-side numeric with commas/decimals or near ₹ ──
    amt_candidates = []
    for r in ocr_all:
        t = _norm(r.get("text", ""))
        if not t:
            continue
        if not _AMT_RE.search(t.replace("₹", "")):
            continue
        x1, y1, x2, y2 = r["bbox"]
        if w and x1 < 0.55 * w:
            continue
        # avoid picking MICR/account-like very long numbers
        digits_only = re.sub(r"\D", "", t)
        if len(digits_only) >= 9:
            continue
        amt_candidates.append(r)
    best_amt = _best_text_block(amt_candidates)
    if best_amt:
        txt = _norm(best_amt.get("text", ""))
        m3 = _AMT_RE.search(txt.replace("₹", ""))
        if m3:
            out["Amount_Digits"] = {"value": m3.group(0), "confidence": float(best_amt.get("confidence", 0.6)), "valid": True}

    # ── Amount words: take text after 'rupees' on the same line ──
    amt_words = ""
    for ln in lines:
        lnl = ln.lower()
        if "rupees" in lnl:
            # keep words after 'rupees'
            after = re.split(r"rupees", ln, flags=re.IGNORECASE, maxsplit=1)[-1]
            after = re.sub(r"\bonly\b.*$", "", after, flags=re.IGNORECASE).strip(" -:,.")
            after = _norm(after)
            if after:
                amt_words = after
                break
    if amt_words:
        out["Amount_Words"] = {"value": amt_words, "confidence": 0.65, "valid": True}

    # ── Pay to: same line as 'pay' (exclude bank/ifsc lines) ──
    pay_to = ""
    for ln in lines:
        lnl = ln.lower()
        if lnl.startswith("pay") or " pay " in f" {lnl} ":
            if "payable" in lnl:
                continue
            after = re.split(r"\bpay\b", ln, flags=re.IGNORECASE, maxsplit=1)[-1]
            after = re.sub(r"\bto\b", "", after, flags=re.IGNORECASE).strip(" -:,.")
            after = _norm(after)
            # remove trailing "or bearer"
            after = re.sub(r"\bor\s+bearer\b.*$", "", after, flags=re.IGNORECASE).strip()
            if after and len(after) >= 3:
                pay_to = after
                break
    if pay_to:
        out["Pay_To"] = {"value": pay_to, "confidence": 0.6, "valid": True}

    # ── Pincode: first 6-digit from top header ──
    pm = _PIN_RE.search(full)
    if pm:
        out["Pincode"] = {"value": pm.group(0), "confidence": 0.8, "valid": True}

    # ── Drawer name (signature name): bottom-right letter-ish token (not numeric) ──
    if w and h:
        sig_blocks = []
        for r in ocr_all:
            t = _norm(r.get("text", ""))
            if not t:
                continue
            if any(k in t.lower() for k in ("please", "sign", "authorised", "bearer", "ifsc", "micr")):
                continue
            if re.fullmatch(r"\d+", re.sub(r"\D", "", t or "")) and len(re.sub(r"\D", "", t)) >= 2:
                continue
            if not re.search(r"[A-Za-z]", t):
                continue
            x1, y1, x2, y2 = r["bbox"]
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            if cx < 0.65 * w or cy < 0.55 * h:
                continue
            sig_blocks.append(r)
        best_sig = _best_text_block(sig_blocks)
        if best_sig:
            out["Drawer_Name"] = {
                "value": _norm(best_sig.get("text", "")),
                "confidence": float(best_sig.get("confidence", 0.55)),
                "valid": True,
            }

    return out

