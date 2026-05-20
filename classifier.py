"""
classifier.py
-------------
Step 2: Document Classification
Identifies document type from filename + quick OCR keyword scan.
Supports: Aadhaar, PAN, Cheque, Other
"""

import os
import re
import logging
from pathlib import Path

logger = logging.getLogger("classifier")

# ── Keyword sets per document type ────────────────────────────────────────────
KEYWORDS = {
    "Aadhaar": [
        "aadhaar", "aadhar", "uid", "uidai", "unique identification",
        "government of india", "dob", "आधार", "enrollment", "enrolment",
        "your aadhaar", "xxxx xxxx"
    ],
    "PAN": [
        "permanent account number", "pan", "income tax department",
        "income tax", "govt. of india", "date of birth", "father",
        "आयकर विभाग"
    ],
    "Cheque": [
        "pay", "a/c payee", "account payee", "rupees", "rs.",
        "ifsc", "micr", "bank", "cheque", "check", "date", "branch",
        "sign", "₹", "amount"
    ],
}

FILENAME_HINTS = {
    "Aadhaar": ["aadhaar", "aadhar", "uid"],
    "PAN": ["pan", "pancard"],
    "Cheque": ["cheque", "check", "chq"],
}


def classify_document(file_path: str) -> str:
    """
    Classify a document as Aadhaar / PAN / Cheque / Other.

    Strategy:
    1. Check filename for hints
    2. Quick text scan (first 500 chars of image via lightweight OCR or fallback)
    3. Return best match
    """
    fname = Path(file_path).stem.lower()

    # ── Step 1: Filename hint ──────────────────────────────────────────────
    for doc_type, hints in FILENAME_HINTS.items():
        if any(h in fname for h in hints):
            logger.info(f"[Classifier] Filename hint → {doc_type}")
            return doc_type

    # ── Step 2: Lightweight text extraction ───────────────────────────────
    try:
        raw_text = _quick_text_extract(file_path)
        scores = _score_keywords(raw_text)
        best = max(scores, key=scores.get)
        if scores[best] > 0:
            logger.info(f"[Classifier] Keyword scores: {scores} → {best}")
            return best
    except Exception as e:
        logger.warning(f"[Classifier] Quick scan failed: {e}")

    logger.info("[Classifier] Defaulting to 'Other'")
    return "Other"


def _quick_text_extract(file_path: str) -> str:
    """Try to extract a small amount of text quickly for classification."""
    ext = Path(file_path).suffix.lower()

    # For PDFs try pdfplumber first (fast, no GPU)
    if ext == ".pdf":
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                page = pdf.pages[0]
                return (page.extract_text() or "").lower()
        except Exception:
            pass

    # Images: skip OCR here to keep Step 2 instant.
    # (PaddleOCR initialization is expensive; we run it once in Step 6.)
    return ""


def _score_keywords(text: str) -> dict:
    """Score document type based on keyword matches in text."""
    scores = {"Aadhaar": 0, "PAN": 0, "Cheque": 0, "Other": 0}
    for doc_type, kws in KEYWORDS.items():
        for kw in kws:
            if kw in text:
                scores[doc_type] += 1
    return scores


def refine_doc_type_from_ocr(ocr_results: list, current_doc_type: str = "Other") -> str:
    """
    Refine doc type after OCR (cheap; no extra OCR pass).
    This is especially useful for cheques where filename hints are missing.
    """
    if not ocr_results:
        return current_doc_type or "Other"

    text = " ".join(str(r.get("text", "")) for r in ocr_results).lower()

    # Strong cheque signals
    cheque_signals = [
        "rupees",
        "pay",
        "a/c",
        "account",
        "ifsc",
        "micr",
        "bearer",
        "payable at par",
        "authorised signatory",
        "please sign",
    ]
    cheque_hits = sum(1 for s in cheque_signals if s in text)

    # Strong PAN/Aadhaar signals
    aadhaar_hits = sum(1 for s in ("uidai", "aadhaar", "आधार") if s in text)
    pan_hits = sum(1 for s in ("income tax", "permanent account number", "pan") if s in text)

    if cheque_hits >= 2:
        return "Cheque"
    if aadhaar_hits >= 1 and aadhaar_hits >= pan_hits:
        return "Aadhaar"
    if pan_hits >= 2:
        return "PAN"

    return current_doc_type or "Other"


def extract_bank_name_from_ocr(ocr_results: list) -> str:
    """
    Best-effort bank name from OCR text (no image processing).
    """
    if not ocr_results:
        return ""
    lines = [str(r.get("text", "")).strip() for r in ocr_results if str(r.get("text", "")).strip()]
    joined = " | ".join(lines).lower()

    # Common bank name patterns
    candidates = []
    for t in lines:
        tl = t.lower()
        if "bank" in tl:
            candidates.append(t)

    # If we have explicit '...bank...' text, prefer the shortest clean one
    if candidates:
        candidates = sorted(candidates, key=lambda s: (len(s), s))
        return _normalize_bank_name(candidates[0])

    # Otherwise, nothing reliable
    return ""


def _normalize_bank_name(name: str) -> str:
    name = re.sub(r"\\s+", " ", name).strip()
    name = re.sub(r"[^a-zA-Z0-9 &.()\\-]", "", name).strip()
    return name.title()
