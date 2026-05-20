"""
field_detector.py
-----------------
Step 8: Field Detection Layer
Combines:
  - Keyword matching
  - Regex patterns
  - Position-based logic (bounding boxes)

Returns a map of { field_name → [candidate_blocks] }
"""

import re
import logging
from typing import List, Dict

logger = logging.getLogger("field_detector")

# ──────────────────────────────────────────────────────────────────────────────
# FIELD DEFINITIONS per document type
# Each field has:
#   keywords  : list of label strings to look for (case-insensitive)
#   regex     : optional pattern to directly extract value from text
#   position  : optional hint ("top", "bottom", "left", "right", "center")
# ──────────────────────────────────────────────────────────────────────────────

FIELD_SCHEMA = {
    "Aadhaar": {
        "Name":         {"keywords": ["name", "नाम"],             "regex": None},
        "DOB":          {"keywords": ["dob", "date of birth", "जन्म"],  "regex": r"\d{2}/\d{2}/\d{4}"},
        "Gender":       {"keywords": ["male", "female", "पुरुष", "महिला"], "regex": r"\b(male|female)\b"},
        "Aadhaar_No":   {"keywords": ["xxxx", "aadhaar number"],  "regex": r"\d{4}\s\d{4}\s\d{4}|\d{12}"},
        "Address":      {"keywords": ["address", "पता", "s/o", "w/o", "c/o", "house", "village", "dist"], "regex": None},
        "Pincode":      {"keywords": ["pin", "pincode"],          "regex": r"\b\d{6}\b"},
        "Phone":        {"keywords": ["mobile", "phone"],         "regex": r"\b[6-9]\d{9}\b"},
    },
    "PAN": {
        "Name":         {"keywords": ["name", "नाम"],             "regex": None},
        "Father_Name":  {"keywords": ["father", "father's name"],  "regex": None},
        "DOB":          {"keywords": ["date of birth", "dob"],    "regex": r"\d{2}/\d{2}/\d{4}"},
        "PAN_No":       {"keywords": ["permanent account number", "pan"], "regex": r"[A-Z]{5}\d{4}[A-Z]"},
        "Signature":    {"keywords": ["signature"],               "regex": None},
    },
    "Cheque": {
        "Pay_To":       {"keywords": ["pay", "payee"],            "regex": None},
        "Amount_Words": {"keywords": ["rupees", "rs", "only"],    "regex": None},
        "Amount_Digits":{"keywords": ["₹", "rs.", "amount"],      "regex": r"[\d,]+\.?\d{0,2}"},
        "Date":         {"keywords": ["date"],                    "regex": r"\d{2}[-/]\d{2}[-/]\d{2,4}"},
        "Account_No":   {"keywords": ["a/c", "ac no", "account"], "regex": r"\d{9,18}"},
        "IFSC":         {"keywords": ["ifsc"],                    "regex": r"[A-Z]{4}0[A-Z0-9]{6}"},
        "MICR":         {"keywords": ["micr"],                    "regex": r"\d{9}"},
        "Bank_Name":    {"keywords": ["bank", "branch"],          "regex": None},
        "Drawer_Name":  {"keywords": ["authorised signatory", "sign"], "regex": None},
    },
    "Other": {
        "Name":         {"keywords": ["name"],                    "regex": None},
        "Date":         {"keywords": ["date"],                    "regex": r"\d{2}[-/]\d{2}[-/]\d{2,4}"},
        "Phone":        {"keywords": ["phone", "mobile", "tel"],  "regex": r"\b[6-9]\d{9}\b"},
        "Email":        {"keywords": ["email", "e-mail"],         "regex": r"[\w.-]+@[\w.-]+\.\w+"},
        "Amount":       {"keywords": ["amount", "total", "sum"],  "regex": r"[\d,]+\.?\d{0,2}"},
        "Address":      {"keywords": ["address"],                 "regex": None},
    },
}

# Global regexes (always applied regardless of doc type)
GLOBAL_PATTERNS = {
    "Email":  r"[\w.\-]+@[\w.\-]+\.\w{2,6}",
    "Phone":  r"\b[6-9]\d{9}\b",
    "Pincode":r"\b\d{6}\b",
    "IFSC":   r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
    "PAN_No": r"\b[A-Z]{5}\d{4}[A-Z]\b",
}


def detect_fields(structured: List[Dict], doc_type: str) -> Dict[str, List[Dict]]:
    """
    Detect candidate blocks for each field.

    Returns:
        { "Name": [block, ...], "DOB": [block, ...], ... }
    """
    schema = FIELD_SCHEMA.get(doc_type, FIELD_SCHEMA["Other"])
    candidates: Dict[str, List[Dict]] = {field: [] for field in schema}

    for blk in structured:
        text_lower = blk["text"].lower()
        text_raw   = blk["text"]

        # ── Keyword match ────────────────────────────────────────────────────
        for field, cfg in schema.items():
            for kw in cfg["keywords"]:
                if kw in text_lower:
                    candidates[field].append(blk)
                    break   # don't add same block twice per field

        # ── Regex direct match ───────────────────────────────────────────────
        for field, cfg in schema.items():
            pat = cfg.get("regex")
            if pat and re.search(pat, text_raw, re.IGNORECASE):
                if blk not in candidates[field]:
                    candidates[field].append(blk)

    # ── Global pattern scan ──────────────────────────────────────────────────
    for blk in structured:
        for field, pat in GLOBAL_PATTERNS.items():
            if field not in candidates:
                candidates[field] = []
            match = re.search(pat, blk["text"], re.IGNORECASE)
            if match:
                if blk not in candidates[field]:
                    candidates[field].append(blk)

    total = sum(len(v) for v in candidates.values())
    logger.info(f"[FieldDetector] {len(candidates)} fields, {total} candidate blocks")
    return candidates
