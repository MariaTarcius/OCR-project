"""
validator.py
------------
Step 10: Validation Layer
  - Validate date formats
  - Validate phone numbers (Indian mobile)
  - Validate amounts (numeric)
  - Validate PAN format
  - Validate Aadhaar number (12 digits)
  - Validate IFSC code
  - Remove OCR noise (short garbage strings)
  - Normalize values
"""

import re
import logging
from typing import Dict, Optional

logger = logging.getLogger("validator")

DATE_PATTERNS = [
    r"^\d{2}/\d{2}/\d{4}$",
    r"^\d{2}-\d{2}-\d{4}$",
    r"^\d{4}-\d{2}-\d{2}$",
    r"^\d{2}/\d{2}/\d{2}$",
    r"^\d{2}-\d{2}-\d{2}$",
]


def validate_fields(mapped: Dict[str, Dict], doc_type: str) -> Dict[str, Dict]:
    """
    Validate and clean all extracted fields.
    Marks fields as valid/invalid and normalizes values.

    Returns cleaned dict preserving structure.
    """
    validated = {}

    validators = {
        "DOB":          _validate_date,
        "Date":         _validate_date,
        "Phone":        _validate_phone,
        "Amount_Digits":_validate_amount,
        "Amount":       _validate_amount,
        "Aadhaar_No":   _validate_aadhaar,
        "PAN_No":       _validate_pan,
        "IFSC":         _validate_ifsc,
        "Pincode":      _validate_pincode,
        "Email":        _validate_email,
        "MICR":         _validate_micr,
    }

    for field, data in mapped.items():
        if not isinstance(data, dict):
            validated[field] = {"value": str(data), "confidence": 0.5, "valid": True}
            continue

        val = str(data.get("value", "")).strip()
        conf = data.get("confidence", 0.5)

        # Basic noise check
        if _is_noise(val):
            logger.debug(f"[Validator] {field}: '{val}' flagged as noise → skipped")
            continue

        # Type-specific validation
        if field in validators:
            cleaned, ok = validators[field](val)
        else:
            cleaned, ok = _validate_generic(val)

        if ok:
            validated[field] = {
                "value":      cleaned,
                "confidence": conf,
                "valid":      True,
            }
        else:
            # Keep the value but flag as potentially incorrect
            validated[field] = {
                "value":      cleaned or val,
                "confidence": conf * 0.5,   # penalize confidence
                "valid":      False,
                "warning":    f"Format may be incorrect for {field}",
            }
            logger.warning(f"[Validator] {field}: '{val}' failed validation")

    logger.info(f"[Validator] {len(validated)}/{len(mapped)} fields passed validation")
    return validated


# ── Individual Validators ──────────────────────────────────────────────────────

def _validate_date(val: str):
    for pat in DATE_PATTERNS:
        if re.match(pat, val):
            return val, True
    # Try to find date within string
    m = re.search(r"\d{2}[-/]\d{2}[-/]\d{2,4}", val)
    if m:
        return m.group(0), True
    return val, False


def _validate_phone(val: str):
    digits = re.sub(r"\D", "", val)
    if len(digits) == 10 and digits[0] in "6789":
        return digits, True
    if len(digits) == 12 and digits.startswith("91"):
        return digits[2:], True
    return val, False


def _validate_amount(val: str):
    cleaned = re.sub(r"[^\d.]", "", val)
    try:
        float(cleaned)
        return cleaned, True
    except ValueError:
        return val, False


def _validate_aadhaar(val: str):
    digits = re.sub(r"\D", "", val)
    if len(digits) == 12:
        # Format: XXXX XXXX XXXX
        masked = f"XXXX XXXX {digits[8:]}"
        return masked, True
    return val, False


def _validate_pan(val: str):
    cleaned = val.upper().strip()
    if re.match(r"^[A-Z]{5}\d{4}[A-Z]$", cleaned):
        return cleaned, True
    return val, False


def _validate_ifsc(val: str):
    cleaned = val.upper().strip()
    if re.match(r"^[A-Z]{4}0[A-Z0-9]{6}$", cleaned):
        return cleaned, True
    return val, False


def _validate_pincode(val: str):
    digits = re.sub(r"\D", "", val)
    if len(digits) == 6:
        return digits, True
    return val, False


def _validate_email(val: str):
    if re.match(r"^[\w.\-]+@[\w.\-]+\.\w{2,6}$", val.lower()):
        return val.lower(), True
    return val, False


def _validate_micr(val: str):
    digits = re.sub(r"\D", "", val)
    if len(digits) == 9:
        return digits, True
    return val, False


def _validate_generic(val: str):
    """Generic: just clean whitespace."""
    return " ".join(val.split()), True


def _is_noise(val: str) -> bool:
    """Detect OCR garbage strings."""
    if len(val) < 2:
        return True
    # All non-alphanumeric
    if not re.search(r"[a-zA-Z0-9]", val):
        return True
    # Gibberish: too many special chars
    special = len(re.findall(r"[^a-zA-Z0-9\s.,/\-₹@]", val))
    if special / max(len(val), 1) > 0.5:
        return True
    return False
