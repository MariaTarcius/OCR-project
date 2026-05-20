"""
universal_fields.py
-------------------
Create a consistent set of "important fields" across all document types.

We keep your existing doc-specific fields (Aadhaar_No, PAN_No, Pay_To, etc.)
but also add universal aliases so Excel always has the same core columns.
"""

from __future__ import annotations

import re
from typing import Dict, Optional


def _get_val(d: Dict, key: str) -> Optional[dict]:
    v = d.get(key)
    return v if isinstance(v, dict) else None


def _as_field(value: str, confidence: float = 0.6, valid: bool = True) -> Dict:
    return {"value": value, "confidence": confidence, "valid": valid}


def _first_present(validated: Dict, *keys: str) -> Optional[dict]:
    for k in keys:
        v = _get_val(validated, k)
        if v and str(v.get("value", "")).strip():
            return v
    return None


def add_universal_fields(validated: Dict, doc_type: str) -> Dict:
    """
    Mutates and returns validated dict by adding universal keys:
    Name, DOB, Address, Phone, Email, ID_Number, ID_Type, Amount, Date, Bank_Name,
    Account_No, IFSC, MICR, Signature_Info
    """
    # ── Name ────────────────────────────────────────────────────────────────
    if "Name" not in validated:
        v = _first_present(validated, "Pay_To", "Drawer_Name")
        if v:
            validated["Name"] = {"value": v.get("value", ""), "confidence": v.get("confidence", 0.6), "valid": True}

    # ── DOB / Date ──────────────────────────────────────────────────────────
    if "DOB" not in validated:
        v = _first_present(validated, "DOB")
        if v:
            validated["DOB"] = v
    if "Date" not in validated:
        v = _first_present(validated, "Date")
        if v:
            validated["Date"] = v

    # ── Contact ─────────────────────────────────────────────────────────────
    if "Phone" not in validated:
        v = _first_present(validated, "Phone")
        if v:
            validated["Phone"] = v
    if "Email" not in validated:
        v = _first_present(validated, "Email")
        if v:
            validated["Email"] = v

    # ── Address ─────────────────────────────────────────────────────────────
    if "Address" not in validated:
        v = _first_present(validated, "Address")
        if v:
            validated["Address"] = v

    # ── Amount ──────────────────────────────────────────────────────────────
    if "Amount" not in validated:
        v = _first_present(validated, "Amount_Digits", "Amount")
        if v:
            validated["Amount"] = {"value": v.get("value", ""), "confidence": v.get("confidence", 0.6), "valid": True}

    # ── Bank details ────────────────────────────────────────────────────────
    for k in ("Bank_Name", "Account_No", "IFSC", "MICR"):
        if k not in validated:
            v = _first_present(validated, k)
            if v:
                validated[k] = v

    # ── ID fields ───────────────────────────────────────────────────────────
    if "ID_Number" not in validated:
        if (v := _first_present(validated, "Aadhaar_No")):
            validated["ID_Number"] = {"value": v.get("value", ""), "confidence": v.get("confidence", 0.7), "valid": v.get("valid", True)}
            validated["ID_Type"] = _as_field("Aadhaar", 0.9, True)
        elif (v := _first_present(validated, "PAN_No")):
            validated["ID_Number"] = {"value": v.get("value", ""), "confidence": v.get("confidence", 0.7), "valid": v.get("valid", True)}
            validated["ID_Type"] = _as_field("PAN", 0.9, True)
        elif (v := _first_present(validated, "Account_No")):
            validated["ID_Number"] = {"value": v.get("value", ""), "confidence": v.get("confidence", 0.6), "valid": True}
            validated["ID_Type"] = _as_field("Account", 0.7, True)

    # ── Signature info ──────────────────────────────────────────────────────
    if "Signature_Info" not in validated:
        full = ""
        if isinstance(validated.get("OCR_Full_Text"), dict):
            full = str(validated["OCR_Full_Text"].get("value", "")).lower()
        sig_present = any(k in full for k in ["please sign", "authorised signatory", "signature", "sign above"])
        validated["Signature_Info"] = _as_field("Signature area detected" if sig_present else "", 0.6 if sig_present else 0.4, True)

    # ── Pincode normalize ───────────────────────────────────────────────────
    if "Pincode" not in validated and isinstance(validated.get("OCR_Full_Text"), dict):
        txt = str(validated["OCR_Full_Text"].get("value", ""))
        m = re.search(r"\b\d{6}\b", txt)
        if m:
            validated["Pincode"] = _as_field(m.group(0), 0.7, True)

    return validated

