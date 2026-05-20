"""
ocr_metrics.py
--------------
- Proxy stats: split OCR blocks by confidence (rough printed vs handwriting *signal*).
- Real metrics: CER / WER when you have ground-truth text (evaluate_ocr_vs_ground_truth).

True "accuracy" always needs human-labeled ground truth for that document type.
"""

from __future__ import annotations

import re
from typing import List, Dict, Tuple, Optional


def character_error_rate(pred: str, truth: str) -> float:
    """Levenshtein CER: edit distance / len(truth). Truth empty -> 1.0 if pred else 0.0."""
    p = (pred or "").strip()
    t = (truth or "").strip()
    if not t:
        return 1.0 if p else 0.0
    d = _levenshtein(p, t)
    return d / max(len(t), 1)


def word_error_rate(pred: str, truth: str) -> float:
    """Word-level error rate ≈ edit distance on word lists / len(reference words)."""
    pw = (pred or "").lower().split()
    tw = (truth or "").lower().split()
    if not tw:
        return 1.0 if pw else 0.0
    d = _levenshtein_words(pw, tw)
    return d / max(len(tw), 1)


def _levenshtein_words(a: List[str], b: List[str]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def _levenshtein(a: str, b: str) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def evaluate_ocr_vs_ground_truth(predicted_text: str, ground_truth_path: str) -> Tuple[float, float]:
    with open(ground_truth_path, encoding="utf-8") as f:
        truth = f.read()
    pred = re.sub(r"\s+", " ", (predicted_text or "").strip())
    truth_norm = re.sub(r"\s+", " ", truth.strip())
    cer = character_error_rate(pred, truth_norm)
    wer = word_error_rate(pred, truth_norm)
    return cer, wer


def confidence_split_stats(ocr_blocks: List[Dict]) -> Tuple[dict, dict]:
    """
    Heuristic only: high-confidence lines often correlate with printed text;
    low-confidence with hard cases (often handwriting). Not a classifier.
    """
    hi = [b for b in ocr_blocks if float(b.get("confidence", 0)) >= 0.85]
    lo = [b for b in ocr_blocks if float(b.get("confidence", 0)) < 0.85]

    def _mean(xs: List[Dict]) -> float:
        if not xs:
            return 0.0
        return sum(float(x.get("confidence", 0)) for x in xs) / len(xs)

    printed_proxy = {
        "label": "printed_like (conf>=0.85)",
        "count": len(hi),
        "mean_confidence": round(_mean(hi), 4),
    }
    hw_proxy = {
        "label": "handwriting_like (conf<0.85)",
        "count": len(lo),
        "mean_confidence": round(_mean(lo), 4),
    }
    return printed_proxy, hw_proxy


def print_session_report(engine_info: Dict, ocr_all: List[Dict], conf_threshold: float) -> None:
    """Print to the terminal (visible when you run `streamlit run` from a console)."""
    print("\n" + "=" * 72)
    print("OCR ENGINE (this project)")
    print("=" * 72)
    for k, v in engine_info.items():
        print(f"  {k}: {v}")
    print("-" * 72)
    print(
        "Note: PaddleOCR is a deep-learning OCR stack (detection + recognition).\n"
        "  It is not a classical ML model like scikit-learn RandomForest.\n"
        "  True printed vs handwritten *accuracy* needs labeled ground-truth text.\n"
        "  Below: proxy split by line confidence (not semantic printed/HW labels)."
    )
    print("-" * 72)
    if not ocr_all:
        print("  No OCR blocks.")
        print("=" * 72 + "\n")
        return
    p, h = confidence_split_stats(ocr_all)
    overall = sum(float(b.get("confidence", 0)) for b in ocr_all) / len(ocr_all)
    print(f"  Blocks total: {len(ocr_all)}")
    print(f"  Mean confidence (all lines): {overall:.4f}")
    print(f"  UI threshold (filter): {conf_threshold}")
    print(f"  {p['label']}: count={p['count']}  mean_conf={p['mean_confidence']}")
    print(f"  {h['label']}: count={h['count']}  mean_conf={h['mean_confidence']}")
    print("=" * 72 + "\n")
