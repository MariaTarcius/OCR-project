"""
ocr_engine.py  —  Step 6: OCR Engine
PaddleOCR primary · EasyOCR fallback · NO tesseract required.
"""

import logging
from pathlib import Path

logger = logging.getLogger("ocr_engine")

_paddle = None
_easy   = None


def run_ocr(image_path: str, conf_threshold: float = 0.5) -> list:
    """
    Run OCR. Returns list of:
      { "text": str, "bbox": [x1,y1,x2,y2], "confidence": float }
    """
    try:
        return _paddle_ocr(image_path, conf_threshold)
    except Exception as e:
        logger.warning(f"[OCR] PaddleOCR failed: {e} — trying EasyOCR")
    try:
        return _easy_ocr(image_path, conf_threshold)
    except Exception as e2:
        logger.error(f"[OCR] EasyOCR also failed: {e2}")
        raise RuntimeError(
            "No OCR engine available.\n"
            "Install PaddleOCR:  pip install paddlepaddle paddleocr\n"
            "  OR EasyOCR:       pip install easyocr\n"
            "Tesseract is NOT required."
        )


# ── PaddleOCR ─────────────────────────────────────────────────────────────────
def _get_paddle():
    global _paddle
    if _paddle is None:
        from paddleocr import PaddleOCR
        _paddle = PaddleOCR(use_angle_cls=True, lang="en",
                            use_gpu=False, show_log=False)
    return _paddle


def _paddle_ocr(image_path: str, conf_threshold: float) -> list:
    ocr     = _get_paddle()
    results = ocr.ocr(image_path, cls=True)
    parsed  = []
    if results and results[0]:
        for line in results[0]:
            box, (text, conf) = line
            if conf < conf_threshold:
                continue
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            parsed.append({
                "text": text.strip(),
                "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                "confidence": round(float(conf), 4),
            })
    logger.info(f"[OCR-Paddle] {len(parsed)} blocks — {Path(image_path).name}")
    return parsed


# ── EasyOCR fallback ──────────────────────────────────────────────────────────
def _get_easy():
    global _easy
    if _easy is None:
        import easyocr
        _easy = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _easy


def _easy_ocr(image_path: str, conf_threshold: float) -> list:
    reader  = _get_easy()
    results = reader.readtext(image_path)
    parsed  = []
    for (box, text, conf) in results:
        if conf < conf_threshold:
            continue
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        parsed.append({
            "text": text.strip(),
            "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
            "confidence": round(float(conf), 4),
        })
    logger.info(f"[OCR-Easy] {len(parsed)} blocks — {Path(image_path).name}")
    return parsed
