"""
ocr_engine.py
-------------
PaddleOCR only. Supports both PaddleOCR 2.x and 3.x (PaddleX pipeline) APIs.

PaddleOCR 3: use lang + enable_mkldnn=False (avoids OneDNN/PIR crashes on Windows).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger("ocr_engine")

_paddle = None
_paddle_major: int | None = None


def get_engine_info() -> dict:
    """
    Human-readable stack for logs / terminal (no model init required).
    """
    try:
        import paddleocr as po

        pocr_ver = str(getattr(po, "__version__", "unknown"))
    except Exception:
        pocr_ver = "unknown"
    try:
        import paddle

        paddle_ver = str(getattr(paddle, "__version__", "unknown"))
    except Exception:
        paddle_ver = "unknown"

    major = _detect_paddleocr_major()
    if major >= 3:
        api = "PaddleOCR 3.x → PaddleX OCR pipeline (detector + recognizer + preprocessors)"
        models = "Default English models (e.g. PP-OCRv5 det/rec stack; exact names depend on paddlex config)"
    else:
        api = "PaddleOCR 2.x → classic ocr() API (PP-OCR detector + recognizer + angle classifier)"
        models = "PP-OCR English models (det/rec; version depends on paddleocr package)"

    return {
        "engine": "PaddleOCR (deep learning: CNN/Transformer-based text detection + sequence recognition)",
        "paddleocr_version": pocr_ver,
        "paddlepaddle_version": paddle_ver,
        "api": api,
        "default_models": models,
    }


def _detect_paddleocr_major() -> int:
    global _paddle_major
    if _paddle_major is not None:
        return _paddle_major
    try:
        import paddleocr as po

        ver = str(getattr(po, "__version__", "2.0.0"))
        _paddle_major = int(ver.split(".")[0]) if ver.split(".")[0].isdigit() else 2
    except Exception:
        _paddle_major = 2
    return _paddle_major


def _get_paddle():
    global _paddle
    if _paddle is not None:
        return _paddle

    # Faster cold start; safe to keep set in-process
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "1")

    from paddleocr import PaddleOCR

    major = _detect_paddleocr_major()
    if major >= 3:
        # 3.x: no use_gpu/show_log/use_angle_cls; optional enable_mkldnn (False fixes Win PIR+OneDNN bug)
        _paddle = PaddleOCR(
            lang="en",
            enable_mkldnn=False,
        )
    else:
        _paddle = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            use_gpu=False,
            show_log=False,
        )
    logger.info(f"[OCR] PaddleOCR {major}.x engine ready")
    return _paddle


def _rec_text_to_str(t) -> str:
    if isinstance(t, tuple):
        return str(t[0]).strip()
    return str(t).strip()


def _paddle_v3_to_parsed(raw: list, conf_threshold: float) -> list:
    """Convert PaddleOCR 3 predict() output to the pipeline's list[.box dict]."""
    parsed: list = []
    for page in raw:
        texts = page.get("rec_texts") or []
        scores = page.get("rec_scores") or []
        polys = page.get("rec_polys") or []
        boxes = page.get("rec_boxes")
        if boxes is not None and hasattr(boxes, "__len__") and len(boxes) == 0:
            boxes = None

        n = len(texts)
        for i in range(n):
            text = _rec_text_to_str(texts[i])
            conf = float(scores[i]) if i < len(scores) else 0.0
            if not text or conf < conf_threshold:
                continue

            if boxes is not None and i < len(boxes):
                b = np.asarray(boxes[i]).ravel()
                x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
            elif i < len(polys):
                poly = np.asarray(polys[i])
                xs = poly[:, 0]
                ys = poly[:, 1]
                x1, y1, x2, y2 = (
                    int(np.min(xs)),
                    int(np.min(ys)),
                    int(np.max(xs)),
                    int(np.max(ys)),
                )
            else:
                continue

            parsed.append(
                {
                    "text": text,
                    "bbox": [x1, y1, x2, y2],
                    "confidence": round(conf, 4),
                }
            )
    return parsed


def quick_plaintext_for_classification(image_path: str) -> str:
    """Keyword classification blob: Paddle only, confidence 0."""
    try:
        chunks = _paddle_ocr(image_path, conf_threshold=0.0)
        return " ".join(c["text"] for c in chunks).lower()
    except Exception as e:
        logger.debug(f"[OCR] Quick classify text skipped: {e}")
        return ""


def run_ocr(image_path: str, conf_threshold: float = 0.6) -> list:
    """
    Run OCR; returns [{"text", "bbox", "confidence"}, ...].
    """
    try:
        return _paddle_ocr(image_path, conf_threshold)
    except Exception as e:
        logger.error(f"[OCR] PaddleOCR failed: {e}", exc_info=True)
        raise RuntimeError(
            "PaddleOCR failed. If you use PaddleOCR 3.x on Windows, ensure "
            "`enable_mkldnn=False` (already set here) and that paddlepaddle matches "
            "paddleocr. Original error is chained below."
        ) from e


def _paddle_ocr(image_path: str, conf_threshold: float) -> list:
    if not image_path or not os.path.isfile(image_path):
        raise FileNotFoundError(f"Invalid image path: {image_path!r}")

    ocr = _get_paddle()
    major = _detect_paddleocr_major()

    if major >= 3:
        raw = ocr.predict(image_path)
        parsed = _paddle_v3_to_parsed(raw, conf_threshold)
    else:
        results = ocr.ocr(image_path, cls=True)
        parsed = []
        if results and results[0]:
            for line in results[0]:
                box, (text, conf) = line
                if conf < conf_threshold:
                    continue
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
                parsed.append(
                    {
                        "text": text.strip(),
                        "bbox": [x1, y1, x2, y2],
                        "confidence": round(float(conf), 4),
                    }
                )

    logger.info(
        f"[OCR] Extracted {len(parsed)} blocks from {Path(image_path).name}"
    )
    return parsed
