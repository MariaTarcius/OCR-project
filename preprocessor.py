"""
preprocessor.py
---------------
Step 4: Image Preprocessing (OpenCV)
  - Grayscale conversion
  - Noise removal (bilateral + 
  median filter)
  - Adaptive thresholding
  - Contrast enhancement (CLAHE)
"""

import os
import cv2
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger("preprocessor")


def preprocess_image(
    image_path: str,
    output_dir: str,
    denoise: bool = True,
    threshold: bool = True,
    enhance_contrast: bool = True,
) -> str:
    """
    Apply preprocessing pipeline to an image.

    Returns:
        Path to the preprocessed image.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    logger.info(f"[Preprocessor] Processing {image_path} — shape {img.shape}")

    # ── 1. Grayscale ─────────────────────────────────────────────────────────
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    logger.debug("[Preprocessor] Grayscale done")

    # ── 2. Noise removal ─────────────────────────────────────────────────────
    if denoise:
        # Bilateral filter preserves edges while removing noise
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        # Median blur for salt-and-pepper noise
        gray = cv2.medianBlur(gray, 3)
        logger.debug("[Preprocessor] Denoise done")

    # ── 3. Contrast Enhancement (CLAHE) ──────────────────────────────────────
    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        logger.debug("[Preprocessor] CLAHE contrast enhancement done")

    # ── 4. Adaptive Thresholding ─────────────────────────────────────────────
    if threshold:
        gray = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=10,
        )
        logger.debug("[Preprocessor] Adaptive thresholding done")

    # ── Save ──────────────────────────────────────────────────────────────────
    stem = Path(image_path).stem
    out_path = os.path.join(output_dir, f"{stem}_preprocessed.png")
    cv2.imwrite(out_path, gray)
    logger.info(f"[Preprocessor] Saved → {out_path}")
    return out_path
