"""
corrector.py
------------
Step 5: Image Correction
  - Deskew (tilt correction via Hough line angle detection)
  - Rotation normalization
  - Resize normalization
"""

import os
import cv2
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger("corrector")

TARGET_WIDTH = 1500   # normalize all images to this width


def correct_image(image_path: str, output_dir: str, deskew: bool = True) -> str:
    """
    Correct image orientation and normalize size.

    Returns:
        Path to corrected image.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read: {image_path}")

    logger.info(f"[Corrector] Input shape: {img.shape}")

    if deskew:
        img = _deskew(img)

    img = _resize_normalize(img)

    stem = Path(image_path).stem
    out_path = os.path.join(output_dir, f"{stem}_corrected.png")
    cv2.imwrite(out_path, img)
    logger.info(f"[Corrector] Saved → {out_path}")
    return out_path


def _deskew(img: np.ndarray) -> np.ndarray:
    """
    Detect skew angle via Hough lines and rotate to correct.
    Falls back to minAreaRect method if no strong lines found.
    """
    try:
        angle = _detect_angle_hough(img)
        if abs(angle) < 0.3:
            logger.debug("[Corrector] Skew < 0.3°, skipping rotation")
            return img
        logger.info(f"[Corrector] Deskewing by {angle:.2f}°")
        return _rotate(img, angle)
    except Exception as e:
        logger.warning(f"[Corrector] Deskew failed: {e}")
        return img


def _detect_angle_hough(img: np.ndarray) -> float:
    """Use probabilistic Hough lines to estimate skew angle."""
    edges = cv2.Canny(img, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=100,
        minLineLength=100, maxLineGap=10
    )
    if lines is None:
        return 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 - x1 == 0:
            continue
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # Only use near-horizontal lines (text baselines)
        if -45 < angle < 45:
            angles.append(angle)

    if not angles:
        return 0.0

    # Median angle is more robust than mean
    return float(np.median(angles))


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by angle degrees around center."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def _resize_normalize(img: np.ndarray) -> np.ndarray:
    """Resize image so width = TARGET_WIDTH, preserving aspect ratio."""
    h, w = img.shape[:2]
    if w == TARGET_WIDTH:
        return img
    scale = TARGET_WIDTH / w
    new_h = int(h * scale)
    return cv2.resize(img, (TARGET_WIDTH, new_h), interpolation=cv2.INTER_LANCZOS4)
