"""
Step 3: PDF Processing
Converts PDF pages to images using PyMuPDF (fitz) — no poppler dependency needed.
"""

import io
import logging
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def pdf_to_images(pdf_path: str, dpi: int = 200) -> List[np.ndarray]:
    """
    Convert each page of a PDF to a numpy image array.
    Uses PyMuPDF (fitz) — faster and no poppler needed.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("Install PyMuPDF: pip install pymupdf")

    images = []
    doc = fitz.open(pdf_path)
    zoom = dpi / 72  # default PDF resolution is 72 DPI
    mat = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        images.append(np.array(pil_img))
        logger.debug(f"Converted PDF page {page_num + 1}")

    doc.close()
    logger.info(f"Converted {len(images)} pages from {pdf_path}")
    return images


def load_image(image_path: str) -> np.ndarray:
    """Load an image file as numpy array (RGB)."""
    pil_img = Image.open(image_path).convert("RGB")
    return np.array(pil_img)
