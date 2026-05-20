"""
Evaluate PaddleOCR text extraction against ground-truth text (CER / WER).

This is not a separate "ML model" — accuracy here means: predicted text vs human-labeled text.

Usage
-----
Single image + one ground-truth file (path in terminal, not pasted image bytes):

  python ocr_eval.py image.png ground_truth.txt

PDF (all pages OCR'd; one ground-truth file for the whole document):

  python ocr_eval.py document.pdf ground_truth.txt

Multi-page PDF with per-page ground truth: put this in ground_truth.txt:

  line1 page1
  ---PAGE---
  line1 page2

Overall accuracy on many files (standard ML evaluation = average over a dataset):

  python ocr_eval.py --batch path/to/folder/

Folder layout: for each `photo.png` (or `.jpg`, `.pdf`) there must be `photo.txt`
with the expected text (same base name).

Examples
--------
  cd "c:\\Users\\nives\\Desktop\\OCR project"
  python ocr_eval.py sample.png sample.txt
  python ocr_eval.py report.pdf report_gt.txt
  python ocr_eval.py --batch .\\eval_dataset\\
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

from ocr_engine import run_ocr, get_engine_info
from ocr_metrics import (
    character_error_rate,
    evaluate_ocr_vs_ground_truth,
    print_session_report,
    word_error_rate,
)


PAGE_SEP = "---PAGE---"


def _ocr_text_from_blocks(ocr_all: list) -> str:
    parts = [str(r.get("text", "")).strip() for r in ocr_all if str(r.get("text", "")).strip()]
    return " ".join(parts)


def _pdf_to_page_image_paths(pdf_path: str) -> Tuple[List[str], str]:
    """Render PDF pages to temp PNG paths. Returns (paths, temp_dir)."""
    from pdf_processor import pdf_to_images

    import cv2

    arrays = pdf_to_images(pdf_path)
    tmp = tempfile.mkdtemp(prefix="ocr_eval_pdf_")
    paths: List[str] = []
    for i, arr in enumerate(arrays):
        if arr.ndim == 2:
            out = arr
        else:
            out = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        p = str(Path(tmp) / f"page_{i + 1}.png")
        cv2.imwrite(p, out)
        paths.append(p)
    return paths, tmp


def _load_gt(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def evaluate_one_file(doc_path: str, gt_path: str) -> Tuple[float, float, dict]:
    """
    Returns (cer, wer, meta) for one image or PDF.
    If gt contains ---PAGE---, compares per page and averages CER/WER.
    """
    doc_path = str(Path(doc_path).resolve())
    gt_raw = _load_gt(gt_path)
    gt_pages = [s.strip() for s in gt_raw.split(PAGE_SEP) if s.strip()]
    use_pages = len(gt_pages) > 1

    ext = Path(doc_path).suffix.lower()
    meta: dict = {"file": doc_path, "pages": 1}

    if ext == ".pdf":
        page_paths, tmpdir = _pdf_to_page_image_paths(doc_path)
        try:
            page_preds: List[str] = []
            ocr_all_first = []
            for p in page_paths:
                ocr = run_ocr(p, conf_threshold=0.0)
                page_preds.append(_ocr_text_from_blocks(ocr))
                if not ocr_all_first:
                    ocr_all_first = ocr
            meta["pages"] = len(page_paths)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        if use_pages:
            if len(gt_pages) != len(page_preds):
                print(
                    f"Warning: GT has {len(gt_pages)} pages after {PAGE_SEP}, "
                    f"but PDF has {len(page_preds)} pages. Using full-string compare.",
                    file=sys.stderr,
                )
                use_pages = False

        if use_pages:
            cers, wers = [], []
            for pred, truth in zip(page_preds, gt_pages):
                pred_n = " ".join(pred.split())
                truth_n = " ".join(truth.split())
                cers.append(character_error_rate(pred_n, truth_n))
                wers.append(word_error_rate(pred_n, truth_n))
            cer = sum(cers) / max(len(cers), 1)
            wer = sum(wers) / max(len(wers), 1)
            meta["per_page_cer"] = cers
            print_session_report(get_engine_info(), ocr_all_first, conf_threshold=0.0)
            return cer, wer, meta

        predicted = " ".join(page_preds)
        ocr_all = ocr_all_first
    else:
        ocr_all = run_ocr(doc_path, conf_threshold=0.0)
        predicted = _ocr_text_from_blocks(ocr_all)

    if use_pages and len(gt_pages) == 1:
        use_pages = False

    if not use_pages:
        cer, wer = evaluate_ocr_vs_ground_truth(predicted, gt_path)
    else:
        # single-page doc but GT had PAGE_SEP accidentally — use first chunk
        cer = character_error_rate(
            " ".join(predicted.split()),
            " ".join(gt_pages[0].split()),
        )
        wer = word_error_rate(
            " ".join(predicted.split()),
            " ".join(gt_pages[0].split()),
        )

    print_session_report(get_engine_info(), ocr_all, conf_threshold=0.0)
    return cer, wer, meta


def run_batch(folder: Path) -> None:
    """Mean CER/WER over all *.{png,jpg,jpeg,pdf} that have a matching .txt."""
    exts = {".png", ".jpg", ".jpeg", ".pdf"}
    pairs: List[Tuple[Path, Path]] = []
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        gt = p.with_suffix(".txt")
        if gt.exists():
            pairs.append((p, gt))

    if not pairs:
        print(f"No pairs found in {folder}. Need: image.pdf + image.txt (same name).")
        sys.exit(1)

    print(get_engine_info())
    print("=" * 72)
    print(f"Batch evaluation: {len(pairs)} document(s)\n")

    cers, wers = [], []
    for doc, gt in pairs:
        # Avoid double print_session_report noise: evaluate without inner print
        doc_s, gt_s = str(doc), str(gt)
        gt_raw = _load_gt(gt_s)
        ext = Path(doc_s).suffix.lower()

        if ext == ".pdf":
            page_paths, tmpdir = _pdf_to_page_image_paths(doc_s)
            try:
                preds = []
                for pp in page_paths:
                    ocr = run_ocr(pp, 0.0)
                    preds.append(_ocr_text_from_blocks(ocr))
                predicted = " ".join(preds)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
        else:
            ocr = run_ocr(doc_s, 0.0)
            predicted = _ocr_text_from_blocks(ocr)

        gt_pages = [s.strip() for s in gt_raw.split(PAGE_SEP) if s.strip()]
        if len(gt_pages) > 1 and ext == ".pdf":
            # per-page batch: split predicted by pages already merged — approximate: single gt file multi-page as one blob
            truth = " ".join(gt_pages)
        else:
            truth = gt_raw.strip()
        truth = " ".join(truth.split())
        predicted = " ".join(predicted.split())

        cer = character_error_rate(predicted, truth)
        wer = word_error_rate(predicted, truth)
        cers.append(cer)
        wers.append(wer)
        print(f"  {doc.name}: CER={cer:.4f}  WER={wer:.4f}")

    print("-" * 72)
    print(f"Mean CER (dataset): {sum(cers)/len(cers):.4f}")
    print(f"Mean WER (dataset): {sum(wers)/len(wers):.4f}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR accuracy vs ground truth (CER/WER)")
    parser.add_argument(
        "document",
        nargs="?",
        help="Image (.png/.jpg) or PDF path",
    )
    parser.add_argument(
        "ground_truth",
        nargs="?",
        help="Ground-truth .txt (expected transcription)",
    )
    parser.add_argument(
        "--batch",
        type=str,
        metavar="FOLDER",
        help="Folder with paired files: name.png + name.txt (or .pdf + .txt)",
    )
    args = parser.parse_args()

    if args.batch:
        run_batch(Path(args.batch).resolve())
        return

    if not args.document or not args.ground_truth:
        parser.print_help()
        sys.exit(1)

    cer, wer, _meta = evaluate_one_file(args.document, args.ground_truth)
    print("Ground-truth evaluation (lower is better):")
    print(f"  CER (character error rate): {cer:.4f}")
    print(f"  WER (word error rate):      {wer:.4f}")


if __name__ == "__main__":
    main()
