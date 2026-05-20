"""
api.py
------
Step 13: API / Logic Layer (Optional)
FastAPI REST API for the OCR pipeline.
Exposes:
  POST /extract   → Upload document, get structured JSON
  GET  /health    → Health check

Run with: uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

import os
import tempfile
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from src.classifier    import classify_document
from src.pdf_processor import convert_pdf_to_images
from src.preprocessor  import preprocess_image
from src.corrector     import correct_image
from src.ocr_engine    import run_ocr
from src.structurer    import structure_text
from src.field_detector import detect_fields
from src.field_mapper  import map_fields
from src.validator     import validate_fields
from src.storage       import save_to_excel, save_to_json
from src.logger        import setup_logger

logger = setup_logger("api")

app = FastAPI(
    title="KYC Document Extraction API",
    description="AI-powered OCR pipeline for Aadhaar, PAN, Cheque, and KYC documents",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "service": "KYC OCR Pipeline"}


@app.post("/extract")
async def extract(
    file: UploadFile = File(...),
    conf_threshold: float = Query(0.6, ge=0.0, le=1.0),
    deskew: bool = Query(True),
    denoise: bool = Query(True),
    output_format: str = Query("json", regex="^(json|excel|both)$"),
):
    """
    Upload a KYC document (PDF/PNG/JPG) and receive structured extracted data.
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in [".pdf", ".png", ".jpg", ".jpeg"]:
        raise HTTPException(400, "Unsupported file type. Use PDF, PNG, or JPG.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Save upload
        input_path = os.path.join(tmp_dir, f"input{ext}")
        content = await file.read()
        with open(input_path, "wb") as f:
            f.write(content)

        logger.info(f"[API] Processing {file.filename} ({len(content)/1024:.1f} KB)")

        try:
            doc_type = classify_document(input_path)
            logger.info(f"[API] Classified as: {doc_type}")

            images = (
                convert_pdf_to_images(input_path, tmp_dir)
                if ext == ".pdf"
                else [input_path]
            )

            all_results = []
            for page_num, img_path in enumerate(images):
                pre_path  = preprocess_image(img_path, tmp_dir, denoise=denoise)
                corr_path = correct_image(pre_path, tmp_dir, deskew=deskew)
                ocr_raw   = run_ocr(corr_path, conf_threshold=conf_threshold)
                structured = structure_text(ocr_raw)
                detected   = detect_fields(structured, doc_type)
                mapped     = map_fields(detected, structured, doc_type)
                validated  = validate_fields(mapped, doc_type)

                all_results.append({
                    "page":     page_num + 1,
                    "doc_type": doc_type,
                    "fields":   validated,
                })

            # Build response
            response_data = {
                "filename":    file.filename,
                "doc_type":    doc_type,
                "total_pages": len(images),
                "results":     all_results,
            }

            # Save files if requested
            output_dir = "/tmp/kyc_outputs"
            os.makedirs(output_dir, exist_ok=True)

            if output_format in ("excel", "both"):
                excel_path = os.path.join(output_dir, "output.xlsx")
                save_to_excel(
                    [{**r["fields"], "_page": r["page"], "_doc_type": r["doc_type"]}
                     for r in all_results],
                    excel_path
                )
                response_data["excel_download"] = "/download/excel"

            if output_format in ("json", "both"):
                json_path = os.path.join(output_dir, "output.json")
                save_to_json(
                    [{**r["fields"], "_page": r["page"], "_doc_type": r["doc_type"]}
                     for r in all_results],
                    json_path
                )

            return JSONResponse(content=response_data)

        except Exception as e:
            logger.error(f"[API] Extraction failed: {e}", exc_info=True)
            raise HTTPException(500, f"Extraction failed: {str(e)}")


@app.get("/download/excel")
def download_excel():
    path = "/tmp/kyc_outputs/output.xlsx"
    if not os.path.exists(path):
        raise HTTPException(404, "No Excel file available. Run /extract first.")
    return FileResponse(path, filename="extracted_data.xlsx")
