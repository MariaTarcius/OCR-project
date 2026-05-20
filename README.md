# 🔍 KYC Document OCR Extraction Pipeline

> AI-powered, end-to-end pipeline for extracting structured data from Aadhaar, PAN Card, Bank Cheques, and generic KYC documents.

---

## 🗂️ Project Structure

```
ocr_kyc_pipeline/
├── app.py                      # Streamlit UI (Step 14)
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── classifier.py           # Step 2  — Document type detection
    ├── pdf_processor.py        # Step 3  — PDF → Image conversion
    ├── preprocessor.py         # Step 4  — OpenCV preprocessing
    ├── corrector.py            # Step 5  — Deskew + rotation fix
    ├── ocr_engine.py           # Step 6  — PaddleOCR + Tesseract fallback
    ├── structurer.py           # Step 7  — Bounding box text sorting
    ├── field_detector.py       # Step 8  — Keyword + Regex + Position detection
    ├── field_mapper.py         # Step 9  — Smart nearest-text mapping
    ├── validator.py            # Step 10 — Format validation + noise removal
    ├── storage.py              # Step 12 — Excel + JSON output
    ├── api.py                  # Step 13 — FastAPI REST endpoint (optional)
    └── logger.py               # Step 15 — Structured logging
```

---

## ⚡ Quick Start

### 1. System Dependencies

```bash
# Ubuntu / Debian
sudo apt update
sudo apt install -y tesseract-ocr poppler-utils libgl1

# macOS
brew install tesseract poppler
```

### 2. Python Environment

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run Streamlit App

```bash
streamlit run app.py
```
Open → http://localhost:8501

### 4. Run FastAPI (Optional)

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```
Docs → http://localhost:8000/docs

---

## 📊 Full Pipeline (15 Steps)

| Step | Module | Description |
|------|--------|-------------|
| 1 | `app.py` | Upload Layer (PDF / PNG / JPG) |
| 2 | `classifier.py` | Auto-detect: Aadhaar / PAN / Cheque / Other |
| 3 | `pdf_processor.py` | PDF → multi-page PNG (pdf2image + poppler) |
| 4 | `preprocessor.py` | Grayscale → Denoise → CLAHE → Adaptive Threshold |
| 5 | `corrector.py` | Hough-line deskew + resize normalization |
| 6 | `ocr_engine.py` | PaddleOCR (text + bbox + confidence), Tesseract fallback |
| 7 | `structurer.py` | Sort by bounding box → row/column grouping |
| 8 | `field_detector.py` | Keyword match + Regex + Position-based detection |
| 9 | `field_mapper.py` | Nearest-text extraction, distance-based mapping |
| 10 | `validator.py` | Format validation, noise removal, confidence scoring |
| 11 | `app.py` | Structured dict creation |
| 12 | `storage.py` | Excel (formatted) + JSON export |
| 13 | `api.py` | FastAPI REST endpoint |
| 14 | `app.py` | Streamlit UI with live progress |
| 15 | `logger.py` | Colored console + dated log files |

---

## 🗃️ Public Datasets

Use these open datasets to test and train the pipeline:

### 🪪 Aadhaar / Indian ID Documents
| Dataset | Link | Notes |
|---------|------|-------|
| MIDV-500 (ID cards) | https://arxiv.org/abs/1807.05786 | 500 ID card video clips, includes synthetic Indian IDs |
| MIDV-2020 | https://link.springer.com/article/10.1134/S1054661821010120 | Extended version with more document types |
| Synthetic Aadhaar (Kaggle) | https://www.kaggle.com/datasets/gauravduttakiit/aadhaar-card-dataset | ~500 synthetic Aadhaar images |
| Indian ID OCR (Roboflow) | https://universe.roboflow.com/idcard/indian-id-card | Annotated Indian ID cards |

### 💳 PAN Card
| Dataset | Link | Notes |
|---------|------|-------|
| PAN Card Dataset (Kaggle) | https://www.kaggle.com/datasets/sriharivishnu/pan-card-dataset | Real + synthetic PAN images |
| Indian Document OCR | https://www.kaggle.com/datasets/mehaksingal/illegible-handwritten-datasets-for-ocr | Handwritten + printed mixed |

### 🏦 Bank Cheques
| Dataset | Link | Notes |
|---------|------|-------|
| CEDAR Cheque Database | https://cedar.buffalo.edu/NIJ/data/ | 2700+ real bank cheques (US) |
| ICDAR 2003 Cheque | http://www.iapr-tc11.org/mediawiki/index.php/ICDAR_2003_Robust_Reading | Classic OCR cheque benchmark |
| Cheque OCR (Kaggle) | https://www.kaggle.com/datasets/felicepollano/bank-check-dataset | Segmented cheque field images |
| Indian Bank Cheque (GitHub) | https://github.com/lathika-sunder/cheque-ocr | Indian cheque samples + scripts |

### 📄 General OCR / KYC Documents
| Dataset | Link | Notes |
|---------|------|-------|
| FUNSD (Form Understanding) | https://guillaumejaume.github.io/FUNSD/ | 199 annotated scanned forms |
| CORD (Receipt OCR) | https://github.com/clovaai/cord | 11,000 receipt images with structured labels |
| SROIE (Invoice OCR) | https://rrc.cvc.uab.es/?ch=13 | ICDAR 2019 receipts benchmark |
| DocVQA | https://www.docvqa.org/ | 50,000 QA pairs on document images |
| PubLayNet | https://github.com/ibm-aur-nlp/PubLayNet | 360K document page layout annotations |
| IIIT-ILST (Indian scripts) | http://cvit.iiit.ac.in/research/projects/cvit-projects/iiit-ilst | Hindi/Telugu/Kannada scene text |

### 🧪 Synthetic Data Generation
If you need more Indian KYC data, generate synthetic samples:
- **Faker (Python)** — https://faker.readthedocs.io/en/master/locales/en_IN.html
- **SD-card-generator** — https://github.com/AbhishekSinhaCoder/Indian-ID-Card-Generator
- **Augmentor** — https://augmentor.readthedocs.io/ (image augmentation pipeline)

---

## 🧪 Testing with Sample Data

```python
# Quick test without Streamlit
from src.classifier    import classify_document
from src.preprocessor  import preprocess_image
from src.corrector     import correct_image
from src.ocr_engine    import run_ocr
from src.structurer    import structure_text
from src.field_detector import detect_fields
from src.field_mapper  import map_fields
from src.validator     import validate_fields

img = "sample_aadhaar.jpg"
doc_type  = classify_document(img)
pre       = preprocess_image(img, "/tmp", denoise=True)
corr      = correct_image(pre, "/tmp")
ocr       = run_ocr(corr, conf_threshold=0.6)
structured = structure_text(ocr)
detected  = detect_fields(structured, doc_type)
mapped    = map_fields(detected, structured, doc_type)
result    = validate_fields(mapped, doc_type)

print(result)
```

---

## 🌐 API Usage

```bash
# Extract fields from a document
curl -X POST "http://localhost:8000/extract" \
  -F "file=@aadhaar.jpg" \
  -F "conf_threshold=0.6" \
  -F "output_format=json"

# Download Excel
curl "http://localhost:8000/download/excel" -o output.xlsx
```

---

## ⚙️ Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `conf_threshold` | 0.6 | Minimum OCR confidence (0.0–1.0) |
| `deskew` | True | Enable tilt/skew correction |
| `denoise` | True | Enable bilateral + median noise removal |
| `save_json` | True | Also export JSON alongside Excel |

---

## 🔧 Troubleshooting

| Issue | Fix |
|-------|-----|
| `paddleocr` install fails | Use `pip install paddlepaddle` first, then `pip install paddleocr` |
| `poppler` not found | `sudo apt install poppler-utils` or `brew install poppler` |
| `tesseract` not found | `sudo apt install tesseract-ocr` |
| Low accuracy | Increase DPI in `pdf_processor.py`, try `deskew=True` |
| Missing fields | Lower `conf_threshold` to 0.4 |

---

## 📄 License

MIT — free for research and commercial use.
