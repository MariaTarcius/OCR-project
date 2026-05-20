import streamlit as st
import pandas as pd
import json, os, cv2, numpy as np, time, shutil, gc, atexit
from pathlib import Path
from PIL import Image, ImageDraw
import tempfile, io, re

from classifier     import classify_document, refine_doc_type_from_ocr, extract_bank_name_from_ocr
from pdf_processor  import pdf_to_images
from preprocessor   import preprocess_image
from corrector      import correct_image
from ocr_engine     import run_ocr, get_engine_info
from ocr_metrics    import print_session_report
from structurer     import structure_text
from field_detector import detect_fields
from field_mapper   import map_fields
from validator      import validate_fields
from storage        import save_to_excel, save_to_json
from logger         import setup_logger

logger = setup_logger("app")

# ════════════════════════════════════════════════════════════════════════════════
#  WINDOWS-SAFE TEMP MANAGEMENT
#  ── WHY: "with tempfile.TemporaryDirectory()" fails on Windows (WinError 32)
#     because OpenCV / PIL hold file handles open when Python tries to delete
#     the folder at the end of the "with" block.
#  ── FIX: Use a fixed named folder. Manually release ALL handles first
#     (cv2.destroyAllWindows + gc.collect + sleep), THEN delete the folder.
# ════════════════════════════════════════════════════════════════════════════════
_TMP_ROOT = os.path.join(tempfile.gettempdir(), "kyc_ocr_win_safe")


def _make_tmp() -> str:
    """Wipe any leftover temp files, return a fresh empty folder path."""
    _force_cleanup()
    os.makedirs(_TMP_ROOT, exist_ok=True)
    return _TMP_ROOT


def _force_cleanup():
    """Release all OpenCV/PIL handles, then delete the temp folder."""
    try:
        cv2.destroyAllWindows()   # step 1: release OpenCV handles
    except Exception:
        pass
    gc.collect()                  # step 2: free PIL handles via GC
    if not os.path.exists(_TMP_ROOT):
        return
    # step 3–4: Windows may keep files locked briefly (PaddleOCR, Defender, etc.)
    for attempt in range(6):
        time.sleep(0.12 * (attempt + 1))
        try:
            shutil.rmtree(_TMP_ROOT)
            return
        except OSError:
            if attempt == 5:
                shutil.rmtree(_TMP_ROOT, ignore_errors=True)


atexit.register(_force_cleanup)   # auto-clean when process exits


def _pil_load(path: str) -> Image.Image:
    """
    Load image fully into RAM and CLOSE the file handle immediately.
    PIL.Image.open() keeps the file open by default — calling .load() + .copy()
    decodes all pixels and detaches the object from the file on disk.
    This is essential on Windows to avoid WinError 32.
    """
    with open(path, "rb") as fh:
        img = Image.open(fh)
        img.load()       # decode all pixel data into RAM
    return img.copy()    # return a handle-free in-memory copy


def _cv2_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert a NumPy/cv2 array to PIL without keeping any file handles."""
    if arr is None:
        return Image.new("RGB", (100, 100))
    if len(arr.shape) == 2:
        return Image.fromarray(arr)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


# ════════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ════════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="KYC Vision Pipeline",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════════════════════
#  CSS
# ════════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Outfit:wght@300;500;700;900&display=swap');

html,body,[class*="css"]{font-family:'Outfit',sans-serif;}
.stApp{background:#060b14;color:#e2e8f0;}

.hero{padding:1.6rem 0 0.4rem;border-bottom:1px solid #1e293b;margin-bottom:1.6rem;}
.hero h1{font-size:2.6rem;font-weight:900;letter-spacing:-1px;
  background:linear-gradient(100deg,#22d3ee,#818cf8,#f472b6);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0;}
.hero p{color:#64748b;font-family:'JetBrains Mono',monospace;font-size:.78rem;margin:.3rem 0 0;}

.step-banner{display:flex;align-items:center;gap:.7rem;
  background:linear-gradient(90deg,#0f172a,#1e293b);
  border:1px solid #334155;border-left:3px solid #22d3ee;
  border-radius:8px;padding:.65rem 1rem;margin:1rem 0 .5rem;}
.step-num{font-family:'JetBrains Mono',monospace;font-size:.7rem;color:#22d3ee;
  background:#0f172a;border:1px solid #22d3ee;border-radius:4px;
  padding:2px 7px;white-space:nowrap;}
.step-title{font-weight:700;font-size:1rem;color:#f1f5f9;}
.step-desc{font-size:.78rem;color:#94a3b8;margin-left:auto;}

.img-frame{background:#0f172a;border:1px solid #1e293b;border-radius:10px;
  padding:.5rem;text-align:center;margin-bottom:.4rem;}
.img-label{font-family:'JetBrains Mono',monospace;font-size:.65rem;
  color:#475569;text-transform:uppercase;letter-spacing:.08em;margin-top:.3rem;}

.fcard{background:#0f172a;border:1px solid #1e293b;border-radius:10px;
  padding:1rem;margin-bottom:.6rem;}
.fcard-key{font-family:'JetBrains Mono',monospace;color:#64748b;
  font-size:.65rem;text-transform:uppercase;letter-spacing:.08em;}
.fcard-val{color:#f0f9ff;font-size:1rem;font-weight:600;margin-top:3px;}
.fcard-bar-bg{background:#1e293b;border-radius:4px;height:5px;margin-top:6px;}
.fcard-bar{height:5px;border-radius:4px;
  background:linear-gradient(90deg,#22d3ee,#818cf8);}
.fcard-conf{font-size:.63rem;color:#475569;margin-top:3px;}

.ocr-table{width:100%;border-collapse:collapse;font-size:.82rem;}
.ocr-table th{background:#1e293b;color:#94a3b8;font-family:'JetBrains Mono',monospace;
  font-size:.65rem;padding:6px 10px;text-align:left;border-bottom:1px solid #334155;}
.ocr-table td{padding:5px 10px;border-bottom:1px solid #0f172a;color:#cbd5e1;}
.ocr-table tr:hover td{background:#0f172a;}

[data-testid="stSidebar"]{background:#070d18;}

.stButton>button{background:linear-gradient(90deg,#22d3ee,#818cf8);
  color:#060b14;font-weight:700;font-family:'Outfit',sans-serif;
  border:none;border-radius:8px;padding:.55rem 1.4rem;font-size:.95rem;}
.stButton>button:hover{opacity:.88;}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
#  VISUAL HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════

def step_header(num: str, title: str, desc: str):
    st.markdown(
        f'<div class="step-banner">'
        f'<span class="step-num">STEP {num}</span>'
        f'<span class="step-title">{title}</span>'
        f'<span class="step-desc">{desc}</span>'
        f'</div>', unsafe_allow_html=True)


def show_image_pair(l_img, l_lbl, r_img, r_lbl):
    c1, c2 = st.columns(2)
    with c1:
        st.image(l_img, use_container_width=True)
        st.caption(l_lbl)
    with c2:
        st.image(r_img, use_container_width=True)
        st.caption(r_lbl)


def visualise_preprocessing(image_path: str) -> dict:
    """
    Run all 5 preprocessing stages.
    Each cv2 array is converted to PIL immediately and then deleted
    so no file handles or large arrays linger in memory.
    """
    raw = cv2.imread(image_path)
    if raw is None:
        tmp_pil = _pil_load(image_path).convert("RGB")
        raw     = cv2.cvtColor(np.array(tmp_pil), cv2.COLOR_RGB2BGR)
        del tmp_pil

    orig_pil  = _cv2_to_pil(raw.copy())

    gray      = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    gray_pil  = _cv2_to_pil(gray.copy())

    den       = cv2.bilateralFilter(gray, 9, 75, 75)
    den       = cv2.medianBlur(den, 3)
    den_pil   = _cv2_to_pil(den.copy())

    clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cont      = clahe_obj.apply(den)
    cont_pil  = _cv2_to_pil(cont.copy())

    thr       = cv2.adaptiveThreshold(
        cont, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10)
    thr_pil   = _cv2_to_pil(thr.copy())

    # ── critical: delete all cv2/numpy arrays before returning ───────────────
    del raw, gray, den, cont, thr
    gc.collect()

    return {
        "Original":           orig_pil,
        "Grayscale":          gray_pil,
        "Noise Removed":      den_pil,
        "Contrast (CLAHE)":   cont_pil,
        "Threshold (Binary)": thr_pil,
    }


def visualise_deskew(image_path: str) -> dict:
    raw = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raw = np.array(_pil_load(image_path).convert("L"))

    before_pil = _cv2_to_pil(raw.copy())

    edges = cv2.Canny(raw, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100,
                             minLineLength=100, maxLineGap=10)
    angle = 0.0
    if lines is not None:
        angs = []
        for ln in lines:
            x1, y1, x2, y2 = ln[0]
            if x2 - x1 != 0:
                a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                if -45 < a < 45:
                    angs.append(a)
        if angs:
            angle = float(np.median(angs))

    h, w  = raw.shape[:2]
    M     = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    fixed = cv2.warpAffine(raw, M, (w, h),
                            flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    after_pil = _cv2_to_pil(fixed.copy())

    del raw, edges, fixed
    gc.collect()

    return {"Before": before_pil, "After": after_pil, "angle": angle}


def draw_ocr_boxes(image_path: str, ocr_results: list) -> Image.Image:
    raw = cv2.imread(image_path)
    if raw is None:
        tmp = _pil_load(image_path).convert("RGB")
        raw = cv2.cvtColor(np.array(tmp), cv2.COLOR_RGB2BGR)
        del tmp

    palette = [(34,211,238),(129,140,248),(244,114,182),
               (52,211,153),(251,191,36),(239,68,68)]

    for i, blk in enumerate(ocr_results):
        x1, y1, x2, y2 = blk["bbox"]
        col = palette[i % len(palette)]
        cv2.rectangle(raw, (x1, y1), (x2, y2), col, 2)
        lbl = f"{blk['text'][:18]}  {int(blk['confidence']*100)}%"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(raw, (x1, y1 - th - 6), (x1 + tw + 4, y1), col, -1)
        cv2.putText(raw, lbl, (x1 + 2, y1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (6, 11, 20), 1)

    result = _cv2_to_pil(raw)
    del raw
    gc.collect()
    return result


def draw_field_boxes(image_path: str, validated: dict) -> Image.Image:
    raw = cv2.imread(image_path)
    if raw is None:
        tmp = _pil_load(image_path).convert("RGB")
        raw = cv2.cvtColor(np.array(tmp), cv2.COLOR_RGB2BGR)
        del tmp

    COLORS = {
        "Name":(34,211,238),"DOB":(129,140,248),"PAN_No":(244,114,182),
        "Aadhaar_No":(52,211,153),"Amount_Digits":(251,191,36),
        "IFSC":(239,68,68),"Phone":(167,243,208),"Date":(254,215,170),
    }
    default = (148, 163, 184)

    for field, data in validated.items():
        if not isinstance(data, dict):
            continue
        bbox = data.get("bbox")
        val  = data.get("value", "")
        if not bbox or not val:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        col = COLORS.get(field, default)
        cv2.rectangle(raw, (x1, y1), (x2, y2), col, 2)
        lbl = f"{field}: {str(val)[:20]}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(raw, (x1, y2), (x1 + tw + 6, y2 + th + 8), col, -1)
        cv2.putText(raw, lbl, (x1 + 3, y2 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (6, 11, 20), 1)

    result = _cv2_to_pil(raw)
    del raw
    gc.collect()
    return result


# ════════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Pipeline Config")
    doc_override = st.selectbox(
        "Document Type",
        ["Auto", "Aadhaar", "PAN", "Cheque", "Other"],
        index=0,
        help="Set this to skip auto-classification (faster).",
    )
    conf_threshold = st.slider("OCR Confidence Threshold", 0.3, 1.0, 0.5, 0.05)
    deskew         = st.checkbox("Deskew Correction", value=True)
    denoise        = st.checkbox("Noise Removal",     value=True)
    save_json_flag = st.checkbox("Export JSON",       value=True)

    st.markdown("---")
    st.markdown("### 🔬 Visualisation Options")
    show_preprocess  = st.checkbox("Preprocessing Stages",  value=True)
    show_deskew_viz  = st.checkbox("Deskew Before/After",   value=True)
    show_ocr_boxes   = st.checkbox("OCR Bounding Boxes",    value=True)
    show_ocr_table   = st.checkbox("OCR Text Table",        value=True)
    show_field_boxes = st.checkbox("Field Mapping Overlay", value=True)

    st.markdown("---")
    st.markdown("**OCR:** PaddleOCR only *(no Tesseract / EasyOCR)*")

    st.markdown("---")
    st.markdown("**Supported Documents**")
    for d in ["🪪 Aadhaar","💳 PAN Card","🏦 Bank Cheque","📄 Generic KYC"]:
        st.markdown(f"- {d}")


# ════════════════════════════════════════════════════════════════════════════════
#  HEADER
# ════════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <h1>🔬 KYC Vision Pipeline</h1>
  <p>// Visual step-by-step OCR · PaddleOCR · Windows-safe · No Tesseract</p>
</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Upload a KYC Document (PDF / PNG / JPG / JPEG)",
    type=["pdf", "png", "jpg", "jpeg"]
)


# ════════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════════
if uploaded:
    ext = Path(uploaded.name).suffix.lower()

    # ── STEP 1: Show uploaded file ───────────────────────────────────────────
    step_header("1", "Upload Layer", "Raw document received")
    if ext != ".pdf":
        raw_bytes = uploaded.getvalue()
        # Load into BytesIO — no file on disk, no handle to lock
        orig_pil = Image.open(io.BytesIO(raw_bytes)).copy()
        st.image(orig_pil, caption=uploaded.name, use_container_width=True)
        st.success(
            f"✅ **{uploaded.name}** | "
            f"{len(raw_bytes)/1024:.1f} KB | "
            f"{orig_pil.mode} | "
            f"{orig_pil.size[0]}×{orig_pil.size[1]} px"
        )
        del orig_pil, raw_bytes
        gc.collect()
    else:
        st.info(f"📄 PDF: **{uploaded.name}** — pages shown after conversion.")

    if st.button("🚀  Run Full Visual Pipeline"):

        # ════════════════════════════════════════════════════════════════════
        #  USE _make_tmp() — NOT "with tempfile.TemporaryDirectory()"
        #  The "with" context manager auto-deletes on exit which fails on
        #  Windows when cv2/PIL still hold handles. _make_tmp() gives us a
        #  plain folder we delete manually in the finally block below.
        # ════════════════════════════════════════════════════════════════════
        tmp = _make_tmp()

        try:
            # Write uploaded file to disk
            input_path = os.path.join(tmp, f"input{ext}")
            with open(input_path, "wb") as fh:
                fh.write(uploaded.getvalue())

            st.divider()

            # ── STEP 2: CLASSIFY ─────────────────────────────────────────────
            step_header("2", "Document Classification", "Auto-detect document type")
            with st.spinner("Classifying…"):
                doc_type = doc_override if doc_override != "Auto" else classify_document(input_path)

            CMAP  = {"Aadhaar":"#10b981","PAN":"#f59e0b",
                     "Cheque":"#3b82f6","Other":"#8b5cf6"}
            ICONS = {"Aadhaar":"🪪","PAN":"💳","Cheque":"🏦","Other":"📄"}
            doc_box = st.empty()
            def _render_doc_type(dt: str, note: str):
                c = CMAP.get(dt, "#8b5cf6")
                doc_box.markdown(
                    f'<div style="background:{c}18;border:1px solid {c};'
                    f'border-radius:10px;padding:1rem 1.4rem;margin:.5rem 0;">'
                    f'<span style="font-size:1.8rem">{ICONS.get(dt,"📄")}</span>'
                    f'<span style="color:{c};font-size:1.3rem;font-weight:800;'
                    f'margin-left:.6rem;">{dt}</span>'
                    f'<span style="color:#64748b;font-size:.82rem;margin-left:1rem;">'
                    f'{note}</span></div>',
                    unsafe_allow_html=True
                )
            _render_doc_type(doc_type, "fast hint (refines after OCR)")

            st.divider()

            # ── STEP 3: PDF → Images ──────────────────────────────────────────
            step_header("3", "PDF Processing", "Convert PDF pages → PNG images")
            with st.spinner("Processing pages…"):
                if ext == ".pdf":
                    images = pdf_to_images(input_path, tmp)
                    cols_pdf = st.columns(min(len(images), 4))
                    for i, p in enumerate(images):
                        pg = _pil_load(p)           # load + close handle
                        with cols_pdf[i % 4]:
                            st.image(pg, caption=f"Page {i+1}",
                                     use_container_width=True)
                        del pg
                    gc.collect()
                    st.success(f"✅ {len(images)} page(s) extracted")
                else:
                    images = [input_path]
                    st.info("ℹ️ Image input — PDF conversion skipped.")

            st.divider()
            all_results = []

            # ── Per-page processing loop ──────────────────────────────────────
            for page_num, img_path in enumerate(images):
                if len(images) > 1:
                    st.markdown(f"## 📄 Page {page_num + 1} / {len(images)}")

                # ── STEP 4: PREPROCESSING ─────────────────────────────────────
                step_header("4", "Image Preprocessing",
                            "Grayscale · Denoise · CLAHE · Threshold")

                if show_preprocess:
                    with st.spinner("Running preprocessing stages…"):
                        stages = visualise_preprocessing(img_path)

                    grid = st.columns(5)
                    for i, (name, simg) in enumerate(stages.items()):
                        with grid[i]:
                            st.image(simg, use_container_width=True)
                            st.caption(name)

                    del stages      # free PIL images from memory
                    gc.collect()
                    st.success("✅ All 5 preprocessing stages complete")

                with st.spinner("Saving preprocessed image…"):
                    pre_path = preprocess_image(img_path, tmp, denoise=denoise)
                gc.collect()

                st.divider()

                # ── STEP 5: DESKEW ────────────────────────────────────────────
                step_header("5", "Image Correction",
                            "Deskew · Rotation · Resize normalization")

                if show_deskew_viz:
                    with st.spinner("Detecting skew angle…"):
                        dv = visualise_deskew(pre_path)
                    angle = dv["angle"]
                    show_image_pair(
                        dv["Before"], "Before Deskew",
                        dv["After"],  f"After Deskew  ({angle:+.2f}°)"
                    )
                    st.info(
                        f"🔄 Skew: **{angle:.2f}°** — "
                        f"{'correction applied' if abs(angle) > 0.3 else 'no correction needed'}"
                    )
                    del dv
                    gc.collect()

                with st.spinner("Applying correction…"):
                    corr_path = correct_image(pre_path, tmp, deskew=deskew)
                gc.collect()

                # Load corrected image — handle released immediately
                corr_pil = _pil_load(corr_path)
                st.image(corr_pil,
                         caption=f"Corrected  {corr_pil.size[0]}×{corr_pil.size[1]}px",
                         use_container_width=True)
                del corr_pil
                gc.collect()

                st.divider()

                # ── STEP 6: OCR ENGINE ────────────────────────────────────────
                step_header("6", "OCR Engine",
                            "PaddleOCR → text + bounding boxes + confidence")

                with st.spinner("Running PaddleOCR…"):
                    # Run once with threshold=0.0 so classification sees all keywords.
                    ocr_all = run_ocr(corr_path, conf_threshold=0.0)
                    # Apply UI threshold for the rest of the pipeline/visuals.
                    ocr_results = [r for r in ocr_all if r.get("confidence", 0.0) >= conf_threshold]
                gc.collect()
                print_session_report(get_engine_info(), ocr_all, conf_threshold)

                # Refine doc type after OCR (Auto mode only)
                if doc_override == "Auto":
                    refined = refine_doc_type_from_ocr(ocr_all, doc_type)
                    if refined != doc_type:
                        st.info(f"🔎 Refined document type: **{doc_type} → {refined}** (from OCR keywords)")
                        doc_type = refined
                        _render_doc_type(doc_type, "refined from OCR keywords")
                    else:
                        _render_doc_type(doc_type, "confirmed from OCR keywords")
                else:
                    _render_doc_type(doc_type, "manual override")

                if show_ocr_boxes and ocr_results:
                    with st.spinner("Drawing bounding boxes…"):
                        bbox_pil = draw_ocr_boxes(corr_path, ocr_results)
                    st.image(bbox_pil,
                             caption="OCR Detections — coloured bounding boxes",
                             use_container_width=True)
                    del bbox_pil
                    gc.collect()

                if show_ocr_table and ocr_results:
                    rows_html = "".join(
                        f"<tr><td>{i+1}</td><td>{r['text']}</td>"
                        f"<td>[{r['bbox'][0]},{r['bbox'][1]} → "
                        f"{r['bbox'][2]},{r['bbox'][3]}]</td>"
                        f"<td>{int(r['confidence']*100)}%</td></tr>"
                        for i, r in enumerate(ocr_results)
                    )
                    st.markdown(
                        f'<table class="ocr-table"><thead>'
                        f'<tr><th>#</th><th>Text</th>'
                        f'<th>Bounding Box</th><th>Conf</th></tr>'
                        f'</thead><tbody>{rows_html}</tbody></table>',
                        unsafe_allow_html=True)

                st.success(f"✅ {len(ocr_results)} text blocks extracted")
                if ocr_results:
                    avg_conf = sum(r["confidence"] for r in ocr_results) / len(ocr_results)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total Blocks",    len(ocr_results))
                    m2.metric("Avg Confidence",  f"{avg_conf*100:.1f}%")
                    m3.metric("Above Threshold",
                              sum(1 for r in ocr_results
                                  if r["confidence"] >= conf_threshold))

                st.divider()

                # ── STEP 7: STRUCTURING ───────────────────────────────────────
                step_header("7", "Text Structuring",
                            "Sort by bbox · Group rows · row/col index")

                with st.spinner("Structuring…"):
                    structured = structure_text(ocr_results)

                # Build row-wise text lines (useful for Address/Bank header parsing)
                structured_lines = []
                if structured:
                    max_row = max(b["row_index"] for b in structured)
                    for ridx in range(max_row + 1):
                        row_blocks = [b for b in structured if b["row_index"] == ridx]
                        row_blocks.sort(key=lambda b: b["center_x"])
                        line = " ".join(str(b.get("text", "")).strip() for b in row_blocks if str(b.get("text", "")).strip())
                        if line:
                            structured_lines.append(line)

                if structured:
                    rows_count = max(b["row_index"] for b in structured) + 1
                    st.info(
                        f"📐 {len(structured)} blocks in **{rows_count} rows** "
                        f"(avg {len(structured)/rows_count:.1f} per row)"
                    )
                    df_s = pd.DataFrame([{
                        "Row":  b["row_index"],
                        "Col":  b["col_index"],
                        "Text": b["text"],
                        "CX":   int(b["center_x"]),
                        "CY":   int(b["center_y"]),
                        "Conf": f"{b['confidence']*100:.0f}%",
                    } for b in structured])
                    st.dataframe(df_s, use_container_width=True, height=220)

                st.divider()

                # ── STEP 8: FIELD DETECTION ───────────────────────────────────
                step_header("8", "Field Detection",
                            "Keyword match · Regex · Position-based logic")

                with st.spinner("Detecting fields…"):
                    detected = detect_fields(structured, doc_type)

                det_summary = {f: len(v) for f, v in detected.items() if v}
                if det_summary:
                    dcols = st.columns(min(len(det_summary), 5))
                    for i, (field, cnt) in enumerate(det_summary.items()):
                        with dcols[i % 5]:
                            st.metric(field, f"{cnt} cand.")
                else:
                    st.warning("⚠️ No candidates — lower confidence threshold")

                with st.expander("🔍 Raw Candidate Blocks per Field"):
                    for field, blocks in detected.items():
                        if blocks:
                            st.markdown(f"**{field}** — {len(blocks)} block(s)")
                            for b in blocks:
                                st.code(
                                    f"{b['text']}  "
                                    f"conf={b['confidence']}  "
                                    f"bbox={b['bbox']}"
                                )

                st.divider()

                # ── STEP 9: FIELD MAPPING ─────────────────────────────────────
                step_header("9", "Smart Field Mapping",
                            "Nearest-text · Distance scoring · Confidence weighting")

                with st.spinner("Mapping fields…"):
                    mapped = map_fields(detected, structured, doc_type)

                if mapped:
                    map_rows = [
                        {
                            "Field":      field,
                            "Value":      data.get("value", ""),
                            "Confidence": f"{data.get('confidence',0)*100:.0f}%",
                            "Source":     data.get("source", ""),
                        }
                        for field, data in mapped.items()
                        if isinstance(data, dict)
                    ]
                    if map_rows:
                        st.dataframe(pd.DataFrame(map_rows), use_container_width=True)

                st.divider()

                # ── STEP 10: VALIDATION ───────────────────────────────────────
                step_header("10", "Validation Layer",
                            "Format check · Noise removal · Confidence penalty")

                with st.spinner("Validating…"):
                    validated = validate_fields(mapped, doc_type)

                # Add bank name for cheques if missing (best-effort from OCR)
                if doc_type == "Cheque" and "Bank_Name" not in validated:
                    bank_name = extract_bank_name_from_ocr(ocr_results)
                    if bank_name:
                        validated["Bank_Name"] = {
                            "value": bank_name,
                            "confidence": 0.6,
                            "valid": True,
                        }

                # Always store OCR summary/text so Excel export never loses info
                if ocr_results:
                    validated["OCR_Block_Count"] = {
                        "value": len(ocr_results),
                        "confidence": 1.0,
                        "valid": True,
                    }
                    avg_conf = sum(r.get("confidence", 0.0) for r in ocr_results) / max(len(ocr_results), 1)
                    validated["OCR_Avg_Confidence"] = {
                        "value": round(float(avg_conf), 4),
                        "confidence": 1.0,
                        "valid": True,
                    }
                    validated["OCR_Full_Text"] = {
                        "value": " ".join(str(r.get("text", "")).strip() for r in ocr_results if str(r.get("text", "")).strip()),
                        "confidence": round(float(avg_conf), 4),
                        "valid": True,
                    }

                # Add common “reporting” fields so Excel always has Name/Address/Amount/Signature columns
                # (even for Cheque doc_type which uses different field names)
                if doc_type == "Cheque":
                    # Name (alias of Pay_To)
                    if "Name" not in validated and isinstance(validated.get("Pay_To"), dict):
                        validated["Name"] = {
                            "value": validated["Pay_To"].get("value", ""),
                            "confidence": validated["Pay_To"].get("confidence", 0.5),
                            "valid": True,
                        }

                    # Amount (alias of Amount_Digits)
                    if "Amount" not in validated and isinstance(validated.get("Amount_Digits"), dict):
                        validated["Amount"] = {
                            "value": validated["Amount_Digits"].get("value", ""),
                            "confidence": validated["Amount_Digits"].get("confidence", 0.5),
                            "valid": True,
                        }

                    # Address: best-effort from top header lines (often contains city + PIN)
                    if "Address" not in validated and structured_lines:
                        import re

                        top_lines = structured_lines[:10]
                        pin_idx = None
                        for i, ln in enumerate(top_lines):
                            if re.search(r"\b\d{6}\b", ln):
                                pin_idx = i
                                break
                        if pin_idx is not None:
                            start = max(0, pin_idx - 1)
                            addr = " ".join(top_lines[start : pin_idx + 1]).strip()
                            validated["Address"] = {
                                "value": addr,
                                "confidence": 0.6,
                                "valid": True,
                            }

                    # Signature info (we cannot OCR signature reliably; store presence + label text)
                    if "Signature_Info" not in validated:
                        full = ""
                        if isinstance(validated.get("OCR_Full_Text"), dict):
                            full = str(validated["OCR_Full_Text"].get("value", "")).lower()
                        sig_present = any(k in full for k in ["please sign", "authorised signatory", "signature", "sign above"])
                        validated["Signature_Info"] = {
                            "value": "Signature area detected" if sig_present else "",
                            "confidence": 0.6 if sig_present else 0.4,
                            "valid": True,
                        }

                valid_cnt   = sum(1 for d in validated.values()
                                  if isinstance(d, dict) and d.get("valid", True))
                invalid_cnt = len(validated) - valid_cnt
                v1, v2, v3  = st.columns(3)
                v1.metric("Total Fields", len(validated))
                v2.metric("✅ Valid",      valid_cnt)
                v3.metric("⚠️ Flagged",   invalid_cnt)

                if show_field_boxes and validated:
                    with st.spinner("Drawing field overlay…"):
                        field_pil = draw_field_boxes(corr_path, validated)
                    st.image(field_pil,
                             caption="Field Mapping Overlay",
                             use_container_width=True)
                    del field_pil
                    gc.collect()

                st.divider()

                # ── STEP 11: STRUCTURED OUTPUT ────────────────────────────────
                step_header("11", "Structured Data",
                            "Final extracted fields with confidence scores")

                if validated:
                    card_cols = st.columns(2)
                    for i, (field, data) in enumerate(validated.items()):
                        with card_cols[i % 2]:
                            if isinstance(data, dict):
                                val    = data.get("value", "—")
                                conf   = data.get("confidence", 0)
                                ok     = data.get("valid", True)
                                warn   = data.get("warning", "")
                                pct    = int(conf * 100)
                                border = "#10b981" if ok else "#f59e0b"
                                st.markdown(
                                    f'<div class="fcard" style="border-color:{border};">'
                                    f'<div class="fcard-key">{field}</div>'
                                    f'<div class="fcard-val">{val or "—"}</div>'
                                    f'<div class="fcard-bar-bg">'
                                    f'<div class="fcard-bar" style="width:{pct}%"></div></div>'
                                    f'<div class="fcard-conf">Confidence: {pct}% '
                                    f'{"✅" if ok else "⚠️ " + warn}</div>'
                                    f'</div>',
                                    unsafe_allow_html=True)
                else:
                    st.error("❌ No fields extracted — check threshold or image quality")

                validated["_page"]     = page_num + 1
                validated["_doc_type"] = doc_type
                all_results.append(validated)

                if page_num < len(images) - 1:
                    st.divider()

            # ── STEP 12: STORAGE ──────────────────────────────────────────────
            st.divider()
            step_header("12", "Storage Layer", "Excel + JSON export")

            # Save to a folder BESIDE app.py — not inside the temp dir
            output_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "outputs")
            os.makedirs(output_dir, exist_ok=True)
            excel_path = os.path.join(output_dir, "extracted_data.xlsx")
            json_path  = os.path.join(output_dir, "extracted_data.json")

            with st.spinner("Saving files…"):
                save_to_excel(all_results, excel_path)
                if save_json_flag:
                    save_to_json(all_results, json_path)

            st.success("✅ Files saved!")

            dl1, dl2 = st.columns(2)
            with dl1:
                with open(excel_path, "rb") as fh:
                    st.download_button(
                        "⬇️ Download Excel", fh.read(),
                        file_name="extracted_data.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            if save_json_flag:
                with dl2:
                    with open(json_path, "rb") as fh:
                        st.download_button(
                            "⬇️ Download JSON", fh.read(),
                            file_name="extracted_data.json",
                            mime="application/json"
                        )

            with st.expander("🔍 Full Raw JSON"):
                st.json(all_results)

            st.balloons()

        except Exception as err:
            st.error(f"❌ Pipeline error: {err}")
            logger.error(f"Pipeline failed: {err}", exc_info=True)

        finally:
            # ════════════════════════════════════════════════════════════════
            #  WINDOWS FILE LOCK FIX — _force_cleanup() releases handles then
            #  retries rmtree (WinError 32 if a library still held the PNG).
            # ════════════════════════════════════════════════════════════════
            _force_cleanup()