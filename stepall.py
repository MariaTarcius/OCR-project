"""
Run the FULL pipeline on a single image/PDF and display every step.
Usage:  python run_steps/step_all.py <file>
"""
import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from classifier     import classify_document
from pdf_processor  import convert_pdf_to_images
from preprocessor   import preprocess_image
from corrector      import correct_image
from ocr_engine     import run_ocr
from structurer     import structure_text
from field_detector import detect_fields
from field_mapper   import map_fields
from validator      import validate_fields
from storage        import save_to_excel, save_to_json
import json

SEP = "═"*55

def main():
    path = sys.argv[1] if len(sys.argv)>1 else "sample.jpg"
    tmp  = tempfile.mkdtemp()
    ext  = os.path.splitext(path)[1].lower()

    print(f"\n{SEP}")
    print("  KYC OCR PIPELINE — FULL RUN")
    print(f"{SEP}\n  File: {path}\n")

    # Step 2
    print(f"\n── STEP 2  CLASSIFIER ──")
    doc_type = classify_document(path)
    print(f"  ✅ Doc type: {doc_type}")

    # Step 3
    print(f"\n── STEP 3  PDF PROCESSOR ──")
    images = convert_pdf_to_images(path, tmp) if ext==".pdf" else [path]
    print(f"  ✅ Pages: {len(images)}")

    for page_num, img_path in enumerate(images):
        print(f"\n{'─'*40}  PAGE {page_num+1}  {'─'*5}")

        # Step 4
        print(f"\n── STEP 4  PREPROCESSOR ──")
        pre = preprocess_image(img_path, tmp, denoise=True)
        print(f"  ✅ {pre}")

        # Step 5
        print(f"\n── STEP 5  CORRECTOR ──")
        corr = correct_image(pre, tmp, deskew=True)
        print(f"  ✅ {corr}")

        # Step 6
        print(f"\n── STEP 6  OCR ENGINE ──")
        ocr = run_ocr(corr, conf_threshold=0.5)
        print(f"  ✅ {len(ocr)} blocks")
        for r in ocr[:5]:
            print(f"     '{r['text']}'  conf={r['confidence']*100:.0f}%")
        if len(ocr)>5: print(f"     … and {len(ocr)-5} more")

        # Step 7
        print(f"\n── STEP 7  STRUCTURER ──")
        struct = structure_text(ocr)
        rows = max((b["row_index"] for b in struct),default=0)+1
        print(f"  ✅ {len(struct)} blocks in {rows} rows")

        # Step 8
        print(f"\n── STEP 8  FIELD DETECTOR ──")
        detected = detect_fields(struct, doc_type)
        found = {f:len(v) for f,v in detected.items() if v}
        print(f"  ✅ {found}")

        # Step 9
        print(f"\n── STEP 9  FIELD MAPPER ──")
        mapped = map_fields(detected, struct, doc_type)
        for f,d in mapped.items():
            if isinstance(d,dict): print(f"  {f}: {d.get('value','')}  ({d.get('confidence',0)*100:.0f}%)")

        # Step 10
        print(f"\n── STEP 10  VALIDATOR ──")
        validated = validate_fields(mapped, doc_type)
        for f,d in validated.items():
            if isinstance(d,dict):
                ok = "✅" if d.get("valid",True) else "⚠️"
                print(f"  {ok} {f}: {d.get('value','')}  conf={d.get('confidence',0)*100:.0f}%")

        # Step 12 — save
        validated["_page"] = page_num+1
        validated["_doc_type"] = doc_type

    print(f"\n── STEP 12  STORAGE ──")
    save_to_excel([validated], os.path.join(tmp,"out.xlsx"))
    save_to_json( [validated], os.path.join(tmp,"out.json"))
    print(f"  ✅ Excel → {tmp}/out.xlsx")
    print(f"  ✅ JSON  → {tmp}/out.json")
    print(f"\n{SEP}\n  PIPELINE COMPLETE\n{SEP}\n")

if __name__ == "__main__":
    main()
