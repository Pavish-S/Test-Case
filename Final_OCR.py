import sys
import os
from pathlib import Path
import time
from statistics import mean
import csv

# -------------------- FIX FOR EXECUTABLE (PyInstaller) --------------------
if getattr(sys, 'frozen', False):
    base_dir = sys._MEIPASS
    sys.path.append(os.path.join(base_dir, "fitz"))
    import fitz
else:
    import fitz


# -------------------- GET INPUT PATH FIRST (FAST STARTUP) --------------------
if len(sys.argv) > 1:
    path_input = sys.argv[1].strip()
else:
    print("📁 Enter File or Folder Path of Images/PDF")
    path_input = input("Path: ").strip()

path = Path(path_input)

if not path.exists():
    print("❌ Invalid path! Exiting.")
    sys.exit()


# -------------------- OUTPUT LOCATIONS INSIDE INPUT FOLDER --------------------
output_root = path if path.is_dir() else path.parent
log_file = output_root / "ocr_log.txt"
output_text_folder = output_root / "extracted_texts"
csv_output_file = output_root / "image_quality_tesseract.csv"

output_text_folder.mkdir(exist_ok=True)


# -------------------- LOG FUNCTION --------------------
def log(message: str):
    with open(log_file, "a", encoding="utf-8") as lf:
        lf.write(message + "\n")
    print(message)


# Clear old log
open(log_file, "w").close()
log("🔵 OCR Process Started")


# -------------------- HANDLE BASE PATH (for EXE) --------------------
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


# -------------------- IMPORT HEAVY MODULES AFTER PATH --------------------
log("⏳ Loading OCR engine...")

import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = resource_path("Tesseract/tesseract.exe")
log("✔ OCR engine loaded.")

results = []


# -------------------- PDF → Images Conversion (PyMuPDF) --------------------
def convert_pdf_to_images(pdf_path: Path, dpi: int = 300):
    log(f"📄 Converting PDF to images: {pdf_path.name}")

    temp_folder = pdf_path.parent / f"{pdf_path.stem}_pages"
    temp_folder.mkdir(exist_ok=True)

    image_files = []
    zoom = dpi / 72

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        log(f"⚠️ Could not open PDF: {e}")
        return image_files

    for i, page in enumerate(doc, start=1):
        try:
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            img_path = temp_folder / f"{pdf_path.stem}_page_{i}.jpg"
            pix.save(str(img_path))
            image_files.append(img_path)
        except Exception as e:
            log(f"⚠️ Error rendering page {i}: {e}")

    doc.close()
    log(f"➡ PDF converted into {len(image_files)} pages.\n")
    return image_files


# -------------------- COLLECT IMAGE PATHS --------------------
image_paths = []

if path.is_file():
    if path.suffix.lower() == ".pdf":
        image_paths = convert_pdf_to_images(path)
    else:
        image_paths = [path]

elif path.is_dir():
    image_paths = [
        p for p in path.glob("*.*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]
    ]

    pdf_files = [p for p in path.glob("*.pdf")]
    for pdf in pdf_files:
        image_paths.extend(convert_pdf_to_images(pdf))

else:
    log("❌ Invalid input. Exiting.")
    sys.exit()

if not image_paths:
    log("⚠️ No images or PDF pages found!")
    sys.exit()

log(f"✅ Total images to process: {len(image_paths)}\n")


# -------------------- PROCESS EACH IMAGE --------------------
for img_path in image_paths:
    start_time = time.time()
    log(f"Processing: {img_path.name} ...")

    img = cv2.imread(str(img_path))
    if img is None:
        log(f"⚠️ Could not read image: {img_path.name}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    if gray.shape[1] > 1600:
        scale = 1600 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale)

    data = pytesseract.image_to_data(
        gray,
        config=r'--oem 3 --psm 6',
        output_type=pytesseract.Output.DICT
    )

    confs, lines, current_line = [], [], []
    prev_line_num = -1

    for i in range(len(data['text'])):
        text = data['text'][i].strip()
        conf_val = data['conf'][i]

        if not text:
            continue

        try:
            conf = int(conf_val)
        except:
            continue

        if conf < 40:
            continue

        if any(x in text.lower() for x in ["sign", "signature", "seal", "stamp", "approved", "auth"]):
            continue

        line_num = data['line_num'][i]

        if line_num != prev_line_num and current_line:
            lines.append(" ".join(current_line))
            current_line = []

        current_line.append(text)
        confs.append(conf)
        prev_line_num = line_num

    if current_line:
        lines.append(" ".join(current_line))

    avg_conf = mean(confs) if confs else 0

    if avg_conf >= 80:
        quality = "Good (Clear)"
    elif avg_conf >= 60:
        quality = "Moderate"
    else:
        quality = "Bad (Unreadable)"

    if quality == "Good (Clear)" and lines:
        txt_output = output_text_folder / f"{img_path.stem}.txt"
        with open(txt_output, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    elapsed = time.time() - start_time
    log(f"{img_path.name:30}  Avg Conf: {avg_conf:.1f}% → {quality} ({elapsed:.1f}s)\n")

    results.append((img_path.name, avg_conf, quality))


# -------------------- SAVE CSV WITHOUT PANDAS --------------------
with open(csv_output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Image", "Avg_Confidence", "Quality"])
    writer.writerows(results)

log(f"📄 CSV Report saved: {csv_output_file}")
log(f"📁 Extracted text saved in: {output_text_folder}")
log("🟢 OCR Completed Successfully")
