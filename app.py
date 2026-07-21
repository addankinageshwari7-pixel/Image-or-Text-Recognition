"""
AI Image & Text Recognition System
-----------------------------------
Flask backend that performs:
  - Image classification via MobileNetV2 (TensorFlow/Keras)
  - OCR text extraction via EasyOCR (with Tesseract fallback)

Run:
    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in your browser.
"""

import os
import io
import json
import time
import uuid
import shutil
from datetime import datetime

from flask import (
    Flask, render_template, request, redirect, url_for,
    jsonify, send_from_directory, flash, abort
)
from werkzeug.utils import secure_filename

import numpy as np
from PIL import Image

# -----------------------------------------------------------------------------
# App configuration
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
MODEL_FOLDER = os.path.join(BASE_DIR, "models")
HISTORY_FILE = os.path.join(OUTPUT_FOLDER, "history.json")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

for folder in (UPLOAD_FOLDER, OUTPUT_FOLDER, MODEL_FOLDER):
    os.makedirs(folder, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.secret_key = "change-me-in-production"

# -----------------------------------------------------------------------------
# Lazy-loaded AI models
# -----------------------------------------------------------------------------
_mobilenet = None
_decode_predictions = None
_preprocess_input = None
_ocr_reader = None


def get_mobilenet():
    """Load MobileNetV2 lazily so the app starts fast."""
    global _mobilenet, _decode_predictions, _preprocess_input
    if _mobilenet is None:
        from tensorflow.keras.applications.mobilenet_v2 import (
            MobileNetV2, decode_predictions, preprocess_input,
        )
        _mobilenet = MobileNetV2(weights="imagenet")
        _decode_predictions = decode_predictions
        _preprocess_input = preprocess_input
    return _mobilenet, _decode_predictions, _preprocess_input


def get_ocr_reader():
    """Load EasyOCR lazily. Falls back to Tesseract if EasyOCR unavailable."""
    global _ocr_reader
    if _ocr_reader is None:
        try:
            import easyocr
            _ocr_reader = ("easyocr", easyocr.Reader(["en"], gpu=False))
        except Exception:
            try:
                import pytesseract  # noqa: F401
                _ocr_reader = ("tesseract", None)
            except Exception:
                _ocr_reader = ("none", None)
    return _ocr_reader


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_history(items):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def append_history(entry):
    items = load_history()
    items.insert(0, entry)
    save_history(items[:200])  # keep last 200


def classify_image(image_path):
    """Return top-5 predictions using MobileNetV2."""
    model, decode_predictions, preprocess_input = get_mobilenet()
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img), axis=0).astype("float32")
    arr = preprocess_input(arr)
    preds = model.predict(arr, verbose=0)
    decoded = decode_predictions(preds, top=5)[0]
    return [
        {"label": label.replace("_", " ").title(), "confidence": float(conf) * 100.0}
        for (_, label, conf) in decoded
    ]


def extract_text(image_path):
    """Extract text from image using EasyOCR or Tesseract."""
    engine, reader = get_ocr_reader()
    if engine == "easyocr":
        result = reader.readtext(image_path, detail=0, paragraph=True)
        return "\n".join(result).strip()
    if engine == "tesseract":
        import pytesseract
        return pytesseract.image_to_string(Image.open(image_path)).strip()
    return "(OCR engine unavailable. Install easyocr or pytesseract.)"


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", active="home")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        if "image" not in request.files:
            flash("No file provided.", "danger")
            return redirect(request.url)
        file = request.files["image"]
        if file.filename == "":
            flash("No file selected.", "danger")
            return redirect(request.url)
        if not allowed_file(file.filename):
            flash("Only JPG, JPEG, and PNG are allowed.", "danger")
            return redirect(request.url)

        ext = file.filename.rsplit(".", 1)[1].lower()
        filename = f"{uuid.uuid4().hex}.{ext}"
        filename = secure_filename(filename)
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(path)

        # Process image
        start = time.time()
        try:
            predictions = classify_image(path)
        except Exception as e:
            predictions = [{"label": f"Classification error: {e}", "confidence": 0.0}]
        try:
            text = extract_text(path)
        except Exception as e:
            text = f"(OCR error: {e})"
        elapsed = round(time.time() - start, 2)

        entry = {
            "id": uuid.uuid4().hex,
            "filename": filename,
            "original_name": file.filename,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "predictions": predictions,
            "top_label": predictions[0]["label"] if predictions else "",
            "top_confidence": predictions[0]["confidence"] if predictions else 0.0,
            "text": text,
            "elapsed": elapsed,
        }
        append_history(entry)

        # Save extracted text
        txt_path = os.path.join(OUTPUT_FOLDER, f"{entry['id']}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)

        return redirect(url_for("recognition", entry_id=entry["id"]))

    return render_template("upload.html", active="upload")


@app.route("/recognition/<entry_id>")
def recognition(entry_id):
    history = load_history()
    entry = next((h for h in history if h["id"] == entry_id), None)
    if not entry:
        abort(404)
    return render_template("recognition.html", entry=entry, active="upload")


@app.route("/dashboard")
def dashboard():
    history = load_history()
    total = len(history)
    avg_conf = round(sum(h["top_confidence"] for h in history) / total, 2) if total else 0
    avg_time = round(sum(h["elapsed"] for h in history) / total, 2) if total else 0
    latest = history[0] if history else None
    return render_template(
        "dashboard.html",
        active="dashboard",
        total=total,
        avg_conf=avg_conf,
        avg_time=avg_time,
        latest=latest,
        history=history[:10],
    )


@app.route("/history")
def history():
    q = request.args.get("q", "").strip().lower()
    items = load_history()
    if q:
        items = [
            h for h in items
            if q in h["top_label"].lower() or q in (h.get("text") or "").lower()
        ]
    return render_template("history.html", history=items, q=q, active="history")


@app.route("/download/<entry_id>")
def download_text(entry_id):
    path = os.path.join(OUTPUT_FOLDER, f"{entry_id}.txt")
    if not os.path.exists(path):
        abort(404)
    return send_from_directory(OUTPUT_FOLDER, f"{entry_id}.txt", as_attachment=True)


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/admin", methods=["GET", "POST"])
def admin():
    if request.method == "POST":
        action = request.form.get("action")
        if action == "clear_history":
            save_history([])
            flash("History cleared.", "success")
        elif action == "clear_uploads":
            for f in os.listdir(UPLOAD_FOLDER):
                try:
                    os.remove(os.path.join(UPLOAD_FOLDER, f))
                except Exception:
                    pass
            flash("Uploads cleared.", "success")
        elif action == "upload_model":
            model_file = request.files.get("model")
            if model_file and model_file.filename.endswith((".h5", ".keras")):
                model_file.save(os.path.join(MODEL_FOLDER, secure_filename(model_file.filename)))
                flash("Model uploaded.", "success")
            else:
                flash("Please upload a .h5 or .keras file.", "danger")
        return redirect(url_for("admin"))

    uploads = sorted(os.listdir(UPLOAD_FOLDER))
    models = sorted(os.listdir(MODEL_FOLDER))
    return render_template("admin.html", uploads=uploads, models=models, active="admin")


@app.route("/about")
def about():
    return render_template("about.html", active="about")


# -----------------------------------------------------------------------------
# Error handlers
# -----------------------------------------------------------------------------
@app.errorhandler(413)
def too_large(e):
    flash("File too large. Max size is 10 MB.", "danger")
    return redirect(url_for("upload"))


@app.errorhandler(404)
def not_found(e):
    return render_template("index.html", active="home"), 404


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
