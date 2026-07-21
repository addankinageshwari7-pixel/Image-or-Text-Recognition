# AI Image & Text Recognition System

A professional Flask web application that recognizes objects in images
(MobileNetV2 / ImageNet) and extracts text via OCR (EasyOCR with a Tesseract
fallback).

## Features

- Home / landing page
- Drag-and-drop image upload (JPG, JPEG, PNG, max 10 MB)
- Object recognition with top-5 predictions and confidence
- OCR text extraction with copy + download
- Results dashboard with stats
- History with search
- Admin page (manage uploads, model, history)
- About page

## Tech Stack

**Frontend:** HTML5, CSS3, Bootstrap 5, Bootstrap Icons, vanilla JS
**Backend:** Python, Flask
**AI:** TensorFlow / Keras (MobileNetV2), EasyOCR, OpenCV, Pillow, NumPy, Pandas, scikit-learn, joblib

## Setup (Windows / macOS / Linux)

```bash
# 1) Create & activate a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run the app
python app.py
```

Open your browser at: <http://127.0.0.1:5000>

## Folder Structure

```
project/
├── app.py
├── requirements.txt
├── README.md
├── models/                  # place custom .h5/.keras models here
├── uploads/                 # uploaded images
├── outputs/                 # extracted text + history.json
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   ├── images/
│   └── icons/
└── templates/
    ├── base.html
    ├── index.html
    ├── upload.html
    ├── recognition.html
    ├── dashboard.html
    ├── history.html
    ├── admin.html
    └── about.html
```

## Notes

- On first run, TensorFlow downloads MobileNetV2 ImageNet weights (~14 MB)
  and EasyOCR downloads its English detection/recognition models
  (~64 MB + ~48 MB). Subsequent runs are cached.
- If EasyOCR fails to install on your machine, the app automatically falls
  back to Tesseract (`pytesseract`). Install the Tesseract binary from
  <https://github.com/UB-Mannheim/tesseract/wiki> on Windows.
- The `models/` directory is where custom-trained `.h5` / `.keras` models
  can be dropped in via the Admin page.

## License

MIT
