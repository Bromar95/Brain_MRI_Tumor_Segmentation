"""
app.py
Web app for Brain MRI Tumor Segmentation by Bimar Health AI (Flask).
Run locally:  python app.py   then open http://127.0.0.1:5003
"""
import os
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

import mri_engine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

SAMPLES_DIR = Path(__file__).resolve().parent / "static" / "samples"
SAMPLES = {"large": "large_tumor", "small": "small_tumor", "none": "no_tumor"}
ALLOWED = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    sample = request.form.get("sample")
    try:
        if sample:
            if sample not in SAMPLES:
                return jsonify(error="Unknown example."), 400
            image = Image.open(SAMPLES_DIR / f"{SAMPLES[sample]}.png")
            truth = (np.asarray(Image.open(SAMPLES_DIR / f"{SAMPLES[sample]}_mask.png").convert("L")) > 0)
            return jsonify(mri_engine.analyze(image, truth.astype(np.uint8)))

        file = request.files.get("image")
        if file is None or file.filename == "":
            return jsonify(error="Please choose an image first."), 400
        if Path(file.filename).suffix.lower() not in ALLOWED:
            return jsonify(error="Please upload a TIF, PNG, JPG or BMP image."), 400
        return jsonify(mri_engine.analyze(Image.open(file.stream)))
    except UnidentifiedImageError:
        return jsonify(error="That file could not be read as an image."), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="That image is larger than 8 MB."), 413


@app.route("/health")
def health():
    return "ok"


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5003)), debug=False)