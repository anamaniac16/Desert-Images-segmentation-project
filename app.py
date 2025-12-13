from flask import Flask, request, jsonify, send_file
import os
import cv2
import numpy as np

from model_loader import load_model
from inference import predict_mask

app = Flask(__name__)

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
CHECKPOINT = "checkpoints/best_model.pth"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

model = load_model(CHECKPOINT)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    image_path = os.path.join(UPLOAD_DIR, file.filename)
    file.save(image_path)

    mask = predict_mask(model, image_path)

    # Colorize mask
    color_map = {
        0: (0, 0, 0),
        1: (255, 0, 0),
        2: (0, 255, 0),
        3: (0, 0, 255),
        4: (255, 255, 0),
    }

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for cls, color in color_map.items():
        color_mask[mask == cls] = color

    output_path = os.path.join(OUTPUT_DIR, file.filename)
    cv2.imwrite(output_path, color_mask)

    return send_file(output_path, mimetype="image/png")

if __name__ == "__main__":
    app.run(debug=True)
