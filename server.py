# server.py (production-ready)
import os, io, json, numpy as np
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from flask_cors import CORS

BASE = os.path.dirname(os.path.abspath(__file__))
UPLOAD = os.path.join(BASE, "uploads"); os.makedirs(UPLOAD, exist_ok=True)
FRONTEND_DIST = os.path.join(BASE, "frontend", "dist")  # serve built front-end if present
INDEX_PATH = os.path.join(BASE, "embed_index.npz")

if not os.path.exists(INDEX_PATH):
    raise FileNotFoundError("embed_index.npz not found in repo root. Either add it or run build_index on server.")

data = np.load(INDEX_PATH, allow_pickle=True)
embeds_index = data["embeds"].astype("float32")
labels_index = data["labels"]
classes = list(data["classes"])
embeds_norm = embeds_index / (np.linalg.norm(embeds_index, axis=1, keepdims=True) + 1e-8)

backbone = MobileNetV2(input_shape=(224,224,3), include_top=False, pooling="avg", weights="imagenet")

def embed_image_from_path(path):
    img = Image.open(path).convert("RGB").resize((224,224))
    x = np.array(img).astype("float32")[None, ...]
    x = preprocess_input(x)
    return backbone.predict(x, verbose=0)[0]

def nn_predict(embedding, top_k=5):
    qn = embedding / (np.linalg.norm(embedding) + 1e-8)
    sims = embeds_norm @ qn
    idx = np.argsort(-sims)[:top_k]
    top_labels = labels_index[idx].astype(int)
    top_sims = sims[idx]
    scores = np.zeros(len(classes), dtype="float32")
    for lab, w in zip(top_labels, top_sims):
        scores[lab] += float(max(w, 0.0))
    probs = scores / (scores.sum() + 1e-8)
    pred_idx = int(np.argmax(probs)); pred_label = classes[pred_idx]
    return {"pred": pred_label, "probs": {c: float(p) for c,p in zip(classes, probs)}, "top_sims":[float(x) for x in top_sims]}

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path='')
CORS(app)

@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error":"no image provided"}), 400
    f = request.files["image"]
    fname = secure_filename(f.filename)
    path = os.path.join(UPLOAD, fname)
    f.save(path)
    try:
        emb = embed_image_from_path(path)
        res = nn_predict(emb, top_k=5)
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    if os.path.exists(os.path.join(FRONTEND_DIST, path)):
        return send_from_directory(FRONTEND_DIST, path)
    if os.path.exists(os.path.join(FRONTEND_DIST, "index.html")):
        return send_from_directory(FRONTEND_DIST, "index.html")
    return "Frontend not found", 404

if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    print("Loaded classes:", classes)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT",5000)), debug=False)
