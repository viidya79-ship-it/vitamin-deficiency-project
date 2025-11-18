import sys, json, numpy as np, tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image

IMG_PATH = sys.argv[1] if len(sys.argv) > 1 else "live.jpg"  # drop a photo named live.jpg for quick demo

# Load index
data = np.load("embed_index.npz", allow_pickle=True)
embeds_index = data["embeds"]          # shape (N, D)
labels_index = data["labels"]          # shape (N,)
classes = list(data["classes"])        # list of class names

# Feature extractor
backbone = MobileNetV2(input_shape=(224,224,3), include_top=False, weights="imagenet", pooling="avg")

def embed_one(p):
    img = image.load_img(p, target_size=(224,224))
    x = image.img_to_array(img)[None, ...]
    x = preprocess_input(x)
    return backbone.predict(x, verbose=0)[0]

# Get embedding for test image
q = embed_one(IMG_PATH)  # (D,)

# Cosine similarity to all train embeddings
# cos_sim = (q·x) / (||q||*||x||)
qn = q / (np.linalg.norm(q) + 1e-8)
xn = embeds_index / (np.linalg.norm(embeds_index, axis=1, keepdims=True) + 1e-8)
sims = xn @ qn  # (N,)

# Take top-K neighbors and do a weighted vote
K = min(5, len(sims))
idx = np.argsort(-sims)[:K]
top_labels = labels_index[idx]
top_sims = sims[idx]

# Weighted vote by similarity
scores = np.zeros(len(classes), dtype="float32")
for lab, w in zip(top_labels, top_sims):
    scores[lab] += float(w)

pred_idx = int(np.argmax(scores))
pred_label = classes[pred_idx]

# Normalize scores to pseudo-probabilities (optional)
probs = scores / (scores.sum() + 1e-8)

print(f"\n🖼 Image: {IMG_PATH}")
print(f"✅ Prediction (NN): {pred_label}")
print("Top-K neighbors:")
for i, j in enumerate(idx):
    print(f"  {i+1}. {classes[int(labels_index[j])]}  sim={sims[j]:.3f}")

print("\nClass scores (weighted by neighbors):")
for c, p in zip(classes, probs):
    print(f"  {c}: {p:.2%}")
