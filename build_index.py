# build_index.py - run on server or locally to create embed_index.npz
import os, numpy as np, json
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image

TRAIN_DIR = "dataset/train"  # ensure dataset is in repo if you intend to run on server

backbone = MobileNetV2(input_shape=(224,224,3), include_top=False, pooling="avg", weights="imagenet")

classes = sorted([d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR,d))])
paths, labels, embeds = [], [], []

def embed_one(p):
    img = image.load_img(p, target_size=(224,224))
    x = image.img_to_array(img)[None,...]
    x = preprocess_input(x)
    return backbone.predict(x, verbose=0)[0]

for ci, cls in enumerate(classes):
    for fname in os.listdir(os.path.join(TRAIN_DIR, cls)):
        if fname.lower().endswith((".jpg",".jpeg",".png")):
            p = os.path.join(TRAIN_DIR, cls, fname)
            e = embed_one(p)
            paths.append(p); labels.append(ci); embeds.append(e)

embeds = np.stack(embeds).astype("float32")
labels = np.array(labels, dtype=int)
np.savez("embed_index.npz", embeds=embeds, labels=labels, classes=np.array(classes))
with open("labels.json","w") as f: json.dump(classes, f)
print("Saved embed_index.npz")
