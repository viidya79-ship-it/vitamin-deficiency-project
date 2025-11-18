import os, json, numpy as np, tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from collections import defaultdict

MODEL = "vitamin_model.keras"
VAL_DIR = r"C:\Users\MADMAX\Vitamin_Project\dataset\val"

model = tf.keras.models.load_model(MODEL)
with open("labels.json") as f: classes = json.load(f)
idx_of = {c:i for i,c in enumerate(classes)}
cm = np.zeros((len(classes), len(classes)), dtype=int)
counts = defaultdict(int)
correct = defaultdict(int)

def predict_one(p):
    img = image.load_img(p, target_size=(224,224))
    x = image.img_to_array(img); x = np.expand_dims(x,0); x = preprocess_input(x)
    probs = model.predict(x, verbose=0)[0]
    return int(np.argmax(probs))

for true_c in classes:
    folder = os.path.join(VAL_DIR, true_c)
    files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png",".webp",".bmp"))]
    for f in files:
        pred = predict_one(os.path.join(folder,f))
        cm[idx_of[true_c], pred] += 1
        counts[true_c]+=1
        if classes[pred]==true_c: correct[true_c]+=1

print("\nPer-class accuracy on VAL:")
for c in classes:
    n = counts[c]
    acc = (correct[c]/n*100) if n else 0
    print(f"  {c:25s}: {acc:.1f}% ({correct[c]}/{n})")

print("\nConfusion matrix (rows=true, cols=pred):")
print("          " + "  ".join(f"{c[:6]:>6s}" for c in classes))
for i, rc in enumerate(classes):
    row = "  ".join(f"{cm[i,j]:6d}" for j in range(len(classes)))
    print(f"{rc[:6]:>6s}  {row}")
