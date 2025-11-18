import os, json, numpy as np, tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = tf.keras.models.load_model("vitamin_model.keras")
with open("labels.json") as f: class_names = json.load(f)

BASE = r"C:\Users\MADMAX\Vitamin_Project\dataset\train"

def pred_one(path):
    img = image.load_img(path, target_size=(224,224))
    x = image.img_to_array(img); x = np.expand_dims(x,0); x = preprocess_input(x)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_names[idx], [float(p) for p in probs]

totals = {c:0 for c in class_names}
correct = {c:0 for c in class_names}

for true_cls in class_names:
    folder = os.path.join(BASE, true_cls)
    if not os.path.exists(folder): 
        print(f"Missing folder: {folder}")
        continue
    files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png",".webp",".bmp"))]
    print(f"\nChecking {true_cls} ({len(files)} images):")
    for f in files[:10]:  # check up to 10 per class
        p = os.path.join(folder, f)
        pred, probs = pred_one(p)
        print(f"  {f:30s} -> {pred}  " + ", ".join(f"{n}:{p*100:.1f}%" for n,p in zip(class_names, probs)))
        totals[true_cls]+=1
        if pred==true_cls: correct[true_cls]+=1

print("\nPer-class training accuracy on first 10 files each:")
for c in class_names:
    n = totals[c]
    acc = (correct[c]/n*100) if n else 0
    print(f"  {c:25s}: {acc:.1f}% ({correct[c]}/{n})")
