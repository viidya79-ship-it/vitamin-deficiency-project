import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Paths
MODEL_PATH = "vitamin_model.keras"
LABELS_PATH = "labels.json"
IMG_PATH = "test_image.jpg"   # <-- change this to your image file name

# Load model & labels
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    class_names = json.load(f)

# Load and preprocess image
img = image.load_img(IMG_PATH, target_size=(224, 224))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)

# Predict
probs = model.predict(x, verbose=0)[0]
pred_idx = int(np.argmax(probs))
pred_label = class_names[pred_idx]
confidence = float(probs[pred_idx])

print(f"\n✅ Prediction: {pred_label}  (confidence: {confidence:.2%})\n")
print("Class probabilities:")
for name, p in zip(class_names, probs):
    print(f"  - {name}: {p:.2%}")
