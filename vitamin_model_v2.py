# vitamin_model_v2.py
import os, json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from datetime import datetime

# ========== CONFIG ==========
BASE_DIR = r"C:\Users\MADMAX\Vitamin_Project\dataset"   # update if different
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR   = os.path.join(BASE_DIR, "val")

IMG_SIZE   = (224, 224)
BATCH_SIZE = 8         # lower if you run out of RAM (4)
EPOCHS_HEAD = 12
EPOCHS_FT   = 10
SEED = 42

# ========== SANITY: print counts ==========
def count_images(folder):
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    return len([f for f in os.listdir(folder) if f.lower().endswith(exts)]) if os.path.exists(folder) else 0

print("Dataset counts (train / val):")
classes = ["Normal", "Vitamin_B12_Deficiency", "Vitamin_D_Deficiency", "Vitamin_C_Deficiency"]
for c in classes:
    t = os.path.join(TRAIN_DIR, c); v = os.path.join(VAL_DIR, c)
    print(f" - {c:25s} : train={count_images(t):3d}  val={count_images(v):3d}")

# ========== DATASETS ==========
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED, shuffle=True
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED, shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("\nClasses detected by loader:", class_names)

# save labels for prediction script
with open("labels.json", "w") as f:
    json.dump(class_names, f)

# performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# ========== AUGMENTATION ==========
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.12),
    layers.RandomContrast(0.10),
    layers.RandomTranslation(0.08, 0.08),
], name="data_augmentation")

# ========== MODEL BUILD ==========
base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base_model.trainable = False   # freeze backbone for head training

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(inputs, outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# ========== CALLBACKS ==========
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
ckpt_head = f"vitamin_head_{stamp}.keras"
callbacks_head = [
    EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ModelCheckpoint(ckpt_head, monitor="val_accuracy", save_best_only=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
]

# ========== TRAIN HEAD ==========
print("\n>>> Training head (backbone frozen)...")
history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    callbacks=callbacks_head,
    verbose=1
)

# ========== FINE-TUNING ==========
print("\n>>> Fine-tuning: unfreeze last layers of backbone ...")
base_model.trainable = True
# unfreeze last N layers (experiment with 80-120 for small datasets)
for layer in base_model.layers[:-80]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

ckpt_ft = f"vitamin_ft_{stamp}.keras"
callbacks_ft = [EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
                ModelCheckpoint(ckpt_ft, monitor="val_accuracy", save_best_only=True)]

history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FT,
    callbacks=callbacks_ft,
    verbose=1
)

# ========== SAVE FINAL MODEL ==========
final_path = "vitamin_model_v2.keras"
model.save(final_path)
print(f"\nSaved final model to: {final_path}")
print(f"Head checkpoint: {ckpt_head}")
print(f"Fine-tune checkpoint: {ckpt_ft}")
