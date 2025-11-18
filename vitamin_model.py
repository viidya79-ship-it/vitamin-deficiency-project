import os, json, tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from datetime import datetime

# -------- Paths --------
BASE_DIR = r"C:\Users\MADMAX\Vitamin_Project\dataset"
TRAIN_DIR = r"C:\Users\MADMAX\Vitamin_Project\dataset_balanced\train"   # balanced copy
VAL_DIR   = os.path.join(BASE_DIR, "val")

# -------- Config --------
IMG_SIZE = (224, 224)
BATCH = 8
EPOCHS_HEAD = 12
EPOCHS_FT   = 12
SEED = 42

# -------- Datasets --------
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH, seed=SEED, shuffle=True)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,   image_size=IMG_SIZE, batch_size=BATCH, seed=SEED, shuffle=False)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

with open("labels.json","w") as f: json.dump(class_names, f)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# -------- Augmentation (slightly gentler) --------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.12),
    layers.RandomContrast(0.10),
    layers.RandomTranslation(0.08, 0.08),
], name="aug")

# -------- Model --------
base = MobileNetV2(input_shape=IMG_SIZE+(3,), include_top=False, weights="imagenet")
base.trainable = False

inputs = layers.Input(shape=IMG_SIZE+(3,))
x = data_augmentation(inputs)
x = preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
# lower dropout to avoid collapsing to a single class
x = layers.Dropout(0.2)(x)
# slight L2 to stabilize
outputs = layers.Dense(num_classes, activation="softmax",
                       kernel_regularizer=regularizers.l2(1e-5))(x)
model = models.Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
ckpt = f"vitamin_best_{stamp}.keras"
cbs_head = [
    EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
]

# --- Mild, fixed class weights (nudge A & B up a bit) ---
# Ensure this order matches class_names printed above: ['Normal','Vitamin_A_Deficiency','Vitamin_B_Deficiency']
# If your order differs, adjust the indexes accordingly.
cw = {0: 1.0, 1: 1.3, 2: 1.3}
print("Using class weights:", cw)

print("\n[Train] Head...")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=cbs_head, class_weight=cw, verbose=1)

# -------- Fine-tune deeper (unfreeze more layers) --------
print("\n[Train] Fine-tune...")
base.trainable = True
for layer in base.layers[:-120]:  # unfreeze last ~120 layers for more learning capacity
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

cbs_ft = [EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)]
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FT, callbacks=cbs_ft, class_weight=cw, verbose=1)

model.save("vitamin_model.keras")
print("\n✅ Saved model: vitamin_model.keras")
print("✅ Best checkpoint:", ckpt)
