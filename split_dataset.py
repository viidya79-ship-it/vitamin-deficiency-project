import os
import shutil
import random

# Paths
base_dir = r"C:\Users\MADMAX\Vitamin_Project\dataset"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

# Make sure val folders exist
for cls in ["Normal", "Vitamin_A_Deficiency", "Vitamin_B_Deficiency"]:
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

# Split ratio (80% train, 20% val)
split_ratio = 0.8  

for cls in ["Normal", "Vitamin_A_Deficiency", "Vitamin_B_Deficiency"]:
    cls_path = os.path.join(train_dir, cls)  # currently all images are here
    images = os.listdir(cls_path)
    random.shuffle(images)

    split_point = int(len(images) * split_ratio)
    val_imgs = images[split_point:]  # last 20%

    # Copy val images
    for img in val_imgs:
        src = os.path.join(cls_path, img)
        dst = os.path.join(val_dir, cls, img)
        shutil.copy(src, dst)

print("✅ Dataset split into train and val successfully (copied, not moved)!")
