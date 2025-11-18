import os, random, shutil

BASE = r"C:\Users\MADMAX\Vitamin_Project\dataset"
TRAIN = os.path.join(BASE, "train")
VAL   = os.path.join(BASE, "val")
CLASSES = ["Normal","Vitamin_A_Deficiency","Vitamin_B_Deficiency"]
PER_CLASS = 3  # target minimum in val

for cls in CLASSES:
    vdir = os.path.join(VAL, cls)
    tdir = os.path.join(TRAIN, cls)
    os.makedirs(vdir, exist_ok=True)
    val_files = [f for f in os.listdir(vdir) if f.lower().endswith((".jpg",".jpeg",".png",".webp",".bmp"))]
    need = max(0, PER_CLASS - len(val_files))
    if need > 0:
        train_files = [f for f in os.listdir(tdir) if f.lower().endswith((".jpg",".jpeg",".png",".webp",".bmp"))]
        random.shuffle(train_files)
        for i, f in enumerate(train_files[:need]):
            src = os.path.join(tdir, f)
            name, ext = os.path.splitext(f)
            dst = os.path.join(vdir, f if f not in val_files else f"{name}_valcopy{i}{ext}")
            shutil.copy(src, dst)
        print(f"{cls}: added {need} to val (now at least {PER_CLASS})")
    else:
        print(f"{cls}: already has {len(val_files)} in val")
print("✅ Done. Rerun your evaluation.")
