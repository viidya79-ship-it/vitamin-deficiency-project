import os, shutil, random

SRC = r"C:\Users\MADMAX\Vitamin_Project\dataset\train"
DST = r"C:\Users\MADMAX\Vitamin_Project\dataset_balanced\train"
CLASSES = ["Normal","Vitamin_A_Deficiency","Vitamin_B_Deficiency"]

os.makedirs(DST, exist_ok=True)
counts = {}
for c in CLASSES:
    src_c = os.path.join(SRC, c)
    files = [f for f in os.listdir(src_c) if f.lower().endswith((".jpg",".jpeg",".png",".webp",".bmp"))]
    counts[c] = len(files)
max_count = max(counts.values())
print("Original counts:", counts, " -> target per class:", max_count)

for c in CLASSES:
    src_c = os.path.join(SRC, c)
    dst_c = os.path.join(DST, c)
    os.makedirs(dst_c, exist_ok=True)
    files = [f for f in os.listdir(src_c) if f.lower().endswith((".jpg",".jpeg",".png",".webp",".bmp"))]
    # copy originals
    for f in files:
        shutil.copy(os.path.join(src_c,f), os.path.join(dst_c,f))
    # duplicate randomly to reach max_count
    i = 0
    while len([x for x in os.listdir(dst_c) if not x.startswith('.')]) < max_count and files:
        f = random.choice(files)
        base, ext = os.path.splitext(f)
        new_name = f"{base}_dup{i}{ext}"
        shutil.copy(os.path.join(src_c,f), os.path.join(dst_c,new_name))
        i += 1

print("✅ Balanced training set created at:", DST)
