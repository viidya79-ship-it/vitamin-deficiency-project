import os
base = r"C:\Users\MADMAX\Vitamin_Project\dataset"

for split in ["train", "val"]:
    print("\n", split.upper())
    for c in ["Normal","Vitamin_A_Deficiency","Vitamin_B_Deficiency"]:
        p = os.path.join(base, split, c)
        exists = os.path.exists(p)
        print(f"{c:25s} ->", "MISSING" if not exists else f"{len(os.listdir(p))} images")

print("\nNOTE: Folder names must be EXACTLY these three (case/underscore must match).")
