import os
train_bal = r"C:\Users\MADMAX\Vitamin_Project\dataset_balanced\train"
val_orig  = r"C:\Users\MADMAX\Vitamin_Project\dataset\val"
for root in [train_bal, val_orig]:
    print("\nCHECKING:", root)
    for c in ["Normal","Vitamin_A_Deficiency","Vitamin_B_Deficiency"]:
        p = os.path.join(root, c)
        n = len([f for f in os.listdir(p) if f.lower().endswith((".jpg",".jpeg",".png",".webp",".bmp"))]) if os.path.exists(p) else 0
        print(f"  {c:25s} -> {n}")
