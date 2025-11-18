import os

base_dir = r"C:\Users\MADMAX\Vitamin_Project\dataset"

for split in ["train", "val"]:
    print(f"\n📂 {split.upper()} DATASET:")
    for cls in ["Normal", "Vitamin_A_Deficiency", "Vitamin_B_Deficiency"]:
        folder = os.path.join(base_dir, split, cls)
        if os.path.exists(folder):
            count = len(os.listdir(folder))
            print(f"   {cls}: {count} images")
        else:
            print(f"   {cls}: ❌ folder missing!")
