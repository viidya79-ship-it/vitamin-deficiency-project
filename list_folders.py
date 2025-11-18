import os

base = r"C:\Users\MADMAX\Vitamin_Project\dataset\train"

print("TRAIN subfolders found:")
for name in os.listdir(base):
    p = os.path.join(base, name)
    if os.path.isdir(p):
        print(f"- '{name}'")
