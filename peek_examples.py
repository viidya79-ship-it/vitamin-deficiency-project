import os, itertools
base = r"C:\Users\MADMAX\Vitamin_Project\dataset\train"
for c in ["Normal","Vitamin_A_Deficiency","Vitamin_B_Deficiency"]:
    p = os.path.join(base, c)
    print(f"\n{c} samples:")
    if not os.path.exists(p): 
        print("  (folder missing)")
        continue
    for f in itertools.islice((x for x in os.listdir(p) if not x.startswith(".")), 5):
        print("  ", f)
