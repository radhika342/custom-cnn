import os
import shutil
import random
from collections import defaultdict
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(BASE_DIR, "dataset", "raw")
SPL_DIR = os.path.join(BASE_DIR, "dataset", "split")

CLASSES = ["human", "animal", "vehicle"]
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}

for split in SPLITS:
    for cls in CLASSES:
        os.makedirs(os.path.join(SPL_DIR, split, cls), exist_ok=True)

random.seed(42)

counters = defaultdict(lambda: defaultdict(int))

for cls in CLASSES:
    src_dir = os.path.join(SIM_DIR, cls)
    files = sorted([f for f in os.listdir(src_dir) if f.endswith(".jpg")])
    random.shuffle(files)

    n = len(files)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])

    split_files = {
        "train": files[:n_train],
        "val": files[n_train: n_train + n_val],
        "test": files[n_train + n_val:]
    }

    print(f"\n[{cls}] total={n}  train={len(split_files['train'])}  "
          f"val={len(split_files['val'])}  test={len(split_files['test'])}")

    for split, flist in split_files.items():
        dst_dir = os.path.join(SPL_DIR, split, cls)
        for fname in tqdm(flist, desc=f"  copying → {split}"):
            shutil.copy2(os.path.join(src_dir, fname),
                         os.path.join(dst_dir, fname))
            counters[split][cls] += 1


print(f"  {'':10}  {'human':>7}  {'animal':>7}  {'vehicle':>7}  {'total':>7}")
for split in ["train", "val", "test"]:
    h = counters[split]["human"]
    a = counters[split]["animal"]
    v = counters[split]["vehicle"]
    print(f"  {split:<10}  {h:>7}  {a:>7}  {v:>7}  {h+a+v:>7}")

total = sum(sum(counters[s].values()) for s in SPLITS)
print(f"\n  Total files copied: {total}")
