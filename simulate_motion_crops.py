import os
import random
from PIL import Image, ImageFilter, ImageEnhance
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")
SIM_DIR = os.path.join(BASE_DIR, "dataset", "motion_sim")

for cls in ["human", "animal", "vehicle"]:
    os.makedirs(os.path.join(SIM_DIR, cls), exist_ok=True)

TARGET_SIZE = (96, 96)
AUGMENT_MULT = 3      # generate 3 simulated crops per original crop

random.seed(42)


def simulate_motion_crop(img):

    w, h = img.size

    # 1. Random crop (simulate mis-aligned motion box)
    max_shift = int(w * 0.15)
    left = random.randint(0, max_shift)
    top = random.randint(0, max_shift)
    right = random.randint(w - max_shift, w)
    bot = random.randint(h - max_shift, h)
    img = img.crop((left, top, right, bot)).resize(TARGET_SIZE, Image.BILINEAR)

    # 2. Random brightness / contrast (simulate lighting variation)
    if random.random() < 0.6:
        factor = random.uniform(0.6, 1.4)
        img = ImageEnhance.Brightness(img).enhance(factor)
    if random.random() < 0.5:
        factor = random.uniform(0.7, 1.3)
        img = ImageEnhance.Contrast(img).enhance(factor)

    # 3. Occasional blur (simulate motion blur or low-res camera)
    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(
            radius=random.uniform(0.5, 1.5)))

    # 4. Random horizontal flip
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # 5. Random grayscale (simulate IR / night camera)
    if random.random() < 0.15:
        img = img.convert("L").convert("RGB")

    # 6. Random erasing patch (simulate partial occlusion)
    if random.random() < 0.25:
        img_arr = list(img.getdata())
        ew = random.randint(10, 25)
        eh = random.randint(10, 25)
        ex = random.randint(0, 96 - ew)
        ey = random.randint(0, 96 - eh)
        fill = (random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255))
        img = img.copy()
        for py in range(ey, ey + eh):
            for px in range(ex, ex + ew):
                img.putpixel((px, py), fill)

    return img


counters = {"human": 0, "animal": 0, "vehicle": 0}

for cls in ["human", "animal", "vehicle"]:
    src_dir = os.path.join(RAW_DIR, cls)
    dst_dir = os.path.join(SIM_DIR, cls)
    files = sorted(os.listdir(src_dir))

    print(
        f"\nProcessing [{cls}] — {len(files)} source crops x {AUGMENT_MULT} = {len(files)*AUGMENT_MULT} simulated crops ...")

    for fname in tqdm(files):
        if not fname.lower().endswith(".jpg"):
            continue
        src_path = os.path.join(src_dir, fname)
        stem = os.path.splitext(fname)[0]

        try:
            img = Image.open(src_path).convert("RGB")
        except Exception:
            continue

        # Also copy the original (clean) crop
        img.save(os.path.join(dst_dir, f"{stem}_orig.jpg"), quality=92)
        counters[cls] += 1

        for i in range(AUGMENT_MULT):
            aug = simulate_motion_crop(img)
            aug.save(os.path.join(dst_dir, f"{stem}_sim{i}.jpg"), quality=92)
            counters[cls] += 1


for cls in ["human", "animal", "vehicle"]:
    print(f"  {cls:<8}: {counters[cls]:>6} crops")
total = sum(counters.values())
print(f"  TOTAL   : {total:>6} crops saved to dataset/motion_sim/")
print(f"\n  Class balance check:")
for cls in ["human", "animal", "vehicle"]:
    pct = counters[cls] / total * 100
    print(f"    {cls:<8}: {pct:.1f}%")
