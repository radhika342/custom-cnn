import os
import json
from PIL import Image
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "dataset", "coco_raw", "images", "val2017")
ANNOT_FILE = os.path.join(BASE_DIR, "dataset", "coco_raw", "annotations",
                          "annotations", "instances_val2017.json")
OUT_DIR = os.path.join(BASE_DIR, "dataset", "raw")

for cls in ["human", "animal", "vehicle"]:
    os.makedirs(os.path.join(OUT_DIR, cls), exist_ok=True)

# Category mapping
CLASS_MAP = {
    "person": "human",
    "cat": "animal", "dog": "animal", "horse": "animal",
    "cow": "animal", "elephant": "animal", "bear": "animal",
    "zebra": "animal", "giraffe": "animal", "sheep": "animal",
    "bird": "animal",
    "car": "vehicle", "truck": "vehicle", "bus": "vehicle",
    "motorcycle": "vehicle", "bicycle": "vehicle", "airplane": "vehicle",
    "boat": "vehicle", "train": "vehicle",
}

MIN_SIZE = 40    # minimum width and height in pixels
TARGET_SIZE = (96, 96)

print("Loading COCO annotations ...")
with open(ANNOT_FILE) as f:
    coco = json.load(f)

id_to_filename = {img["id"]: img["file_name"] for img in coco["images"]}
id_to_catname = {cat["id"]: cat["name"] for cat in coco["categories"]}

print(f"  Annotations loaded: {len(coco['annotations'])} total bounding boxes")

# Extract crops
counters = {"human": 0, "animal": 0, "vehicle": 0, "skipped": 0}
opened_cache = {}

print("\nExtracting crops ...")
for ann in tqdm(coco["annotations"]):
    cat_name = id_to_catname.get(ann["category_id"], "")
    cls = CLASS_MAP.get(cat_name)
    if cls is None:
        counters["skipped"] += 1
        continue

    x, y, w, h = [int(v) for v in ann["bbox"]]

    # Skip tiny boxes
    if w < MIN_SIZE or h < MIN_SIZE:
        counters["skipped"] += 1
        continue

    img_file = id_to_filename[ann["image_id"]]
    img_path = os.path.join(IMAGES_DIR, img_file)

    if img_file not in opened_cache:
        try:
            opened_cache[img_file] = Image.open(img_path).convert("RGB")
        except Exception:
            counters["skipped"] += 1
            continue

        if len(opened_cache) > 200:
            oldest = next(iter(opened_cache))
            del opened_cache[oldest]

    img = opened_cache[img_file]
    iw, ih = img.size

    # Clamp box to image bounds
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(iw, x + w)
    y2 = min(ih, y + h)

    if (x2 - x1) < MIN_SIZE or (y2 - y1) < MIN_SIZE:
        counters["skipped"] += 1
        continue

    crop = img.crop((x1, y1, x2, y2)).resize(TARGET_SIZE, Image.BILINEAR)

    out_name = f"{cls}_{ann['id']:07d}.jpg"
    crop.save(os.path.join(OUT_DIR, cls, out_name), quality=92)
    counters[cls] += 1


print(f"  human   : {counters['human']:>5} crops")
print(f"  animal  : {counters['animal']:>5} crops")
print(f"  vehicle : {counters['vehicle']:>5} crops")
print(f"  skipped : {counters['skipped']:>5} (too small or unmapped category)")
total = counters['human'] + counters['animal'] + counters['vehicle']
print(f"  TOTAL   : {total:>5} crops saved to dataset/raw/")
