import os
import urllib.request
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COCO_DIR = os.path.join(BASE_DIR, "dataset", "coco_raw")
os.makedirs(COCO_DIR, exist_ok=True)

IMAGES_DIR = os.path.join(COCO_DIR, "images")
ANNOT_DIR = os.path.join(COCO_DIR, "annotations")
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(ANNOT_DIR,  exist_ok=True)

URLS = {
    "val2017_images": "http://images.cocodataset.org/zips/val2017.zip",
    "val2017_annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}


def download_and_extract(name, url, extract_to):
    zip_path = os.path.join(COCO_DIR, f"{name}.zip")

    if not os.path.exists(zip_path):
        print(f"\n[Downloading] {name} ...")

        def progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            pct = downloaded * 100 / total_size
            print(
                f"  {pct:.1f}%  ({downloaded//1_000_000}MB / {total_size//1_000_000}MB)", end="\r")
        urllib.request.urlretrieve(url, zip_path, reporthook=progress)
        print(f"\n[Done] {name} downloaded.")
    else:
        print(f"[Skip] {name} zip already exists.")

    print(f"[Extracting] {name} ...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_to)
    print(f"[Done] {name} extracted.")


download_and_extract("val2017_images",
                     URLS["val2017_images"],      IMAGES_DIR)
download_and_extract("val2017_annotations",
                     URLS["val2017_annotations"], ANNOT_DIR)

# Quick check
img_count = len(os.listdir(os.path.join(IMAGES_DIR, "val2017")))
annot_file = os.path.join(ANNOT_DIR, "annotations", "instances_val2017.json")
print(f"\n  Images found   : {img_count}")
print(
    f"  Annotation file: {'EXISTS' if os.path.exists(annot_file) else 'MISSING'}")
