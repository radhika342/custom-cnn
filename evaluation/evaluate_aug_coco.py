import os
import sys
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model.micronet import MicroNet

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IMG_SIZE = 96
BATCH_SIZE = 32
WEIGHTS_PATH = os.path.join("weights", "micronet_coco.pth")
# all 50 originals, unsplit
BORDER_RAW_DIR = os.path.join("dataset", "border_data", "raw")
CLASS_NAMES = ["animal", "human", "vehicle"]

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

eval_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

ds = datasets.ImageFolder(root=BORDER_RAW_DIR, transform=eval_transforms)
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"Evaluating COCO-only baseline on {len(ds)} real border images "
      f"(classes: {ds.classes})")

model = MicroNet(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
model.eval()

n_classes = len(CLASS_NAMES)
confusion = torch.zeros(n_classes, n_classes, dtype=torch.int64)
correct, total = 0, 0

with torch.no_grad():
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        for t, p in zip(labels.view(-1), preds.view(-1)):
            confusion[t.long(), p.long()] += 1

overall_acc = correct / total * 100
print(f"\n=== COCO-only BASELINE accuracy on all 50 border images: "
      f"{overall_acc:.1f}% ({correct}/{total}) ===\n")

print("Per-class accuracy (recall):")
for i, name in enumerate(CLASS_NAMES):
    class_total = confusion[i].sum().item()
    class_correct = confusion[i, i].item()
    acc = (class_correct / class_total *
           100) if class_total > 0 else float("nan")
    print(f"  {name:8s}: {acc:5.1f}%  ({class_correct}/{class_total})")
