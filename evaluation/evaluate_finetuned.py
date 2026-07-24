from model.dataloader import get_test_loader
from model.micronet import MicroNet
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BATCH_SIZE = 32
WEIGHTS_DIR = "weights"
BORDER_DATA_DIR = "dataset/border_data"
WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "micronet_border_finetuned.pth")

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

test_loader, class_names = get_test_loader(
    data_dir=BORDER_DATA_DIR, batch_size=BATCH_SIZE)
print(f"Test batches: {len(test_loader)}  |  Classes: {class_names}")

model = MicroNet(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
model.eval()
print(f"Loaded weights from {WEIGHTS_PATH}")

n_classes = len(class_names)
confusion = torch.zeros(n_classes, n_classes, dtype=torch.int64)
correct, total = 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        for t, p in zip(labels.view(-1), preds.view(-1)):
            confusion[t.long(), p.long()] += 1

overall_acc = correct / total * 100
print(
    f"\n=== FINETUNED model accuracy on border_data/test: {overall_acc:.1f}% ({correct}/{total}) ===\n")

print("Per-class accuracy (recall):")
for i, name in enumerate(class_names):
    class_total = confusion[i].sum().item()
    class_correct = confusion[i, i].item()
    acc = (class_correct / class_total *
           100) if class_total > 0 else float("nan")
    print(f"  {name:8s}: {acc:5.1f}%  ({class_correct}/{class_total})")

print("\nConfusion matrix (rows=true, cols=predicted):")
header = "        " + "".join(f"{n:>10s}" for n in class_names)
print(header)
for i, name in enumerate(class_names):
    row = "".join(f"{confusion[i, j].item():>10d}" for j in range(n_classes))
    print(f"{name:8s}{row}")
