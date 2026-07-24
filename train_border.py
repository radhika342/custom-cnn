from model.dataloader import get_loaders
from model.micronet import MicroNet
import os
import sys
import time
import json
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EPOCHS = 20
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 5
LOG_DIR = "logs"
WEIGHTS_DIR = "weights"

COCO_DATA_DIR = "dataset/split"   \

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(WEIGHTS_DIR, exist_ok=True)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

train_loader, val_loader, _ = get_loaders(
    data_dir=COCO_DATA_DIR, train_subdir="train_augmented_coco", batch_size=BATCH_SIZE)
print(f"[COCO phase] Train batches : {len(train_loader)}")
print(f"[COCO phase] Val   batches : {len(val_loader)}")

model = MicroNet(num_classes=3).to(DEVICE)

# class_to_idx: animal=0, human=1, vehicle=2
class_weights = torch.tensor([1.0, 2.0, 1.0]).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


def run_epoch(loader, training=True):
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total * 100


history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_loss = float("inf")
patience_count = 0
best_epoch = 0

print("\nTraining on augmented COCO")
print(f"{'Epoch':>6}  {'T-Loss':>8}  {'T-Acc':>7}  {'V-Loss':>8}  {'V-Acc':>7}  {'':>6}")

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    train_loss, train_acc = run_epoch(train_loader, training=True)
    val_loss, val_acc = run_epoch(val_loader, training=False)
    scheduler.step()
    elapsed = time.time() - t0

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    tag = ""
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        patience_count = 0
        torch.save(model.state_dict(), os.path.join(
            WEIGHTS_DIR, "micronet_coco.pth"))
        tag = "  saved"
    else:
        patience_count += 1
        if patience_count >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"{epoch:>6}  {train_loss:>8.4f}  {train_acc:>6.2f}%  "
          f"{val_loss:>8.4f}  {val_acc:>6.2f}%  {elapsed:>4.1f}s{tag}")

with open(os.path.join(LOG_DIR, "history_coco.json"), "w") as f:
    json.dump(history, f, indent=2)

print(
    f"\nBest epoch {best_epoch}, val_loss={best_val_loss:.4f}")
print("Saved to: weights/micronet_coco.pth")
