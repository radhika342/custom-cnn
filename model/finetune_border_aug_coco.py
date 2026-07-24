from model.dataloader import get_train_test_loaders
from model.micronet import MicroNet
import os
import sys
import time
import json
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EPOCHS = 20
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 1e-4
LOG_DIR = "logs"
WEIGHTS_DIR = "weights"

BORDER_DATA_DIR = "dataset/border_data"
COCO_WEIGHTS = os.path.join(WEIGHTS_DIR, "micronet_coco.pth")

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")


train_loader, _sanity_loader = get_train_test_loaders(
    data_dir=BORDER_DATA_DIR, train_subdir="train_augmented", batch_size=BATCH_SIZE
)
print(f"[Border phase] Train batches : {len(train_loader)}")

model = MicroNet(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load(COCO_WEIGHTS, map_location=DEVICE))
print(f"Loaded COCO-pretrained weights from {COCO_WEIGHTS}")

for name, param in model.features.named_parameters():
    if not name.startswith("6."):
        param.requires_grad = False

trainable = [p for p in model.parameters() if p.requires_grad]
print(f"Trainable params: {sum(p.numel() for p in trainable):,} "
      f"(out of {sum(p.numel() for p in model.parameters()):,} total)")

class_weights = torch.tensor([1.0, 1.0, 1.0]).to(
    DEVICE)  # removed 2x human weight

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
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


history = {"train_loss": [], "train_acc": [], "sanity_test_acc": []}

print("\n[Phase 2] Fine-tuning on real border data (fixed epochs, no early stop)")
print(f"{'Epoch':>6}  {'T-Loss':>8}  {'T-Acc':>7}  {'Sanity-TestAcc':>14}  {'':>6}")

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    train_loss, train_acc = run_epoch(train_loader, training=True)
    _, sanity_acc = run_epoch(_sanity_loader, training=False)
    scheduler.step()
    elapsed = time.time() - t0

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["sanity_test_acc"].append(sanity_acc)

    print(f"{epoch:>6}  {train_loss:>8.4f}  {train_acc:>6.2f}%  {sanity_acc:>13.2f}%")

torch.save(model.state_dict(), os.path.join(
    WEIGHTS_DIR, "micronet_border_finetuned.pth"))

with open(os.path.join(LOG_DIR, "history_border_finetune.json"), "w") as f:
    json.dump(history, f, indent=2)
