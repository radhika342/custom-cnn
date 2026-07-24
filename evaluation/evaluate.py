import time
from model.dataloader import get_loaders
from model.micronet import MicroNet
import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(BASE_DIR, "weights", "micronet_best.pth")
OUT_DIR = os.path.join(BASE_DIR, "evaluation")
os.makedirs(OUT_DIR, exist_ok=True)

CLASSES = ["animal", "human", "vehicle"]
DEVICE = torch.device("cpu")

model = MicroNet(num_classes=3)
model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
model.eval()
print(f"Loaded weights from {WEIGHTS}")

_, _, test_loader = get_loaders(batch_size=64)
print(f"Test batches: {len(test_loader)}  "
      f"(~{len(test_loader)*64} samples)\n")


all_preds = []
all_labels = []
all_probs = []
total_time = 0.0
total_imgs = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)

        t0 = time.perf_counter()
        logits = model(images)
        elapsed = time.perf_counter() - t0

        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

        total_time += elapsed
        total_imgs += images.size(0)

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

# Metrics
acc = accuracy_score(all_labels, all_preds) * 100
ms_per_image = (total_time / total_imgs) * 1000

print("Overall metrics")
print(f"  Test accuracy      : {acc:.2f}%")
print(f"  Total test samples : {total_imgs}")
print(f"  Total infer time   : {total_time*1000:.1f} ms")
print(f"  Avg per image      : {ms_per_image:.3f} ms/crop")

print("\nPer-class report")
report = classification_report(
    all_labels, all_preds,
    target_names=CLASSES,
    digits=4
)
print(report)

with open(os.path.join(OUT_DIR, "classification_report.txt"), "w") as f:
    f.write(f"Test Accuracy: {acc:.2f}%\n")
    f.write(f"Avg inference time: {ms_per_image:.3f} ms/crop\n\n")
    f.write(report)

cm = confusion_matrix(all_labels, all_preds)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100  # row %

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES,
            ax=axes[0], linewidths=0.5)
axes[0].set_title("Confusion Matrix (counts)", fontsize=13)
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(cm_norm, annot=True, fmt=".1f", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES,
            ax=axes[1], linewidths=0.5)
axes[1].set_title("Confusion Matrix (% per actual class)", fontsize=13)
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.suptitle("MicroNet — Test Set Evaluation", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"),
            dpi=150, bbox_inches="tight")
print("Saved")
print(f"  evaluation/classification_report.txt")
print(f"  evaluation/confusion_matrix.png")


human_idx = CLASSES.index("human")   # = 1

tp = cm[human_idx, human_idx]
fn = cm[human_idx, :].sum() - tp
fp = cm[:, human_idx].sum() - tp

human_recall = tp / (tp + fn) * 100
human_precision = tp / (tp + fp) * 100
false_alarm_rate = fp / (total_imgs - cm[human_idx].sum()) * 100

print("\nSecurity-focused metrics (human class)")
print(f"  Human Recall (detection rate) : {human_recall:.2f}%")
print(f"  Human Precision               : {human_precision:.2f}%")
print(f"  False Alarm Rate              : {false_alarm_rate:.2f}%")
print(f"  Missed intruders (FN)         : {fn}")
print(f"  False alarms (FP)             : {fp}")
