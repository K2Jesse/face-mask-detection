# ============================================================
# PHASE 2 - STAGE 2: FINE-TUNING CU BACKBONE UNFROZEN
# ============================================================
# Scopul: Luam modelul din Stage 1 (frozen) si DEZGHETAM
# backbone-ul. Acum TOT modelul se antreneaza impreuna.
# Backbone-ul se poate adapta la noul dataset (mask/no-mask).
# Folosim learning rate foarte mic pentru backbone ca sa nu
# distrugem ce a invatat in Phase 1.
# ============================================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import (confusion_matrix, classification_report,
                             balanced_accuracy_score)
import seaborn as sns

# ============================================================
# CONFIGURARE PATHS
# ============================================================
BASE_DIR = Path("/home/jessica/face-mask-detection")
ROBOFLOW_DIR = BASE_DIR / "Mask-Wearing-1"
STAGE1_PRETRAIN = BASE_DIR / "phase1" / "stage1_unsupervised"
STAGE1_FROZEN = BASE_DIR / "phase2" / "stage1_frozen"
SAVE_DIR = BASE_DIR / "phase2" / "stage2_unfrozen"
LOGS_DIR = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "results"

# ============================================================
# HIPERPARAMETRI
# ============================================================
IMAGE_SIZE = 128
BATCH_SIZE = 16
NUM_EPOCHS = 100
LR_BACKBONE = 1e-5    # Foarte mic pentru backbone — nu distrugem Phase 1
LR_CLASSIFIER = 1e-4  # Normal pentru classifier
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["mask", "no-mask"]
NUM_CLASSES = 2

print(f"Folosim device: {DEVICE}")

# ============================================================
# DATASET
# ============================================================
class RoboflowDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transform=None):
        self.image_paths = []
        self.labels = []
        self.transform = transform
        self.class_counts = {0: 0, 1: 0}

        images_dir = Path(images_dir)
        labels_dir = Path(labels_dir)

        for img_path in sorted(list(images_dir.glob("*.jpg")) +
                               list(images_dir.glob("*.png")) +
                               list(images_dir.glob("*.jpeg"))):
            label_path = labels_dir / (img_path.stem + ".txt")
            if label_path.exists():
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                if lines:
                    class_id = int(lines[0].split()[0])
                    self.image_paths.append(img_path)
                    self.labels.append(class_id)
                    self.class_counts[class_id] = \
                        self.class_counts.get(class_id, 0) + 1

        print(f"Date din {images_dir}:")
        for cls_id, cls_name in enumerate(CLASSES):
            print(f"  {cls_name} ({cls_id}): "
                  f"{self.class_counts.get(cls_id, 0)} imagini")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# ============================================================
# TRANSFORMARI
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                          saturation=0.2, hue=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

# ============================================================
# INCARCA DATELE
# ============================================================
train_dataset = RoboflowDataset(
    ROBOFLOW_DIR / "train" / "images",
    ROBOFLOW_DIR / "train" / "labels",
    transform=train_transform
)
val_dataset = RoboflowDataset(
    ROBOFLOW_DIR / "valid" / "images",
    ROBOFLOW_DIR / "valid" / "labels",
    transform=val_transform
)
test_dataset = RoboflowDataset(
    ROBOFLOW_DIR / "test" / "images",
    ROBOFLOW_DIR / "test" / "labels",
    transform=val_transform
)

# Weighted sampler pentru imbalance
sample_weights = []
for label in train_dataset.labels:
    total = sum(train_dataset.class_counts.values())
    weight = total / (NUM_CLASSES * train_dataset.class_counts[label])
    sample_weights.append(weight)
sample_weights = torch.FloatTensor(sample_weights)
sampler = torch.utils.data.WeightedRandomSampler(
    sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                         sampler=sampler, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                       shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=2, pin_memory=True)

# ============================================================
# CALCUL CLASS WEIGHTS
# ============================================================
total = sum(train_dataset.class_counts.values())
class_weights = []
for i in range(NUM_CLASSES):
    count = train_dataset.class_counts.get(i, 1)
    weight = total / (NUM_CLASSES * count)
    class_weights.append(weight)
class_weights = torch.FloatTensor(class_weights).to(DEVICE)

ratio = max(class_weights) / min(class_weights)
if ratio > 1.5:
    print(f"\nDataset IMBALANCED (ratio {ratio:.1f}x) "
          f"— aplicam class weights")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
else:
    print(f"\nDataset BALANCED — CrossEntropyLoss fara weights")
    criterion = nn.CrossEntropyLoss()

# ============================================================
# ARHITECTURA - Aceeasi ca Stage 1 dar UNFROZEN
# ============================================================
class EncoderBackbone(nn.Module):
    def __init__(self):
        super(EncoderBackbone, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x):
        return self.encoder(x)


class UnfrozenClassifier(nn.Module):
    """
    Model complet UNFROZEN.
    Backbone + Classifier se antreneaza impreuna.
    Backbone primeste LR foarte mic (1e-5) ca sa nu
    distruga trasaturile invatate in Phase 1.
    """
    def __init__(self, backbone):
        super(UnfrozenClassifier, self).__init__()
        self.backbone = backbone

        # DEZGHETAM tot backbone-ul
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone UNFROZEN — tot modelul se antreneaza")

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(4096, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output

    def count_trainable(self):
        trainable = sum(p.numel() for p in self.parameters()
                       if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total

# ============================================================
# INITIALIZARE MODEL
# ============================================================
print("\nIncarc backbone pretrained din Phase 1 Stage 1...")
backbone = EncoderBackbone()
state_dict = torch.load(
    STAGE1_PRETRAIN / "pretrained_backbone.pth",
    map_location=DEVICE
)
new_state_dict = {"encoder." + k: v for k, v in state_dict.items()}
backbone.load_state_dict(new_state_dict)
print("Backbone incarcat cu succes!")

model = UnfrozenClassifier(backbone).to(DEVICE)
trainable, total = model.count_trainable()
print(f"Parametri totali: {total:,}")
print(f"Parametri antrenabili: {trainable:,} ({trainable/total*100:.1f}%)")

# ============================================================
# INCARCAM WEIGHTS DIN STAGE 1 FROZEN pentru classifier
# ============================================================
# print("\nIncarc weights classifier din Stage 1 Frozen...")
# frozen_checkpoint = torch.load(
#     STAGE1_FROZEN / "best_frozen_model.pth",
#     map_location=DEVICE
# )

# # Incarcam doar classifier weights din Stage 1
# frozen_state = frozen_checkpoint['model_state_dict']
# classifier_state = {k.replace('classifier.', ''): v
#                    for k, v in frozen_state.items()
#                    if k.startswith('classifier.')}
# model.classifier.load_state_dict(classifier_state)
# print("Classifier weights incarcate din Stage 1!")

print("Classifier porneste cu weights fresh pentru Stage 2!")

# ============================================================
# OPTIMIZER - learning rates diferite backbone vs classifier
# ============================================================
optimizer = optim.Adam([
    {'params': model.backbone.parameters(), 'lr': LR_BACKBONE},
    {'params': model.classifier.parameters(), 'lr': LR_CLASSIFIER}
])

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=8
)

# ============================================================
# FUNCTII ANTRENARE SI EVALUARE
# ============================================================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    return avg_loss, balanced_acc


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    return avg_loss, balanced_acc, all_preds, all_labels


def print_metrics(preds, labels, split_name=""):
    print(f"\n{'='*50}")
    print(f"METRICI - {split_name}")
    print(f"{'='*50}")
    cm = confusion_matrix(labels, preds)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    for i, cls in enumerate(CLASSES):
        print(f"  Accuracy {cls}: {per_class_acc[i]*100:.2f}%")
    print(f"  Macro Accuracy: "
          f"{balanced_accuracy_score(labels, preds)*100:.2f}%")
    print(f"\n{classification_report(labels, preds, target_names=CLASSES)}")
    return cm


def plot_confusion_matrix(cm, title, save_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion matrix salvata: {save_path}")

# ============================================================
# ANTRENARE PRINCIPALA
# ============================================================
print("\n" + "="*60)
print("INCEPEM FINE-TUNING — PHASE 2 STAGE 2 (UNFROZEN)")
print("="*60)

train_losses, val_losses = [], []
train_accs, val_accs = [], []
best_val_loss = float('inf')

for epoch in range(NUM_EPOCHS):
    print(f"\nEpoca {epoch+1}/{NUM_EPOCHS}")
    print("-" * 40)

    train_loss, train_acc = train_epoch(
        model, train_loader, optimizer, criterion, DEVICE)
    val_loss, val_acc, val_preds, val_labels = evaluate(
        model, val_loader, criterion, DEVICE)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    scheduler.step(val_loss)

    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
    print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'val_acc': val_acc,
        }, SAVE_DIR / "best_unfrozen_model.pth")
        print(f"  ✓ Model salvat!")

# ============================================================
# GRAFICE COMBINATE — toate stage-urile
# ============================================================
# Incarca datele din stage-urile anterioare
p1s1_tl = np.load(LOGS_DIR / "phase1_stage1_train_losses.npy")
p1s1_vl = np.load(LOGS_DIR / "phase1_stage1_val_losses.npy")

p1s2_tl = np.load(LOGS_DIR / "phase1_stage2_train_losses.npy")
p1s2_vl = np.load(LOGS_DIR / "phase1_stage2_val_losses.npy")
p1s2_ta = np.load(LOGS_DIR / "phase1_stage2_train_accs.npy")
p1s2_va = np.load(LOGS_DIR / "phase1_stage2_val_accs.npy")

p2s1_tl = np.load(LOGS_DIR / "phase2_stage1_train_losses.npy")
p2s1_vl = np.load(LOGS_DIR / "phase2_stage1_val_losses.npy")
p2s1_ta = np.load(LOGS_DIR / "phase2_stage1_train_accs.npy")
p2s1_va = np.load(LOGS_DIR / "phase2_stage1_val_accs.npy")

# Stage-ul curent (phase2 stage2) e deja in memorie
p2s2_tl = train_losses
p2s2_vl = val_losses
p2s2_ta = train_accs
p2s2_va = val_accs

# --- POZA 1: Train Loss + Val Loss ---
plt.figure(figsize=(14, 6))

plt.plot(p1s1_tl, color="#1f77b4", linestyle="-",  linewidth=2,   label="Train Loss — Ph1-S1: Autoencoder")
plt.plot(p1s1_vl, color="#1f77b4", linestyle="--", linewidth=1.5, label="Val Loss   — Ph1-S1: Autoencoder")

plt.plot(p1s2_tl, color="#ff7f0e", linestyle="-",  linewidth=2,   label="Train Loss — Ph1-S2: Supervised")
plt.plot(p1s2_vl, color="#ff7f0e", linestyle="--", linewidth=1.5, label="Val Loss   — Ph1-S2: Supervised")

plt.plot(p2s1_tl, color="#2ca02c", linestyle="-",  linewidth=2,   label="Train Loss — Ph2-S1: Frozen")
plt.plot(p2s1_vl, color="#2ca02c", linestyle="--", linewidth=1.5, label="Val Loss   — Ph2-S1: Frozen")

plt.plot(p2s2_tl, color="#d62728", linestyle="-",  linewidth=2,   label="Train Loss — Ph2-S2: Unfrozen")
plt.plot(p2s2_vl, color="#d62728", linestyle="--", linewidth=1.5, label="Val Loss   — Ph2-S2: Unfrozen")

plt.title("Train Loss & Validation Loss — Toate Stage-urile", fontsize=14, fontweight='bold')
plt.xlabel("Epoci", fontsize=12)
plt.ylabel("Loss", fontsize=12)
plt.legend(fontsize=9, ncol=2, framealpha=0.9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(LOGS_DIR / "all_stages_loss.png", dpi=150)
plt.close()
print("Grafic Loss salvat: all_stages_loss.png")

# --- POZA 2: Train Acc + Val Acc ---
plt.figure(figsize=(14, 6))

# Ph1-S1 nu are accuracy (autoencoder) — se sare

plt.plot([a*100 for a in p1s2_ta], color="#ff7f0e", linestyle="-",  linewidth=2,   label="Train Acc — Ph1-S2: Supervised")
plt.plot([a*100 for a in p1s2_va], color="#ff7f0e", linestyle="--", linewidth=1.5, label="Val Acc   — Ph1-S2: Supervised")

plt.plot([a*100 for a in p2s1_ta], color="#2ca02c", linestyle="-",  linewidth=2,   label="Train Acc — Ph2-S1: Frozen")
plt.plot([a*100 for a in p2s1_va], color="#2ca02c", linestyle="--", linewidth=1.5, label="Val Acc   — Ph2-S1: Frozen")

plt.plot([a*100 for a in p2s2_ta], color="#d62728", linestyle="-",  linewidth=2,   label="Train Acc — Ph2-S2: Unfrozen")
plt.plot([a*100 for a in p2s2_va], color="#d62728", linestyle="--", linewidth=1.5, label="Val Acc   — Ph2-S2: Unfrozen")

plt.title("Train Accuracy & Validation Accuracy — Toate Stage-urile", fontsize=14, fontweight='bold')
plt.xlabel("Epoci", fontsize=12)
plt.ylabel("Balanced Accuracy (%)", fontsize=12)
plt.ylim(0, 105)
plt.legend(fontsize=9, ncol=2, framealpha=0.9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(LOGS_DIR / "all_stages_accuracy.png", dpi=150)
plt.close()
print("Grafic Accuracy salvat: all_stages_accuracy.png")

# ============================================================
# EVALUARE FINALA PE TEST SET
# ============================================================
print("\n" + "="*60)
print("EVALUARE FINALA PE TEST SET")
print("="*60)

checkpoint = torch.load(
    SAVE_DIR / "best_unfrozen_model.pth", map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])

test_loss, test_acc, test_preds, test_labels = evaluate(
    model, test_loader, criterion, DEVICE)

cm = print_metrics(test_preds, test_labels, "TEST SET")
plot_confusion_matrix(
    cm,
    "Phase 2 Stage 2 (Unfrozen) - Confusion Matrix (Test Set)",
    RESULTS_DIR / "phase2_stage2_confusion_matrix.png"
)

print(f"\nPhase 2 Stage 2 COMPLET!")
print(f"Best Val Loss: {best_val_loss:.4f}")
print(f"Test Balanced Accuracy: {test_acc*100:.2f}%")
print(f"\n{'='*60}")
print(f"REZUMAT COMPLET PROIECT:")
print(f"{'='*60}")
print(f"Phase 1 Stage 1 (Autoencoder) - Best Val MSE Loss: 0.2554")
print(f"Phase 1 Stage 2 (Supervised)  - Test Balanced Acc: 99.30%")
print(f"Phase 2 Stage 1 (Frozen)      - Test Balanced Acc: 73.52%")
print(f"Phase 2 Stage 2 (Unfrozen)    - Test Balanced Acc: {test_acc*100:.2f}%")