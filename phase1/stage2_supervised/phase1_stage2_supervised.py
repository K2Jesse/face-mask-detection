# ============================================================
# PHASE 1 - STAGE 2: SUPERVISED TRAINING
# ============================================================
# Scopul: Luam backbone-ul antrenat in Stage 1 (Autoencoder)
# si adaugam un classification head deasupra lui.
# Acum folosim labels (WithMask/WithoutMask) pentru a invata
# sa clasifice fetele cu/fara masca.
# Daca modelul e biased spre o clasa, aplicam class weights
# in cross entropy loss pentru a penaliza greselile.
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
                             balanced_accuracy_score, f1_score)
import seaborn as sns

# ============================================================
# CONFIGURARE PATHS
# ============================================================
BASE_DIR = Path("/home/jessica/face-mask-detection")
PRETRAIN_DIR = BASE_DIR / "data" / "pretrain_raw"
TRAIN_DIR = PRETRAIN_DIR / "Train"
VAL_DIR = PRETRAIN_DIR / "Validation"
TEST_DIR = PRETRAIN_DIR / "Test"
STAGE1_DIR = BASE_DIR / "phase1" / "stage1_unsupervised"
SAVE_DIR = BASE_DIR / "phase1" / "stage2_supervised"
LOGS_DIR = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "results"

# ============================================================
# HIPERPARAMETRI
# ============================================================
IMAGE_SIZE = 128
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4   # Mai mic decat Stage 1 - fine-tuning
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["WithMask", "WithoutMask"]
NUM_CLASSES = 2

print(f"Folosim device: {DEVICE}")

# ============================================================
# DATASET - acum CU labels (supervised)
# ============================================================
class FaceDatasetSupervised(Dataset):
    """
    Dataset cu labels pentru antrenare supervizata.
    WithMask = clasa 0
    WithoutMask = clasa 1
    """
    def __init__(self, root_dir, transform=None):
        self.image_paths = []
        self.labels = []
        self.transform = transform
        self.class_counts = {0: 0, 1: 0}

        for label, class_name in enumerate(CLASSES):
            class_dir = Path(root_dir) / class_name
            if class_dir.exists():
                for ext in ["*.jpg", "*.png", "*.jpeg"]:
                    for img_path in class_dir.glob(ext):
                        self.image_paths.append(img_path)
                        self.labels.append(label)
                        self.class_counts[label] += 1

        print(f"Date din {root_dir}:")
        print(f"  WithMask (0): {self.class_counts[0]} imagini")
        print(f"  WithoutMask (1): {self.class_counts[1]} imagini")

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
# TRANSFORMARI - cu augmentare pentru train
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.5, hue=0.2),
    transforms.RandomGrayscale(p=0.15),
    transforms.RandomPerspective(distortion_scale=0.3, p=0.3),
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
train_dataset = FaceDatasetSupervised(TRAIN_DIR, transform=train_transform)
val_dataset = FaceDatasetSupervised(VAL_DIR, transform=val_transform)
test_dataset = FaceDatasetSupervised(TEST_DIR, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                         shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                       shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=2, pin_memory=True)

# ============================================================
# CALCUL CLASS WEIGHTS pentru imbalance
# ============================================================
total = sum(train_dataset.class_counts.values())
class_weights = []
for i in range(NUM_CLASSES):
    weight = total / (NUM_CLASSES * train_dataset.class_counts[i])
    class_weights.append(weight)

class_weights = torch.FloatTensor(class_weights).to(DEVICE)
print(f"\nClass weights: WithMask={class_weights[0]:.3f}, "
      f"WithoutMask={class_weights[1]:.3f}")

# Daca weights sunt aproape egale (< 1.5x diferenta) nu e nevoie
# de penalizare - dataset e balanced
if max(class_weights) / min(class_weights) < 1.5:
    print("Dataset BALANCED - nu e nevoie de class weights")
    criterion = nn.CrossEntropyLoss()
else:
    print("Dataset IMBALANCED - aplicam class weights in loss")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

# ============================================================
# ARHITECTURA - Encoder din Stage 1 + Classification Head
# ============================================================
class EncoderFromStage1(nn.Module):
    """Encoder-ul exact din Stage 1 Autoencoder"""
    def __init__(self):
        super(EncoderFromStage1, self).__init__()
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


class ClassifierWithPretrainedBackbone(nn.Module):
    """
    Model complet: Backbone pretrained din Stage 1 +
    Classification Head nou pentru WithMask/WithoutMask.
    """
    def __init__(self, backbone):
        super(ClassifierWithPretrainedBackbone, self).__init__()
        self.backbone = backbone

        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),  # -> 256x4x4
            nn.Flatten(),                   # -> 4096
            nn.Linear(4096, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output

# ============================================================
# INITIALIZARE MODEL cu backbone pretrained
# ============================================================
print("\nIncarc backbone pretrained din Stage 1...")
backbone = EncoderFromStage1()
state_dict = torch.load(STAGE1_DIR / "pretrained_backbone.pth",
                        map_location=DEVICE)
# Adaugam prefixul "encoder." la fiecare cheie
new_state_dict = {"encoder." + k: v for k, v in state_dict.items()}
backbone.load_state_dict(new_state_dict)
print("Backbone incarcat cu succes!")

model = ClassifierWithPretrainedBackbone(backbone).to(DEVICE)
print(f"Parametri totali: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================
# OPTIMIZER - rate diferite pentru backbone vs classifier
# ============================================================
optimizer = optim.Adam([
    {'params': model.backbone.parameters(), 'lr': LEARNING_RATE * 0.1},
    {'params': model.classifier.parameters(), 'lr': LEARNING_RATE}
])

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
)

# ============================================================
# FUNCTII ANTRENARE SI EVALUARE
# ============================================================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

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
    all_preds = []
    all_labels = []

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
    """Printeaza metrici detaliate per clasa"""
    print(f"\n{'='*50}")
    print(f"METRICI - {split_name}")
    print(f"{'='*50}")

    # Per-class accuracy
    cm = confusion_matrix(labels, preds)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    for i, cls in enumerate(CLASSES):
        print(f"  Accuracy {cls}: {per_class_acc[i]*100:.2f}%")
    print(f"  Macro Accuracy: {balanced_accuracy_score(labels, preds)*100:.2f}%")

    # Classification report
    print(f"\n{classification_report(labels, preds, target_names=CLASSES)}")
    return cm


def plot_confusion_matrix(cm, title, save_path):
    """Salveaza confusion matrix ca imagine"""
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
print("INCEPEM ANTRENAREA SUPERVIZATA - PHASE 1 STAGE 2")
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
        }, SAVE_DIR / "best_supervised_model.pth")
        print(f"  ✓ Model salvat!")

# ============================================================
# GRAFICE
# ============================================================
np.save(LOGS_DIR / "phase1_stage2_train_losses.npy", np.array(train_losses))
np.save(LOGS_DIR / "phase1_stage2_val_losses.npy", np.array(val_losses))
np.save(LOGS_DIR / "phase1_stage2_train_accs.npy", np.array(train_accs))
np.save(LOGS_DIR / "phase1_stage2_val_accs.npy", np.array(val_accs))

# ============================================================
# EVALUARE FINALA PE TEST SET
# ============================================================
print("\n" + "="*60)
print("EVALUARE FINALA PE TEST SET")
print("="*60)

# Incarca cel mai bun model
checkpoint = torch.load(SAVE_DIR / "best_supervised_model.pth",
                        map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])

test_loss, test_acc, test_preds, test_labels = evaluate(
    model, test_loader, criterion, DEVICE)

cm = print_metrics(test_preds, test_labels, "TEST SET")
plot_confusion_matrix(
    cm,
    "Phase 1 Stage 2 - Confusion Matrix (Test Set)",
    RESULTS_DIR / "phase1_stage2_confusion_matrix.png"
)

print(f"\nPhase 1 Stage 2 COMPLET!")
print(f"Best Val Loss: {best_val_loss:.4f}")
print(f"Test Balanced Accuracy: {test_acc*100:.2f}%")