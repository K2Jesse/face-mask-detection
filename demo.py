# ============================================================
# DEMO — Testeaza modelul pe imagini
# ============================================================
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
import random
import sys

BASE_DIR = Path("/home/jessica/face-mask-detection")
STAGE2_DIR = BASE_DIR / "phase2" / "stage2_unfrozen"
ROBOFLOW_DIR = BASE_DIR / "Mask-Wearing-1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["mask", "no-mask"]
IMAGE_SIZE = 128
NUM_CLASSES = 2

# ============================================================
# MODEL
# ============================================================
class EncoderBackbone(nn.Module):
    def __init__(self):
        super(EncoderBackbone, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
        )
    def forward(self, x):
        return self.encoder(x)

class UnfrozenClassifier(nn.Module):
    def __init__(self, backbone):
        super(UnfrozenClassifier, self).__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(4096, 512), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, NUM_CLASSES)
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))

# Incarca modelul
print("Se incarca modelul...")
backbone = EncoderBackbone()
pretrain_state = torch.load(
    BASE_DIR / "phase1/stage1_unsupervised/pretrained_backbone.pth",
    map_location=DEVICE)
new_state = {"encoder." + k: v for k, v in pretrain_state.items()}
backbone.load_state_dict(new_state)

model = UnfrozenClassifier(backbone).to(DEVICE)
checkpoint = torch.load(STAGE2_DIR / "best_unfrozen_model.pth", map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print("Model incarcat cu succes!")

# Transform
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_image(img_path, true_label=None):
    """Prezice clasa unei imagini si returneaza rezultatul"""
    image = Image.open(img_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted_class = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class].item() * 100
    return image, predicted_class, confidence, probabilities

# ============================================================
# OPTIUNEA 1 — Demo pe imagini random din test set
# ============================================================
def demo_test_set(num_images=9):
    print(f"\nOPTIUNEA 1 — Demo pe {num_images} imagini random din test set")
    print("=" * 50)

    test_images = []
    test_labels = []

    for label, class_name in enumerate(["mask", "no-mask"]):
        # Cauta folderul corect
        folder = ROBOFLOW_DIR / "test" / "images"
        labels_folder = ROBOFLOW_DIR / "test" / "labels"
        for img_path in folder.glob("*.jpg"):
            label_path = labels_folder / (img_path.stem + ".txt")
            if label_path.exists():
                with open(label_path) as f:
                    lines = f.readlines()
                if lines and int(lines[0].split()[0]) == label:
                    test_images.append(img_path)
                    test_labels.append(label)

    # Alege random
    indices = random.sample(range(len(test_images)), min(num_images, len(test_images)))

    fig, axes = plt.subplots(3, 3, figsize=(14, 14))
    fig.suptitle("Demo — Predictii model pe test set\nVerde = Corect | Rosu = Gresit",
                fontsize=16, fontweight='bold')

    correct = 0
    for idx, ax_idx in enumerate(indices):
        img_path = test_images[ax_idx]
        true_label = test_labels[ax_idx]

        image, pred_class, confidence, probs = predict_image(img_path, true_label)

        is_correct = pred_class == true_label
        if is_correct:
            correct += 1

        color = "green" if is_correct else "red"
        status = "CORECT" if is_correct else "GRESIT"

        row, col = idx // 3, idx % 3
        ax = axes[row][col]
        ax.imshow(image)
        ax.set_title(
            f"Real: {CLASSES[true_label]}\n"
            f"Prezis: {CLASSES[pred_class]} ({confidence:.1f}%)\n"
            f"{status}",
            color=color, fontsize=11, fontweight='bold'
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(4)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    save_path = BASE_DIR / "results" / "demo_test_set.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\nRezultat: {correct}/{len(indices)} corecte")
    print(f"Imaginea salvata la: {save_path}")

# ============================================================
# OPTIUNEA 3 — Demo pe imagine custom
# ============================================================
def demo_custom_image(img_path):
    print(f"\nOPTIUNEA 3 — Demo pe imagine custom")
    print("=" * 50)
    print(f"Imagine: {img_path}")

    if not Path(img_path).exists():
        print(f"EROARE: Imaginea nu exista la {img_path}")
        print("Copiaza imaginea in folderul proiectului si incearca din nou")
        return

    image, pred_class, confidence, probs = predict_image(img_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Demo — Imagine Custom", fontsize=16, fontweight='bold')

    # Imaginea
    color = "green" if pred_class == 0 else "red"
    ax1.imshow(image)
    ax1.set_title(
        f"Predictie: {CLASSES[pred_class].upper()}\nConfidence: {confidence:.1f}%",
        fontsize=14, fontweight='bold', color=color
    )
    for spine in ax1.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(5)
    ax1.set_xticks([])
    ax1.set_yticks([])

    # Bar chart probabilitati
    colors = ['#2196F3', '#F44336']
    bars = ax2.bar(CLASSES, [probs[0].item()*100, probs[1].item()*100],
                   color=colors, width=0.5, edgecolor='black', linewidth=1.5)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Probabilitate (%)", fontsize=12)
    ax2.set_title("Distributia probabilitatilor", fontsize=12)
    ax2.grid(axis='y', alpha=0.3)
    for bar, prob in zip(bars, probs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{prob.item()*100:.1f}%', ha='center', fontsize=13, fontweight='bold')

    plt.tight_layout()
    save_path = BASE_DIR / "results" / "demo_custom.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\nPredictie finala: {CLASSES[pred_class].upper()} ({confidence:.1f}% confidence)")
    print(f"Imaginea salvata la: {save_path}")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Daca dai o imagine ca argument — Optiunea 3
        demo_custom_image(sys.argv[1])
    else:
        # Fara argument — Optiunea 1
        demo_test_set(num_images=9)
