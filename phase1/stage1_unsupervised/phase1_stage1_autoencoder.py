# ============================================================
# PHASE 1 - STAGE 1: UNSUPERVISED PRETRAINING (AUTOENCODER)
# ============================================================
# Scopul: Antrenam backbone-ul YOLOv8 sa invete trasaturi
# generale ale fetelor FARA a folosi labels (unsupervised).
# Folosim un Autoencoder - modelul primeste o imagine si
# incearca sa o reconstructieze. Astfel backbone-ul invata
# ce inseamna o fata in general.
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

# ============================================================
# CONFIGURARE PATHS
# ============================================================
BASE_DIR = Path("/home/jessica/face-mask-detection")
PRETRAIN_DIR = BASE_DIR / "data" / "pretrain_raw"
TRAIN_DIR = PRETRAIN_DIR / "Train"
VAL_DIR = PRETRAIN_DIR / "Validation"
SAVE_DIR = BASE_DIR / "phase1" / "stage1_unsupervised"
LOGS_DIR = BASE_DIR / "logs"

# ============================================================
# HIPERPARAMETRI
# ============================================================
IMAGE_SIZE = 128       # Dimensiunea imaginilor (128x128)
BATCH_SIZE = 32        # Cate imagini per batch (safe pentru 4GB VRAM)
NUM_EPOCHS = 75        # Numarul de epoci de antrenare
LEARNING_RATE = 1e-3   # Learning rate pentru optimizer
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Folosim device: {DEVICE}")

# ============================================================
# DATASET - incarca imaginile FARA labels (unsupervised)
# ============================================================
class FaceDatasetUnsupervised(Dataset):
    """
    Dataset custom pentru antrenare nesupervizata (autoencoder).
    Incarca imaginile din ambele clase (WithMask si WithoutMask)
    dar NU returneaza labels - doar imaginile.
    """
    def __init__(self, root_dir, transform=None):
        self.image_paths = []
        self.transform = transform
        
        # Incarca imagini din AMBELE clase fara a folosi labels
        for class_name in ["WithMask", "WithoutMask"]:
            class_dir = Path(root_dir) / class_name
            if class_dir.exists():
                for img_path in class_dir.glob("*.jpg"):
                    self.image_paths.append(img_path)
                for img_path in class_dir.glob("*.png"):
                    self.image_paths.append(img_path)
                for img_path in class_dir.glob("*.jpeg"):
                    self.image_paths.append(img_path)
        
        print(f"Total imagini incarcate din {root_dir}: {len(self.image_paths)}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        # Returnam imaginea de doua ori - input SI target (autoencoder)
        return image, image

# ============================================================
# TRANSFORMARI
# ============================================================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

# ============================================================
# INCARCA DATELE
# ============================================================
train_dataset = FaceDatasetUnsupervised(TRAIN_DIR, transform=transform)
val_dataset = FaceDatasetUnsupervised(VAL_DIR, transform=transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True  # Mai rapid cu GPU
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# ============================================================
# ARHITECTURA AUTOENCODER
# ============================================================
class ConvAutoencoder(nn.Module):
    """
    Autoencoder convolutional.
    
    ENCODER: comprima imaginea 128x128 -> vector de trasaturi
    DECODER: reconstruieste imaginea din vector de trasaturi
    
    Backbone-ul = Encoder-ul. Dupa antrenare, salvam doar
    encoder-ul ca backbone pretrained pentru Stage 2.
    """
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        
        # ENCODER - invata sa comprime imaginea
        self.encoder = nn.Sequential(
            # Block 1: 128x128x3 -> 64x64x32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 2: 64x64x32 -> 32x32x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 3: 32x32x64 -> 16x16x128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 4: 16x16x128 -> 8x8x256
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        # DECODER - reconstruieste imaginea
        self.decoder = nn.Sequential(
            # Block 1: 8x8x256 -> 16x16x128
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Block 2: 16x16x128 -> 32x32x64
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Block 3: 32x32x64 -> 64x64x32
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Block 4: 64x64x32 -> 128x128x3
            nn.ConvTranspose2d(32, 3, kernel_size=2, stride=2),
            nn.Tanh()  # Output intre -1 si 1
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        """Returneaza doar reprezentarea din encoder (backbone)"""
        return self.encoder(x)

# ============================================================
# INITIALIZARE MODEL
# ============================================================
model = ConvAutoencoder().to(DEVICE)
print(f"\nModel creat cu succes!")
print(f"Parametri totali: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================
# LOSS FUNCTION - MSE pentru reconstructie imagini
# ============================================================
criterion = nn.MSELoss()

# ============================================================
# OPTIMIZER
# ============================================================
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Scheduler - reduce learning rate daca loss-ul stagneaza
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5,
)

# ============================================================
# FUNCTIE ANTRENARE
# ============================================================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    
    for batch_idx, (images, targets) in enumerate(loader):
        images = images.to(device)
        targets = targets.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if batch_idx % 50 == 0:
            print(f"  Batch {batch_idx}/{len(loader)} - Loss: {loss.item():.6f}")
    
    return total_loss / len(loader)

# ============================================================
# FUNCTIE VALIDARE
# ============================================================
def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
    
    return total_loss / len(loader)

# ============================================================
# ANTRENARE PRINCIPALA
# ============================================================
print("\n" + "="*60)
print("INCEPEM ANTRENAREA AUTOENCODER")
print("="*60)

train_losses = []
val_losses = []
best_val_loss = float('inf')

for epoch in range(NUM_EPOCHS):
    print(f"\nEpoca {epoch+1}/{NUM_EPOCHS}")
    print("-" * 40)
    
    train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
    val_loss = validate_epoch(model, val_loader, criterion, DEVICE)
    
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    
    scheduler.step(val_loss)
    
    print(f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
    
    # Salvam cel mai bun model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'encoder_state_dict': model.encoder.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }, SAVE_DIR / "best_autoencoder.pth")
        print(f"  ✓ Model salvat (best val loss: {best_val_loss:.6f})")

# ============================================================
# GRAFIC LOSS
# ============================================================
np.save(LOGS_DIR / "phase1_stage1_train_losses.npy", np.array(train_losses))
np.save(LOGS_DIR / "phase1_stage1_val_losses.npy", np.array(val_losses))
# ============================================================
# SALVARE FINALA ENCODER (BACKBONE)
# ============================================================
torch.save(
    model.encoder.state_dict(),
    SAVE_DIR / "pretrained_backbone.pth"
)
print(f"Backbone (encoder) salvat in {SAVE_DIR}/pretrained_backbone.pth")
print("\nPhase 1 Stage 1 COMPLET!")
print(f"Best Validation Loss: {best_val_loss:.6f}")