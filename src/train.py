
import torch
import torch.nn as nn
import torch.optim as optim

import pandas as pd
import numpy as np

from torch.utils.data import DataLoader
from pathlib import Path

from model import DeepfakeCNNLSTM
from data_loader import DeepfakeDataset


# ==========================================
# 1. AYARLAR
# ==========================================

BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 0.0001

PATIENCE = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = Path("models/best_model_balanced.pth")

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. CİHAZ BİLGİLERİ
# ==========================================

print("=" * 50)
print("DEEPFAKE CNN-LSTM MODEL EĞİTİMİ")
print("=" * 50)

print(f"\nKullanılan cihaz: {DEVICE}")

if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ==========================================
# 3. DEVAMINDA VERİ YÜKLEYİCİLERİ
# ==========================================

print("\nEğitim hazırlığı başlatıldı.")




# ==========================================
# 4. VERİ SETLERİNİ YÜKLEME
# ==========================================

TRAIN_CSV = Path(
    "data/processed/frame_metadata.csv"
)

VALIDATION_CSV = Path(
    "data/processed/validation_frame_metadata.csv"
)

print("\nVeri setleri yükleniyor...")

train_dataset = DeepfakeDataset(TRAIN_CSV)

validation_dataset = DeepfakeDataset(
    VALIDATION_CSV
)

print("\nVeri setleri hazır!")

print("Eğitim video sayısı:", len(train_dataset))
print("Doğrulama video sayısı:", len(validation_dataset))


# ==========================================
# 5. SINIF AĞIRLIKLARI
# ==========================================

labels = [
    video["label"]
    for video in train_dataset.videos
]

class_counts = np.bincount(
    labels,
    minlength=2
)

class_weights = len(labels) / (
    2 * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print("\nSınıf dağılımı:")
print("Gerçek:", class_counts[0])
print("Sahte:", class_counts[1])

print("\nSınıf ağırlıkları:")
print(class_weights)


# ==========================================
# 6. DATA LOADER
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("\nDataLoader hazır!")


# ==========================================
# 7. MODEL OLUŞTURMA
# ==========================================

print("\nModel oluşturuluyor...")

model = DeepfakeCNNLSTM(
    hidden_size=256,
    num_layers=2,
    num_classes=2,
    dropout=0.3,
    unfreeze_last_blocks=2
)

model = model.to(DEVICE)

print("Model başarıyla oluşturuldu!")

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Eğitilebilir parametre:", trainable_params)

# Model parametre kontrolü
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

cnn_trainable = sum(
    p.numel() for p in model.cnn.parameters()
    if p.requires_grad
)

print("\nMODEL PARAMETRE KONTROLÜ")
print(f"Toplam parametre: {total_params:,}")
print(f"Eğitilebilir parametre: {trainable_params:,}")
print(f"CNN eğitilebilir parametre: {cnn_trainable:,}")
print(f"Cihaz: {DEVICE}")

# ==========================================
# 8. LOSS VE OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

# CNN'in eğitime açık parametreleri
cnn_params = [
    p for p in model.cnn.parameters()
    if p.requires_grad
]

# LSTM ve sınıflandırma katmanlarının parametreleri
other_params = [
    p for name, p in model.named_parameters()
    if not name.startswith("cnn.")
    and p.requires_grad
]

# Farklı öğrenme oranları
optimizer = optim.Adam([
    {
        "params": cnn_params,
        "lr": 0.00001
    },
    {
        "params": other_params,
        "lr": 0.0001
    }
])

print("\nOptimizer kontrolü:")
print("CNN eğitilebilir parametre sayısı:", len(cnn_params))
print("LSTM ve FC parametre sayısı:", len(other_params))

print("CNN öğrenme oranı:", optimizer.param_groups[0]["lr"])
print("LSTM öğrenme oranı:", optimizer.param_groups[1]["lr"])

print("\nLoss ve Optimizer hazır!")




# ==========================================
# 9. EĞİTİM FONKSİYONU
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for videos, labels in train_loader:

        videos = videos.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(videos)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    epoch_loss = total_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ==========================================
# 10. DOĞRULAMA FONKSİYONU
# ==========================================


def validate():

    model.eval()

    total_loss = 0
    total = 0
    correct = 0

    tp = 0
    fp = 0
    fn = 0
    tn = 0

    with torch.no_grad():

        for videos, labels in validation_loader:

            videos = videos.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(videos)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

            correct += (predictions == labels).sum().item()

            tp += ((predictions == 1) & (labels == 1)).sum().item()
            fp += ((predictions == 1) & (labels == 0)).sum().item()
            fn += ((predictions == 0) & (labels == 1)).sum().item()
            tn += ((predictions == 0) & (labels == 0)).sum().item()

    val_loss = total_loss / total
    accuracy = correct / total

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    real_precision = tn / (tn + fn) if tn + fn > 0 else 0
    real_recall = tn / (tn + fp) if tn + fp > 0 else 0

    real_f1 = (
        2 * real_precision * real_recall /
        (real_precision + real_recall)
        if real_precision + real_recall > 0 else 0
    )

    return (
        val_loss,
        accuracy,
        precision,
        recall,
        f1,
        real_precision,
        real_recall,
        real_f1
    )


# ==========================================
# 11. MODEL EĞİTİMİ
# ==========================================


# ==========================================
# 11. MODEL EĞİTİMİ
# ==========================================

print("\n" + "=" * 50)
print("MODEL EĞİTİMİ BAŞLIYOR")
print("=" * 50)

best_balanced_accuracy = 0.0
early_stop_counter = 0

for epoch in range(EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    train_loss, train_accuracy = train_one_epoch()

    (
        val_loss,
        val_accuracy,
        precision,
        recall,
        f1,
        real_precision,
        real_recall,
        real_f1
    ) = validate()

    # İki sınıfın başarısını birlikte değerlendir
    balanced_accuracy = (recall + real_recall) / 2

    print("-" * 40)

    print(f"Eğitim Loss:        {train_loss:.4f}")
    print(f"Eğitim Accuracy:    {train_accuracy:.4f}")

    print(f"Doğrulama Loss:     {val_loss:.4f}")
    print(f"Doğrulama Accuracy: {val_accuracy:.4f}")

    print("\nFAKE SINIFI (1)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    print("\nREAL SINIFI (0)")
    print(f"Precision: {real_precision:.4f}")
    print(f"Recall:    {real_recall:.4f}")
    print(f"F1-Score:  {real_f1:.4f}")

    print(f"\nBalanced Accuracy: {balanced_accuracy:.4f}")

    # En iyi modeli Balanced Accuracy'ye göre kaydet
    if balanced_accuracy > best_balanced_accuracy:

        best_balanced_accuracy = balanced_accuracy

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("\nEn iyi model kaydedildi!")

        early_stop_counter = 0

    else:

        early_stop_counter += 1

        print(
            f"\nİyileşme yok: {early_stop_counter}/{PATIENCE}"
        )

    # Early stopping
    if early_stop_counter >= PATIENCE:

        print("\nEarly stopping devreye girdi!")
        break


# ==========================================
# 12. EĞİTİM TAMAMLANDI
# ==========================================

print("\n" + "=" * 50)
print("MODEL EĞİTİMİ TAMAMLANDI")
print("=" * 50)

print("En iyi Balanced Accuracy:", best_balanced_accuracy)
print("Kaydedilen model:", MODEL_PATH)




