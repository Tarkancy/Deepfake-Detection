
import argparse
import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score
)

from model import DeepfakeCNNLSTM
from data_loader import DeepfakeDataset


# ==========================================
# 1. AYARLAR
# ==========================================

parser = argparse.ArgumentParser(description="Deepfake CNN-LSTM Model Değerlendirme")
parser.add_argument("--csv", type=str, default="data/processed/validation_frame_metadata.csv")
parser.add_argument("--model", type=str, default="models/best_model_balanced.pth")
parser.add_argument("--out-cm", type=str, default="models/confusion_matrix_balanced.png")
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--pooling", type=str, default="last", choices=["last", "mean"])
parser.add_argument("--unfreeze-blocks", type=int, default=2)
parser.add_argument("--no-show", action="store_true")
args = parser.parse_args()

if args.no_show:
    matplotlib.use("Agg")

VALIDATION_CSV = Path(args.csv)
MODEL_PATH = Path(args.model)
BATCH_SIZE = args.batch_size

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. CİHAZ BİLGİLERİ
# ==========================================

print("=" * 55)
print("DEEPFAKE CNN-LSTM MODEL DEĞERLENDİRMESİ")
print("=" * 55)

print("\nKullanılan cihaz:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 3. VERİ SETİNİ YÜKLE
# ==========================================

print("\nDoğrulama veri seti yükleniyor...")

validation_dataset = DeepfakeDataset(
    VALIDATION_CSV
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("Video sayısı:", len(validation_dataset))


# ==========================================
# 4. MODELİ YÜKLE
# ==========================================

print("\nModel yükleniyor...")

model = DeepfakeCNNLSTM(
    hidden_size=256,
    num_layers=2,
    num_classes=2,
    dropout=0.3,
    unfreeze_last_blocks=args.unfreeze_blocks,
    pooling=args.pooling
).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)

model.eval()

print("Model başarıyla yüklendi!")
print("Model dosyası:", MODEL_PATH)


# ==========================================
# 5. TAHMİN İŞLEMİ
# ==========================================

print("\nModel değerlendirmesi başlıyor...")

all_predictions = []
all_labels = []
all_probabilities = []

with torch.inference_mode():

    for videos, labels in validation_loader:

        videos = videos.to(
            DEVICE,
            non_blocking=True
        )

        outputs = model(videos)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)
all_probabilities = np.array(all_probabilities)

# Sınıf 0: Gerçek
# Sınıf 1: Sahte

real_probabilities = all_probabilities[:, 0]
fake_probabilities = all_probabilities[:, 1]


# ==========================================
# 6. PERFORMANS METRİKLERİ
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

balanced_accuracy = balanced_accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)

print("\n" + "=" * 55)
print("MODEL PERFORMANS SONUÇLARI")
print("=" * 55)

print(f"\nAccuracy:          {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
print(f"Precision (Fake):  {precision:.4f}")
print(f"Recall (Fake):     {recall:.4f}")
print(f"F1-Score (Fake):   {f1:.4f}")


# ==========================================
# 7. ROC-AUC VE PR-AUC
# ==========================================

roc_auc = roc_auc_score(
    all_labels,
    fake_probabilities
)

fake_ap = average_precision_score(
    all_labels,
    fake_probabilities
)

real_labels = (all_labels == 0).astype(int)

real_ap = average_precision_score(
    real_labels,
    real_probabilities
)

print("\n" + "=" * 55)
print("ROC-AUC VE PR-AUC SONUÇLARI")
print("=" * 55)

print(f"\nROC-AUC (Fake): {roc_auc:.4f}")
print(f"PR-AUC (Fake AP): {fake_ap:.4f}")
print(f"PR-AUC (Real AP): {real_ap:.4f}")


# ==========================================
# 7.5 KAYNAK BAZLI PERFORMANS ANALİZİ
# ==========================================

sources = np.array([v["source"] for v in validation_dataset.videos])
unique_sources = sorted(set(sources))

if len(unique_sources) > 1:
    print("\n" + "=" * 55)
    print("KAYNAK BAZLI PERFORMANS (KESTİRME KONTROLÜ)")
    print("=" * 55)
    for src in unique_sources:
        mask = sources == src
        src_acc = accuracy_score(all_labels[mask], all_predictions[mask])
        src_med_fake = float(np.median(fake_probabilities[mask]))
        print(
            f"{src:<20} | N={int(mask.sum()):<4} | "
            f"Doğruluk: {src_acc:.4f} | Medyan Fake Olasılığı: {src_med_fake:.4f}"
        )

    fake_mask = all_labels == 1
    for real_src in unique_sources:
        real_mask = (sources == real_src) & (all_labels == 0)
        if real_mask.sum() > 0 and fake_mask.sum() > 0:
            pair_mask = real_mask | fake_mask
            pair_auc = roc_auc_score(all_labels[pair_mask], fake_probabilities[pair_mask])
            print(f"ROC-AUC ({real_src} vs Fake): {pair_auc:.4f}")


# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

print("\nSınıflandırma Raporu:")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=["Gerçek", "Sahte"],
        zero_division=0
    )
)


# ==========================================
# 9. CONFUSION MATRIX GÖRSELLEŞTİRME
# ==========================================

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Gerçek", "Sahte"]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Deepfake CNN-LSTM Confusion Matrix")

plt.tight_layout()

plt.savefig(
    args.out_cm,
    dpi=300
)

if not args.no_show:
    plt.show()
plt.close()


# ==========================================
# 10. SONUÇ
# ==========================================

print("\n" + "=" * 55)
print("MODEL DEĞERLENDİRMESİ TAMAMLANDI")
print("=" * 55)

print("Değerlendirilen video:", len(all_labels))
print("Confusion Matrix kaydedildi.")
print("ROC-AUC:", round(roc_auc, 4))
print("Balanced Accuracy:", round(balanced_accuracy, 4))
