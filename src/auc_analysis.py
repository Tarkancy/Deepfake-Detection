
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

from data_loader import DeepfakeDataset
from model import DeepfakeCNNLSTM


# ==========================================
# 1. AYARLAR
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 4

MODEL_PATH = "models/best_model_balanced.pth"

CSV_PATH = "data/processed/validation_frame_metadata.csv"


print("=" * 50)
print("ROC-AUC VE PR-AUC ANALİZİ")
print("=" * 50)

print("Kullanılan cihaz:", DEVICE)


# ==========================================
# 2. VERİ SETİNİ YÜKLE
# ==========================================

dataset = DeepfakeDataset(CSV_PATH)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("Validation video sayısı:", len(dataset))


# ==========================================
# 3. MODELİ YÜKLE
# ==========================================

model = DeepfakeCNNLSTM(
    hidden_size=256,
    num_layers=2,
    num_classes=2,
    dropout=0.3,
    unfreeze_last_blocks=2
).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

print("En iyi model başarıyla yüklendi!")


# ==========================================
# 4. TAHMİNLERİ TOPLA
# ==========================================

all_labels = []
all_probabilities = []

with torch.no_grad():

    for videos, labels in loader:

        videos = videos.to(
            DEVICE,
            non_blocking=True
        )

        outputs = model(videos)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        fake_probabilities = probabilities[:, 1]

        all_probabilities.extend(
            fake_probabilities.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


y_true = np.array(all_labels)
y_prob = np.array(all_probabilities)

print("\nTahminler tamamlandı!")


# ==========================================
# 5. ROC-AUC HESAPLAMA
# ==========================================

roc_auc = roc_auc_score(
    y_true,
    y_prob
)

fpr, tpr, thresholds = roc_curve(
    y_true,
    y_prob
)

print("\nROC-AUC:", round(roc_auc, 4))


# ==========================================
# 6. PR-AUC HESAPLAMA
# ==========================================

precision, recall, pr_thresholds = precision_recall_curve(
    y_true,
    y_prob
)

average_precision = average_precision_score(
    y_true,
    y_prob
)

print("PR-AUC (Average Precision):", round(average_precision, 4))


# ==========================================
# 7. REAL SINIFI İÇİN AUC
# ==========================================

real_labels = 1 - y_true
real_probabilities = 1 - y_prob

real_roc_auc = roc_auc_score(
    real_labels,
    real_probabilities
)

real_average_precision = average_precision_score(
    real_labels,
    real_probabilities
)

print("\nREAL SINIFI")
print("ROC-AUC:", round(real_roc_auc, 4))
print("PR-AUC:", round(real_average_precision, 4))


# ==========================================
# 8. ROC EĞRİSİ
# ==========================================

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC Curve (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve - Deepfake Detection")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "models/roc_curve.png",
    dpi=300
)

plt.show()


# ==========================================
# 9. PRECISION-RECALL EĞRİSİ
# ==========================================

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"PR Curve (AP = {average_precision:.4f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve - Fake Class")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "models/precision_recall_curve.png",
    dpi=300
)

plt.show()


# ==========================================
# 10. ANALİZ SONUCU
# ==========================================

print("\n" + "=" * 50)
print("ANALİZ TAMAMLANDI")
print("=" * 50)

print("Fake ROC-AUC:", round(roc_auc, 4))
print("Fake PR-AUC:", round(average_precision, 4))

print("Real ROC-AUC:", round(real_roc_auc, 4))
print("Real PR-AUC:", round(real_average_precision, 4))

print("\nKaydedilen grafikler:")
print("models/roc_curve.png")
print("models/precision_recall_curve.png")
