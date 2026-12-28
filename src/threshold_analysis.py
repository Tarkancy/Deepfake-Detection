
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score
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


print("THRESHOLD ANALİZİ BAŞLIYOR")
print("=" * 50)

print("Kullanılan cihaz:", DEVICE)


# ==========================================
# 2. VALIDATION DATASET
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
# 5. FARKLI THRESHOLD DEĞERLERİNİ DENE
# ==========================================

thresholds = np.arange(
    0.10,
    0.91,
    0.05
)

results = []

for threshold in thresholds:

    # 1 = Fake, 0 = Real
    y_pred = (
        y_prob >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    fake_precision = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    fake_recall = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    fake_f1 = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    real_precision = precision_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    real_recall = recall_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    real_f1 = f1_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_true,
        y_pred
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "fake_precision": fake_precision,
        "fake_recall": fake_recall,
        "fake_f1": fake_f1,
        "real_precision": real_precision,
        "real_recall": real_recall,
        "real_f1": real_f1,
        "balanced_accuracy": balanced_acc
    })


# ==========================================
# 6. SONUÇLARI YAZDIR
# ==========================================

print("\nTHRESHOLD SONUÇLARI")
print("=" * 100)

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Fake F1':<12}"
    f"{'Real F1':<12}"
    f"{'Real Recall':<14}"
    f"{'Balanced Acc':<14}"
)

for result in results:

    print(
        f"{result['threshold']:<12.2f}"
        f"{result['accuracy']:<12.4f}"
        f"{result['fake_f1']:<12.4f}"
        f"{result['real_f1']:<12.4f}"
        f"{result['real_recall']:<14.4f}"
        f"{result['balanced_accuracy']:<14.4f}"
    )


# ==========================================
# 7. EN İYİ DENGELİ THRESHOLD
# ==========================================

best_result = max(
    results,
    key=lambda x: x["balanced_accuracy"]
)

print("\n" + "=" * 50)
print("EN İYİ DENGELİ THRESHOLD")
print("=" * 50)

print(
    "Threshold:",
    round(best_result["threshold"], 2)
)

print(
    "Balanced Accuracy:",
    round(best_result["balanced_accuracy"], 4)
)

print(
    "Real Recall:",
    round(best_result["real_recall"], 4)
)

print(
    "Fake Recall:",
    round(best_result["fake_recall"], 4)
)


# ==========================================
# 8. EN İYİ THRESHOLD CONFUSION MATRIX
# ==========================================

best_predictions = (
    y_prob >= best_result["threshold"]
).astype(int)

cm = confusion_matrix(
    y_true,
    best_predictions,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX")
print("Satırlar: Gerçek sınıf")
print("Sütunlar: Tahmin edilen sınıf")
print(cm)

print("\nTHRESHOLD ANALİZİ TAMAMLANDI!")
