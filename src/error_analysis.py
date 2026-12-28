
import torch
import pandas as pd
import numpy as np

from torch.utils.data import DataLoader
from pathlib import Path

from model import DeepfakeCNNLSTM
from data_loader import DeepfakeDataset


# ==========================================
# 1. AYARLAR
# ==========================================

VALIDATION_CSV = Path(
    "data/processed/validation_frame_metadata.csv"
)

MODEL_PATH = Path(
    "models/best_model_balanced.pth"
)

OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_CSV = OUTPUT_DIR / "error_analysis.csv"

BATCH_SIZE = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. VERİ SETİNİ YÜKLE
# ==========================================

print("=" * 50)
print("DEEPFAKE HATA ANALİZİ")
print("=" * 50)

print("\nCihaz:", DEVICE)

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


# ==========================================
# 3. MODELİ YÜKLE
# ==========================================

print("\nModel yükleniyor...")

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

print("Model başarıyla yüklendi!")


# ==========================================
# 4. TAHMİNLERİ TOPLA
# ==========================================

print("\nTahmin işlemi başlıyor...")

results = []
video_index = 0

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
            probabilities,
            dim=1
        )

        probabilities = probabilities.cpu().numpy()
        predictions = predictions.cpu().numpy()
        labels = labels.numpy()

        for i in range(len(labels)):

            video_info = validation_dataset.videos[
                video_index
            ]

            real_label = int(labels[i])
            predicted_label = int(predictions[i])

            results.append({
                "video_id": video_info["video_id"],
                "real_label": real_label,
                "predicted_label": predicted_label,
                "real_probability": float(probabilities[i][0]),
                "fake_probability": float(probabilities[i][1]),
                "correct": real_label == predicted_label,
                "frame_count": len(video_info["frames"]),
                "frame_paths": ";".join(video_info["frames"])
            })

            video_index += 1


# ==========================================
# 5. SONUÇLARI DATAFRAME'E DÖNÜŞTÜR
# ==========================================

df = pd.DataFrame(results)

errors = df[
    df["correct"] == False
].copy()

errors["error_type"] = np.where(
    errors["real_label"] == 0,
    "Gerçek video, sahte tahmin edildi",
    "Sahte video, gerçek tahmin edildi"
)


# ==========================================
# 6. HATA İSTATİSTİKLERİ
# ==========================================

real_to_fake = len(
    errors[errors["real_label"] == 0]
)

fake_to_real = len(
    errors[errors["real_label"] == 1]
)

print("\n" + "=" * 50)
print("HATA ANALİZİ SONUÇLARI")
print("=" * 50)

print("Toplam değerlendirilen video:", len(df))
print("Doğru tahmin:", int(df["correct"].sum()))
print("Yanlış tahmin:", len(errors))

print("\nGerçek olup sahte tahmin edilen:", real_to_fake)
print("Sahte olup gerçek tahmin edilen:", fake_to_real)


# ==========================================
# 7. CSV DOSYALARINI KAYDET
# ==========================================

df.to_csv(
    OUTPUT_DIR / "all_predictions.csv",
    index=False
)

errors.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\nDosyalar kaydedildi:")

print(OUTPUT_DIR / "all_predictions.csv")
print(OUTPUT_CSV)


# ==========================================
# 8. EN KARARSIZ TAHMİNLER
# ==========================================

df["confidence"] = df[
    ["real_probability", "fake_probability"]
].max(axis=1)

uncertain_videos = df.sort_values(
    "confidence",
    ascending=True
).head(20)

uncertain_videos.to_csv(
    OUTPUT_DIR / "uncertain_predictions.csv",
    index=False
)

print("\nEn kararsız 20 tahmin de kaydedildi.")

print("\nHATA ANALİZİ TAMAMLANDI!")
