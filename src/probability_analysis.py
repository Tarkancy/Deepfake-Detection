
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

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
print("OLASILIK DAĞILIMI ANALİZİ")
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

print("Model başarıyla yüklendi!")


# ==========================================
# 4. TAHMİNLERİ TOPLA
# ==========================================

all_labels = []
all_fake_probabilities = []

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

        all_fake_probabilities.extend(
            fake_probabilities.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


y_true = np.array(all_labels)
y_prob = np.array(all_fake_probabilities)

real_probabilities = y_prob[y_true == 0]
fake_probabilities = y_prob[y_true == 1]

print("\nTahminler tamamlandı!")


# ==========================================
# 5. İSTATİSTİKSEL ANALİZ
# ==========================================

print("\nOLASILIK İSTATİSTİKLERİ")
print("=" * 50)

print("\nGERÇEK VİDEOLAR (0)")

print("Video sayısı:", len(real_probabilities))
print("Ortalama:", np.mean(real_probabilities))
print("Medyan:", np.median(real_probabilities))
print("Minimum:", np.min(real_probabilities))
print("Maksimum:", np.max(real_probabilities))
print("Standart sapma:", np.std(real_probabilities))

print("\nSAHTE VİDEOLAR (1)")

print("Video sayısı:", len(fake_probabilities))
print("Ortalama:", np.mean(fake_probabilities))
print("Medyan:", np.median(fake_probabilities))
print("Minimum:", np.min(fake_probabilities))
print("Maksimum:", np.max(fake_probabilities))
print("Standart sapma:", np.std(fake_probabilities))


# ==========================================
# 6. OLASILIK DAĞILIM GRAFİĞİ
# ==========================================

plt.figure(figsize=(10, 6))

plt.hist(
    real_probabilities,
    bins=30,
    alpha=0.6,
    label="Real Videos",
    density=True
)

plt.hist(
    fake_probabilities,
    bins=30,
    alpha=0.6,
    label="Fake Videos",
    density=True
)

plt.xlabel("Fake Probability")
plt.ylabel("Density")

plt.title("Real vs Fake Probability Distribution")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "models/probability_distribution.png",
    dpi=300
)

plt.show()


# ==========================================
# 7. KUTU GRAFİĞİ
# ==========================================

plt.figure(figsize=(8, 6))

plt.boxplot(
    [
        real_probabilities,
        fake_probabilities
    ],
    tick_labels=[
        "Real Videos",
        "Fake Videos"
    ]
)

plt.ylabel("Fake Probability")

plt.title("Probability Comparison")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "models/probability_boxplot.png",
    dpi=300
)

plt.show()


# ==========================================
# 8. ANALİZ TAMAMLANDI
# ==========================================

print("\nGrafikler kaydedildi:")
print("models/probability_distribution.png")
print("models/probability_boxplot.png")

print("\nOLASILIK ANALİZİ TAMAMLANDI!")
