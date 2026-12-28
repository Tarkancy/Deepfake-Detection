
import torch

from model import DeepfakeCNNLSTM


# ==========================================
# 1. CIHAZ KONTROLÜ
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 50)
print("DEEPFAKE CNN-LSTM MODEL TESTİ")
print("=" * 50)

print("\nKullanılan cihaz:", device)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "GPU belleği:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3,
            2
        ),
        "GB"
    )


# ==========================================
# 2. MODEL OLUŞTURMA
# ==========================================

print("\nModel oluşturuluyor...")

model = DeepfakeCNNLSTM(
    hidden_size=256,
    num_layers=2,
    num_classes=2,
    dropout=0.3,
    unfreeze_last_blocks=2
)

model = model.to(device)

print("Model başarıyla oluşturuldu!")


# ==========================================
# 3. PARAMETRE SAYISI
# ==========================================

total_params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nPARAMETRE BİLGİLERİ")

print("Toplam parametre:", f"{total_params:,}")

print(
    "Eğitilebilir parametre:",
    f"{trainable_params:,}"
)


# ==========================================
# 4. ÖRNEK VIDEO OLUŞTURMA
# ==========================================

print("\nÖrnek video hazırlanıyor...")

dummy_video = torch.randn(
    1, 10, 3, 224, 224
).to(device)

print("Video boyutu:", dummy_video.shape)


# ==========================================
# 5. MODEL TESTİ
# ==========================================

model.eval()

print("\nModel ileri besleme testi başlıyor...")

with torch.inference_mode():

    output = model(dummy_video)

    probabilities = torch.softmax(
        output,
        dim=1
    )

    prediction = torch.argmax(
        output,
        dim=1
    )


# ==========================================
# 6. SONUÇLAR
# ==========================================

print("\nMODEL TEST SONUÇLARI")

print("Çıkış boyutu:", output.shape)

print("Tahmin edilen sınıf:", prediction.item())

print(
    "Gerçek olasılığı:",
    round(probabilities[0, 0].item() * 100, 2),
    "%"
)

print(
    "Sahte olasılığı:",
    round(probabilities[0, 1].item() * 100, 2),
    "%"
)


# ==========================================
# 7. GPU BELLEK KONTROLÜ
# ==========================================

if torch.cuda.is_available():

    memory_used = (
        torch.cuda.memory_allocated() / 1024**3
    )

    print(
        "\nKullanılan GPU belleği:",
        round(memory_used, 2),
        "GB"
    )


print("\n" + "=" * 50)
print("MODEL TESTİ BAŞARILI!")
print("=" * 50)
