
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Dosya yolları
DATA_DIR = Path("data/processed")

metadata_path = DATA_DIR / "train_metadata.csv"

# Verileri oku
df = pd.read_csv(metadata_path)

print("Toplam video:", len(df))

# Eğitim ve doğrulama kümelerine ayır
train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

# Dosyaları kaydet
train_df.to_csv(
    DATA_DIR / "train_split.csv",
    index=False
)

val_df.to_csv(
    DATA_DIR / "validation_split.csv",
    index=False
)

print("\nVERİ BÖLÜNME SONUÇLARI")
print("-" * 40)

print("Eğitim videosu:", len(train_df))
print("Doğrulama videosu:", len(val_df))

print("\nEğitim sınıf dağılımı:")
print(train_df["label"].value_counts().sort_index())

print("\nDoğrulama sınıf dağılımı:")
print(val_df["label"].value_counts().sort_index())

print("\nVeri bölme işlemi tamamlandı!")
