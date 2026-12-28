
import pandas as pd
import numpy as np
from pathlib import Path


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

TRAIN_CSV = Path("data/processed/frame_metadata.csv")

VAL_CSV = Path("data/processed/validation_frame_metadata.csv")

print("=" * 60)
print("DEEPFAKE DATASET AUDIT")
print("=" * 60)


# ==========================================
# 2. VERİLERİ YÜKLE
# ==========================================

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print("\nVeri dosyaları yüklendi.")

print("Train satır sayısı:", len(train_df))
print("Validation satır sayısı:", len(val_df))

required_columns = {
    "video_id",
    "video_path",
    "frame_path",
    "label",
    "frame_index"
}

for name, df in [
    ("Train", train_df),
    ("Validation", val_df)
]:
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} CSV dosyasında eksik sütunlar: {missing}"
        )


# ==========================================
# 3. VİDEO SAYILARI
# ==========================================

train_videos = train_df["video_id"].nunique()
val_videos = val_df["video_id"].nunique()

print("\n" + "=" * 60)
print("1. VIDEO SAYILARI")
print("=" * 60)

print("Train video sayısı:", train_videos)
print("Validation video sayısı:", val_videos)


# ==========================================
# 4. SINIF DAĞILIMI
# ==========================================

print("\n" + "=" * 60)
print("2. SINIF DAĞILIMI")
print("=" * 60)

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df)
]:

    video_labels = (
        df.groupby("video_id")["label"]
        .nunique()
    )

    inconsistent = video_labels[video_labels > 1]

    print(f"\n{name}")

    labels = (
        df.groupby("video_id")["label"]
        .first()
        .value_counts()
        .sort_index()
    )

    print("Gerçek video sayısı:", labels.get(0, 0))
    print("Sahte video sayısı:", labels.get(1, 0))

    print(
        "Birden fazla etiketi olan video:",
        len(inconsistent)
    )


# ==========================================
# 5. TRAIN - VALIDATION ÇAKIŞMASI
# ==========================================

print("\n" + "=" * 60)
print("3. TRAIN - VALIDATION ÇAKIŞMASI")
print("=" * 60)

train_ids = set(train_df["video_id"].dropna().astype(str))
val_ids = set(val_df["video_id"].dropna().astype(str))

common_ids = train_ids.intersection(val_ids)

print("Ortak video_id sayısı:", len(common_ids))

if common_ids:
    print("UYARI: Ortak video_id bulundu!")
    print("İlk ortak kayıtlar:", list(common_ids)[:10])
else:
    print("Video ID üzerinden çakışma bulunmadı.")


# Video yollarını da karşılaştır

train_paths = set(
    train_df["video_path"].dropna().astype(str)
)

val_paths = set(
    val_df["video_path"].dropna().astype(str)
)

common_paths = train_paths.intersection(val_paths)

print("\nOrtak video_path sayısı:", len(common_paths))

if common_paths:
    print("UYARI: Aynı video yolları iki kümede de bulunuyor!")
else:
    print("Video yollarında çakışma bulunmadı.")


# ==========================================
# 6. KARE SAYISI KONTROLÜ
# ==========================================

print("\n" + "=" * 60)
print("4. VIDEO BAŞINA KARE SAYISI")
print("=" * 60)

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df)
]:

    frame_counts = df.groupby("video_id").size()

    print(f"\n{name}")

    print("Minimum kare:", frame_counts.min())
    print("Maksimum kare:", frame_counts.max())

    print(
        "10 kareye sahip video:",
        (frame_counts == 10).sum()
    )

    print(
        "10 kareden farklı video:",
        (frame_counts != 10).sum()
    )


# ==========================================
# 7. FRAME INDEX KONTROLÜ
# ==========================================


# ==========================================
# 5. FRAME INDEX KONTROLÜ
# ==========================================

print("\n" + "=" * 60)
print("5. FRAME INDEX KONTROLÜ")
print("=" * 60)

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df)
]:

    print(f"\n{name}")

    print("En küçük index:", df["frame_index"].min())
    print("En büyük index:", df["frame_index"].max())

    print(
        "İlk 20 index:",
        sorted(df["frame_index"].unique())[:20]
    )

    duplicate_frames = df.duplicated(
        subset=["video_id", "frame_index"]
    ).sum()

    print("Tekrarlanan frame index:", duplicate_frames)

    frame_counts = df.groupby("video_id")["frame_index"].nunique()

    print(
        "10 farklı index içeren video:",
        (frame_counts == 10).sum()
    )


# ==========================================
# 8. BOŞ DEĞER KONTROLÜ
# ==========================================

print("\n" + "=" * 60)
print("6. BOŞ DEĞER KONTROLÜ")
print("=" * 60)

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df)
]:

    print(f"\n{name}")

    print(
        df[
            [
                "video_id",
                "video_path",
                "frame_path",
                "label",
                "frame_index"
            ]
        ].isnull().sum()
    )


# ==========================================
# 9. KARE DOSYALARININ VARLIĞI
# ==========================================

print("\n" + "=" * 60)
print("7. FRAME DOSYA KONTROLÜ")
print("=" * 60)

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df)
]:

    missing_frames = [
        path for path in df["frame_path"].dropna()
        if not Path(path).is_file()
    ]

    print(f"\n{name}")

    print("Bulunamayan kare sayısı:", len(missing_frames))

    if missing_frames:
        print("İlk eksik dosyalar:", missing_frames[:5])


# ==========================================
# 10. ETİKET KONTROLÜ
# ==========================================

print("\n" + "=" * 60)
print("8. ETIKET KONTROLÜ")
print("=" * 60)

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df)
]:

    invalid_labels = df[
        ~df["label"].isin([0, 1])
    ]

    print(f"\n{name}")

    print("Geçersiz etiket satırı:", len(invalid_labels))


# ==========================================
# 11. TAMAMLANDI
# ==========================================

print("\n" + "=" * 60)
print("DATASET AUDIT TAMAMLANDI")
print("=" * 60)
