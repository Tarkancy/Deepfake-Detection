
from pathlib import Path
import pandas as pd

# Ana veri klasörü
DATA_DIR = Path("data/raw/deep-fake-dataset")

# Çıktı dosyası
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

# Klasör ve etiket eşleştirmesi
CLASS_MAPPING = {
    "Celeb-real": 0,
    "YouTube-real": 0,
    "Celeb-Youtube-fake": 1
}

records = []

print("=" * 55)
print("DEEPFAKE VERİ SETİ HAZIRLAMA")
print("=" * 55)

# Eğitim verilerini tara
for folder_name, label in CLASS_MAPPING.items():

    folder_path = DATA_DIR / folder_name

    if not folder_path.exists():
        print(f"UYARI: {folder_name} bulunamadı!")
        continue

    videos = [
        file for file in folder_path.rglob("*")
        if file.is_file()
        and file.suffix.lower() in VIDEO_EXTENSIONS
    ]

    print(f"\n{folder_name}: {len(videos)} video")

    for video in videos:
        records.append({
            "video_path": str(video),
            "video_name": video.name,
            "folder": folder_name,
            "label": label
        })

# Test verilerini ayrı kaydet
test_folder = DATA_DIR / "test"
test_records = []

if test_folder.exists():

    test_videos = [
        file for file in test_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in VIDEO_EXTENSIONS
    ]

    print(f"\nTest videoları: {len(test_videos)}")

    for video in test_videos:
        test_records.append({
            "video_path": str(video),
            "video_name": video.name,
            "folder": "test",
            "label": None
        })

# DataFrame oluştur
train_df = pd.DataFrame(records)
test_df = pd.DataFrame(test_records)

# CSV dosyalarını kaydet
train_df.to_csv(
    OUTPUT_DIR / "train_metadata.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test_metadata.csv",
    index=False
)

print("\n" + "=" * 55)
print("VERİ HAZIRLAMA TAMAMLANDI")
print("=" * 55)

print("Eğitim videosu:", len(train_df))
print("Test videosu:", len(test_df))

if not train_df.empty:
    print("\nSınıf dağılımı:")
    print(train_df["label"].value_counts().sort_index())

print("\nOluşturulan dosyalar:")
print("data/processed/train_metadata.csv")
print("data/processed/test_metadata.csv")
