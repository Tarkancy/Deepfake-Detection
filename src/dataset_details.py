
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/deep-fake-dataset")
CSV_PATH = Path("data/raw/sample_submission.csv")

print("=" * 50)
print("DEEPFAKE DATASET DETAYLI İNCELEME")
print("=" * 50)

# 1. Test klasörünü incele
test_dir = DATA_DIR / "test"

print("\n1. TEST KLASÖRÜ")

if test_dir.exists():
    test_files = list(test_dir.rglob("*"))

    test_videos = [
        f for f in test_files
        if f.is_file() and f.suffix.lower() == ".mp4"
    ]

    print("Test video sayısı:", len(test_videos))
    print("\nİlk 10 test videosu:")

    for video in test_videos[:10]:
        print(video.name)
else:
    print("Test klasörü bulunamadı.")

# 2. CSV dosyasını incele
print("\n2. SAMPLE_SUBMISSION.CSV")

if CSV_PATH.exists():
    df = pd.read_csv(CSV_PATH)

    print("Satır sayısı:", len(df))
    print("Sütun isimleri:", list(df.columns))

    print("\nİlk 10 satır:")
    print(df.head(10).to_string(index=False))

    print("\nVeri tipleri:")
    print(df.dtypes)

else:
    print("CSV dosyası bulunamadı:", CSV_PATH)

print("\nİNCELEME TAMAMLANDI")
