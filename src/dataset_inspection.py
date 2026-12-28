
from pathlib import Path
from collections import Counter

# Veri setinin bulunduğu klasör
DATA_DIR = Path("data/raw/deep-fake-dataset")

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}

print("=" * 55)
print("       DEEPFAKE DATASET - İLK ANALİZ")
print("=" * 55)

if not DATA_DIR.exists():
    print("Veri seti klasörü bulunamadı!")
    print("Aranan konum:", DATA_DIR.resolve())

else:
    files = [p for p in DATA_DIR.rglob("*") if p.is_file()]

    videos = [
        p for p in files
        if p.suffix.lower() in VIDEO_EXTENSIONS
    ]

    print("\n1. GENEL BİLGİLER")
    print("-" * 40)
    print("Toplam dosya:", len(files))
    print("Toplam video:", len(videos))
    print("Veri seti konumu:", DATA_DIR.resolve())

    print("\n2. DOSYA UZANTILARI")
    print("-" * 40)

    extensions = Counter(
        p.suffix.lower() or "[uzantısız]"
        for p in files
    )

    for extension, count in extensions.most_common():
        print(f"{extension}: {count}")

    print("\n3. İLK 20 DOSYA")
    print("-" * 40)

    for file in files[:20]:
        print(file.relative_to(DATA_DIR))

    print("\n4. KLASÖRLERE GÖRE VİDEO DAĞILIMI")
    print("-" * 40)

    folder_counts = Counter(
        str(video.parent.relative_to(DATA_DIR))
        for video in videos
    )

    for folder, count in folder_counts.items():
        print(f"{folder}: {count}")

    print("\n5. ANALİZ TAMAMLANDI")
