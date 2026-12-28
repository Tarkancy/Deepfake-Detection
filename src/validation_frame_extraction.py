
import cv2
import pandas as pd
from pathlib import Path

# ==========================================
# 1. AYARLAR
# ==========================================

METADATA_PATH = Path("data/processed/validation_split.csv")

OUTPUT_DIR = Path("data/processed/validation_frames")

CSV_OUTPUT = Path(
    "data/processed/validation_frame_metadata.csv"
)

IMAGE_SIZE = (224, 224)
NUM_FRAMES = 10

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. VERİLERİ OKU
# ==========================================

df = pd.read_csv(METADATA_PATH)

print("=" * 55)
print("VALIDATION KARE CIKARMA")
print("=" * 55)

print("Toplam video:", len(df))

frame_records = []

successful_videos = 0
failed_videos = 0
skipped_videos = 0
total_saved = 0

# ==========================================
# 3. VİDEOLARI İŞLE
# ==========================================

for index, row in df.iterrows():

    video_path = Path(row["video_path"])
    label = int(row["label"])

    video_id = f"validation_video_{index:05d}"
    video_output = OUTPUT_DIR / video_id

    # Daha önce tamamlanmış videoları kontrol et
    existing_frames = sorted(
        video_output.glob("frame_*.jpg")
    ) if video_output.exists() else []

    is_complete = len(existing_frames) == NUM_FRAMES

    if is_complete:

        for frame_path in existing_frames:

            image = cv2.imread(str(frame_path))

            if (
                image is None
                or image.shape[:2] != (224, 224)
            ):
                is_complete = False
                break

    if is_complete:

        skipped_videos += 1
        successful_videos += 1

        for frame_index, frame_path in enumerate(
            existing_frames, 1
        ):

            frame_records.append({
                "video_id": video_id,
                "video_path": str(video_path),
                "frame_path": str(frame_path),
                "label": label,
                "frame_index": frame_index
            })

        total_saved += NUM_FRAMES
        continue

    # Eksik veya bozuk çıktı varsa yeniden oluştur
    video_output.mkdir(parents=True, exist_ok=True)

    for old_frame in video_output.glob("frame_*.jpg"):
        old_frame.unlink()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        print("HATA - Video acilamadi:", video_path)
        failed_videos += 1
        continue

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames < NUM_FRAMES:

        print(
            f"HATA - Yetersiz kare: {video_path} "
            f"({total_frames} kare)"
        )

        cap.release()
        failed_videos += 1
        continue

    positions = [
        round(
            i * (total_frames - 1) / (NUM_FRAMES - 1)
        )
        for i in range(NUM_FRAMES)
    ]

    saved = 0

    for frame_index, position in enumerate(
        positions, 1
    ):

        cap.set(cv2.CAP_PROP_POS_FRAMES, position)

        success, frame = cap.read()

        if not success:
            continue

        resized_frame = cv2.resize(
            frame,
            IMAGE_SIZE,
            interpolation=cv2.INTER_AREA
        )

        frame_path = (
            video_output / f"frame_{frame_index:02d}.jpg"
        )

        if cv2.imwrite(str(frame_path), resized_frame):

            saved += 1

            frame_records.append({
                "video_id": video_id,
                "video_path": str(video_path),
                "frame_path": str(frame_path),
                "label": label,
                "frame_index": frame_index
            })

    cap.release()

    total_saved += saved

    if saved == NUM_FRAMES:
        successful_videos += 1
    else:
        failed_videos += 1

        print(
            f"EKSİK KARE - {video_id}: "
            f"{saved}/{NUM_FRAMES}"
        )

    # İlerleme bilgisi
    if (index + 1) % 50 == 0:

        print(
            f"İlerleme: {index + 1}/{len(df)} | "
            f"Başarılı: {successful_videos} | "
            f"Hatalı: {failed_videos}"
        )

# ==========================================
# 4. METADATA KAYDI
# ==========================================

frame_df = pd.DataFrame(frame_records)

frame_df.to_csv(
    CSV_OUTPUT,
    index=False
)

# ==========================================
# 5. SONUÇLAR
# ==========================================

print("\n" + "=" * 55)
print("VALIDATION KARE CIKARMA TAMAMLANDI")
print("=" * 55)

print("Toplam video:", len(df))
print("Başarılı video:", successful_videos)
print("Başarısız video:", failed_videos)
print("Önceden tamamlanmış:", skipped_videos)
print("Toplam kare:", total_saved)

if not frame_df.empty:

    print("\nSınıf dağılımı:")

    print(
        frame_df.groupby("label")["video_id"].nunique()
    )

print("\nMetadata dosyası:", CSV_OUTPUT)
