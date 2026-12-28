
import cv2
from pathlib import Path

# Video dosyasının yolu
video_path = Path(
    "data/raw/deep-fake-dataset/Celeb-real/0.mp4"
)

# Karelerin kaydedileceği klasör
output_dir = Path("data/processed/extracted_frames/0")
output_dir.mkdir(parents=True, exist_ok=True)

# Kaç kare çıkarılacak?
NUM_FRAMES = 10

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("Video açılamadı!")
    raise SystemExit

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Toplam kare:", total_frames)

# Videonun farklı bölümlerinden eşit aralıklarla kare seç
frame_positions = [
    round(i * (total_frames - 1) / (NUM_FRAMES - 1))
    for i in range(NUM_FRAMES)
]

saved_count = 0

for index, frame_position in enumerate(frame_positions):

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_position)

    success, frame = cap.read()

    if success:
        filename = output_dir / f"frame_{index + 1:02d}.jpg"

        cv2.imwrite(str(filename), frame)

        saved_count += 1
        print("Kaydedildi:", filename)

cap.release()

print("\nİşlem tamamlandı!")
print("Kaydedilen kare sayısı:", saved_count)
