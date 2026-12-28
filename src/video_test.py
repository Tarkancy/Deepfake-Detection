
import cv2
from pathlib import Path

video_path = Path(
    "data/raw/deep-fake-dataset/Celeb-real/0.mp4"
)

if not video_path.exists():
    print("Video bulunamadı:", video_path)
else:
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Video açılamadı!")
    else:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )
        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        duration = frame_count / fps if fps > 0 else 0

        print("Video başarıyla açıldı!")
        print("FPS:", fps)
        print("Kare sayısı:", frame_count)
        print("Çözünürlük:", width, "x", height)
        print("Süre:", round(duration, 2), "saniye")

        success, frame = cap.read()

        if success:
            output_path = Path("data/processed/first_frame.jpg")
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            cv2.imwrite(str(output_path), frame)
            print("İlk kare kaydedildi:", output_path)

        cap.release()
