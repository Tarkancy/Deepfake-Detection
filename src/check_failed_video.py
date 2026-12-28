
import cv2
from pathlib import Path

video_path = Path(
    "data/raw/deep-fake-dataset/Celeb-real/144.mp4"
)

print("Video mevcut:", video_path.exists())

if video_path.exists():

    cap = cv2.VideoCapture(str(video_path))

    print("Video açıldı:", cap.isOpened())

    if cap.isOpened():

        print(
            "FPS:",
            cap.get(cv2.CAP_PROP_FPS)
        )

        print(
            "Toplam kare:",
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        print(
            "Genişlik:",
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        print(
            "Yükseklik:",
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        success_count = 0

        while True:
            success, frame = cap.read()

            if not success:
                break

            success_count += 1

        print("Gerçekten okunabilen kare:", success_count)

        cap.release()
