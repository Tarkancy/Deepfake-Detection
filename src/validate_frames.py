
import cv2
import pandas as pd
from pathlib import Path

# Dosya yolları
metadata_path = Path("data/processed/frame_metadata.csv")

df = pd.read_csv(metadata_path)

print("=" * 50)
print("GORUNTU KALITE KONTROLU")
print("=" * 50)

valid_count = 0
invalid_count = 0
wrong_size = 0

for _, row in df.iterrows():

    image_path = Path(row["frame_path"])

    image = cv2.imread(str(image_path))

    if image is None:
        invalid_count += 1
        print("ACILAMAYAN:", image_path)
        continue

    height, width = image.shape[:2]

    if width != 224 or height != 224:
        wrong_size += 1
        print("YANLIS BOYUT:", image_path)
        continue

    valid_count += 1

print("\nKONTROL SONUCLARI")
print("-" * 40)

print("Toplam goruntu:", len(df))
print("Gecerli goruntu:", valid_count)
print("Acilamayan goruntu:", invalid_count)
print("Yanlis boyutlu goruntu:", wrong_size)

print("\nKALITE KONTROLU TAMAMLANDI")
