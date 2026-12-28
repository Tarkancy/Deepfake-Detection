
import io
import random
import torch
import pandas as pd
import numpy as np

from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageEnhance, ImageFilter
from pathlib import Path


# ==========================================
# 1. AYARLAR
# ==========================================

TRAIN_CSV = Path("data/processed/frame_metadata.csv")

VALIDATION_CSV = Path(
    "data/processed/validation_frame_metadata.csv"
)

BATCH_SIZE = 4
NUM_FRAMES = 10
IMAGE_SIZE = 224

NUM_WORKERS = 0  # Windows için güvenli başlangıç


# ==========================================
# 2. VIDEO DATASET SINIFI
# ==========================================

class DeepfakeDataset(Dataset):

    def __init__(self, csv_path, augment=False):

        self.df = pd.read_csv(csv_path)
        self.augment = augment
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

        self.videos = []

        has_video_path = "video_path" in self.df.columns
        has_source = "source" in self.df.columns
        grouped = self.df.groupby("video_id", sort=True)

        for video_id, group in grouped:

            group = group.sort_values("frame_index")

            if len(group) != NUM_FRAMES:
                continue

            labels = group["label"].unique()

            if len(labels) != 1:
                raise ValueError(
                    f"{video_id} için tutarsız etiket!"
                )

            video_path = str(group["video_path"].iloc[0]) if has_video_path else ""
            if has_source:
                source = str(group["source"].iloc[0])
            elif video_path:
                source = Path(video_path.replace("\\", "/")).parent.name
            else:
                source = "unknown"

            self.videos.append({
                "video_id": video_id,
                "label": int(labels[0]),
                "frames": group["frame_path"].tolist(),
                "video_path": video_path,
                "source": source
            })

        print(f"Dataset oluşturuldu: {csv_path}")
        print(f"Kullanılabilir video: {len(self.videos)}")

    def __len__(self):

        return len(self.videos)

    def _sample_aug_params(self):
        return {
            "hflip": random.random() < 0.5,
            "brightness": random.uniform(0.85, 1.15) if random.random() < 0.5 else 1.0,
            "contrast": random.uniform(0.85, 1.15) if random.random() < 0.5 else 1.0,
            "color": random.uniform(0.85, 1.15) if random.random() < 0.4 else 1.0,
            "jpeg_quality": random.randint(45, 90) if random.random() < 0.35 else None,
            "blur_radius": random.uniform(0.3, 1.0) if random.random() < 0.2 else None,
            "crop_scale": random.uniform(0.88, 1.0) if random.random() < 0.4 else 1.0,
            "crop_rx": random.random(),
            "crop_ry": random.random(),
        }

    def _apply_aug(self, image, params):
        if params["hflip"]:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if params["crop_scale"] < 1.0:
            w, h = image.size
            nw = max(1, int(round(w * params["crop_scale"])))
            nh = max(1, int(round(h * params["crop_scale"])))
            left = int(round((w - nw) * params["crop_rx"]))
            top = int(round((h - nh) * params["crop_ry"]))
            image = image.crop((left, top, left + nw, top + nh)).resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
            )
        if params["brightness"] != 1.0:
            image = ImageEnhance.Brightness(image).enhance(params["brightness"])
        if params["contrast"] != 1.0:
            image = ImageEnhance.Contrast(image).enhance(params["contrast"])
        if params["color"] != 1.0:
            image = ImageEnhance.Color(image).enhance(params["color"])
        if params["blur_radius"] is not None:
            image = image.filter(ImageFilter.GaussianBlur(radius=params["blur_radius"]))
        if params["jpeg_quality"] is not None:
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=params["jpeg_quality"])
            buf.seek(0)
            image = Image.open(buf).convert("RGB")
        return image

    def __getitem__(self, index):

        video = self.videos[index]
        aug_params = self._sample_aug_params() if self.augment else None

        frames = []

        for frame_path in video["frames"]:

            with Image.open(frame_path) as img:
                image = img.convert("RGB")

            if image.size != (IMAGE_SIZE, IMAGE_SIZE):
                image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)

            if aug_params is not None:
                image = self._apply_aug(image, aug_params)

            image_array = np.array(
                image,
                dtype=np.float32
            ) / 255.0

            tensor = torch.from_numpy(image_array).permute(2, 0, 1)
            tensor = (tensor - self.mean) / self.std

            frames.append(tensor)

        # Video karelerini tek tensörde birleştir
        video_tensor = torch.stack(frames)

        # Video etiketini tensöre dönüştür
        label_tensor = torch.tensor(
            video["label"],
            dtype=torch.long
        )

        return video_tensor, label_tensor



    # ==========================================
    # 3. DATASET OLUŞTURMA
    # ==========================================

  
# ==========================================
# 3. DATASET OLUŞTURMA
# ==========================================

if __name__ == "__main__":

    train_dataset = DeepfakeDataset(TRAIN_CSV)

    validation_dataset = DeepfakeDataset(
        VALIDATION_CSV
    )

    # ==========================================
    # 4. DATALOADER OLUŞTURMA
    # ==========================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    # ==========================================
    # 5. GPU KONTROLÜ
    # ==========================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nKullanılan cihaz:", device)

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # ==========================================
    # 6. DATALOADER TESTİ
    # ==========================================

    print("\n" + "=" * 50)
    print("DATALOADER TEST SONUCLARI")
    print("=" * 50)

    videos, labels = next(iter(train_loader))

    print("\nEğitim verisi:")
    print("Video tensor boyutu:", videos.shape)
    print("Etiket tensor boyutu:", labels.shape)
    print("Etiketler:", labels.tolist())

    print("\nDoğrulama verisi:")

    val_videos, val_labels = next(
        iter(validation_loader)
    )

    print("Video tensor boyutu:", val_videos.shape)
    print("Etiket tensor boyutu:", val_labels.shape)
    print("Etiketler:", val_labels.tolist())

    print("\nVeri tipi:", videos.dtype)
    print("Minimum değer:", videos.min().item())
    print("Maksimum değer:", videos.max().item())

    print("\nDATALOADER TESTI BASARILI!")
