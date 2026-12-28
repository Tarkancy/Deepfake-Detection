import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from extract_face_frames import (
    BOX_SCALE,
    IMAGE_SIZE,
    NUM_FRAMES,
    YUNET_PATH,
    crop_square_face,
    detect_main_face,
)
from model import DeepfakeCNNLSTM


MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
MAX_FRAME_BACKTRACK = 30


def extract_faces_from_video(video_path: Path, save_crops_dir: Path | None = None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < NUM_FRAMES:
        cap.release()
        raise RuntimeError(f"Video çok kısa ({total_frames} kare, en az {NUM_FRAMES} gerekli): {video_path}")

    positions = [round(i * (total_frames - 1) / (NUM_FRAMES - 1)) for i in range(NUM_FRAMES)]
    frames = []
    bboxes = []

    for pos in positions:
        # Bazı videolar okunabilenden fazla kare bildirir; okunamayan kare yerine
        # en fazla MAX_FRAME_BACKTRACK kare geriye giderek en yakın okunabileni al
        for candidate in range(pos, max(-1, pos - MAX_FRAME_BACKTRACK - 1), -1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, candidate)
            ok, frame = cap.read()
            if ok and frame is not None:
                break
        else:
            continue
        frames.append(frame)
        bboxes.append(detect_main_face(frame))

    cap.release()

    if len(frames) < NUM_FRAMES:
        raise RuntimeError(f"Yeterli kare okunamadı ({len(frames)}/{NUM_FRAMES}): {video_path}")

    valid_idx = [i for i, b in enumerate(bboxes) if b is not None]
    faces_detected = len(valid_idx)

    if save_crops_dir is not None:
        save_crops_dir.mkdir(parents=True, exist_ok=True)

    crops_rgb = []
    for i, (frame, bbox) in enumerate(zip(frames, bboxes), 1):
        use_bbox = bbox
        if use_bbox is None and valid_idx:
            nearest = min(valid_idx, key=lambda vi: abs(vi - (i - 1)))
            use_bbox = bboxes[nearest]
        crop_bgr = crop_square_face(frame, use_bbox)
        if save_crops_dir is not None:
            cv2.imwrite(str(save_crops_dir / f"frame_{i:02d}.jpg"), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        crops_rgb.append(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

    return crops_rgb, faces_detected


def crops_to_tensor(crops_rgb: list[np.ndarray], hflip: bool = False):
    tensors = []
    for arr in crops_rgb:
        if hflip:
            arr = np.ascontiguousarray(arr[:, ::-1, :])
        img = arr.astype(np.float32) / 255.0
        t = torch.from_numpy(img).permute(2, 0, 1)
        tensors.append((t - MEAN) / STD)
    return torch.stack(tensors).unsqueeze(0)  # (1, 10, 3, 224, 224)


def predict_single_video(
    video_path: Path,
    model_path: Path,
    threshold: float = 0.79,
    tta: bool = True,
    unfreeze_blocks: int = 4,
    pooling: str = "mean",
    save_crops_dir: Path | None = None,
):
    if not video_path.is_file():
        raise FileNotFoundError(f"Video bulunamadı: {video_path}")
    if not YUNET_PATH.is_file():
        raise FileNotFoundError(f"YuNet modeli bulunamadı: {YUNET_PATH}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    crops_rgb, faces_detected = extract_faces_from_video(video_path, save_crops_dir=save_crops_dir)

    model = DeepfakeCNNLSTM(
        hidden_size=256,
        num_layers=2,
        num_classes=2,
        dropout=0.3,
        unfreeze_last_blocks=unfreeze_blocks,
        pooling=pooling,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    with torch.inference_mode():
        x_orig = crops_to_tensor(crops_rgb, hflip=False).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            p_orig = torch.softmax(model(x_orig).float(), dim=1)[0, 1].item()

        if tta:
            x_flip = crops_to_tensor(crops_rgb, hflip=True).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                p_flip = torch.softmax(model(x_flip).float(), dim=1)[0, 1].item()
            fake_prob = 0.5 * (p_orig + p_flip)
        else:
            fake_prob = p_orig

    real_prob = 1.0 - fake_prob
    label = 1 if fake_prob >= threshold else 0

    return {
        "video": str(video_path),
        "device": str(device),
        "faces_detected": faces_detected,
        "total_frames_used": NUM_FRAMES,
        "fake_probability": fake_prob,
        "real_probability": real_prob,
        "threshold": threshold,
        "tta": tta,
        "predicted_label": label,
        "verdict": "SAHTE (DEEPFAKE)" if label == 1 else "GERÇEK (REAL)",
    }


def main():
    parser = argparse.ArgumentParser(description="Tek Video Deepfake Tahmin Aracı (Face-Crop + TTA)")
    parser.add_argument("video", type=str, help="Analiz edilecek video dosyasının yolu (.mp4, .avi, .mov, .mkv)")
    parser.add_argument("--model", type=str, default="models/best_model_face.pth")
    parser.add_argument("--threshold", type=float, default=0.79)
    parser.add_argument("--no-tta", action="store_true", help="Test-Time Augmentation (yatay çevirme) kapat")
    parser.add_argument("--save-crops", type=str, default="", help="Kırpılan 10 yüz karesini kaydedilecek klasör")
    args = parser.parse_args()

    res = predict_single_video(
        video_path=Path(args.video),
        model_path=Path(args.model),
        threshold=args.threshold,
        tta=not args.no_tta,
        save_crops_dir=Path(args.save_crops) if args.save_crops else None,
    )

    print("=" * 55)
    print("TEK VİDEO DEEPFAKE ANALİZ SONUCU")
    print("=" * 55)
    print(f"Video:              {res['video']}")
    print(f"Cihaz:              {res['device']} | TTA: {'Açık' if res['tta'] else 'Kapalı'}")
    print(f"Yüz tespit edilen:  {res['faces_detected']}/{res['total_frames_used']} kare")
    if res["faces_detected"] == 0:
        print("UYARI: Videoda net yüz tespit edilemedi; tahmin güvenilir olmayabilir!")
    print(f"Gerçek Olasılığı:   %{res['real_probability'] * 100:.2f}")
    print(f"Sahte Olasılığı:    %{res['fake_probability'] * 100:.2f}")
    print(f"Karar Eşiği:        {res['threshold']:.2f}")
    print("-" * 55)
    print(f"SONUÇ:              {res['verdict']}")
    print("=" * 55)


if __name__ == "__main__":
    main()
