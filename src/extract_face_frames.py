import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


YUNET_PATH = Path("models/face_detection_yunet_2023mar.onnx")
FACE_ROOT = Path("data/processed/face_frames")

SPLIT_CONFIG = {
    "train": {
        "input_csv": Path("data/processed/train_split.csv"),
        "output_dir": FACE_ROOT / "train",
        "output_csv": Path("data/processed/face_train_metadata.csv"),
    },
    "val": {
        "input_csv": Path("data/processed/validation_split.csv"),
        "output_dir": FACE_ROOT / "val",
        "output_csv": Path("data/processed/face_val_metadata.csv"),
    },
    "test": {
        "input_csv": Path("data/processed/test_metadata.csv"),
        "output_dir": FACE_ROOT / "test",
        "output_csv": Path("data/processed/face_test_metadata.csv"),
    },
}

IMAGE_SIZE = 224
NUM_FRAMES = 10
BOX_SCALE = 1.5  # %25 margin her yönde (yüz sınırındaki deepfake izlerini korur)

_thread_local = threading.local()


def get_detector(score_threshold=0.55):
    attr = f"detector_{int(score_threshold * 100)}"
    det = getattr(_thread_local, attr, None)
    if det is None:
        det = cv2.FaceDetectorYN.create(
            str(YUNET_PATH),
            "",
            (320, 320),
            score_threshold=score_threshold,
            nms_threshold=0.3,
            top_k=5,
        )
        setattr(_thread_local, attr, det)
    return det


def detect_main_face(frame_bgr):
    h, w = frame_bgr.shape[:2]
    max_side = max(h, w)
    scale = 1.0
    if max_side > 640:
        scale = 640.0 / max_side
        small = cv2.resize(
            frame_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = frame_bgr

    sh, sw = small.shape[:2]

    for thresh in (0.55, 0.35):
        det = get_detector(thresh)
        det.setInputSize((sw, sh))
        _, faces = det.detect(small)
        if faces is not None and len(faces) > 0:
            # En belirgin yüzü seç: güven^2 * alan
            best_face = max(
                faces,
                key=lambda f: float(f[14]) ** 2 * max(1.0, float(f[2]) * float(f[3])),
            )
            x, y, bw, bh = best_face[:4] / scale
            return (float(x), float(y), float(bw), float(bh))

    return None


def crop_square_face(frame_bgr, bbox):
    h, w = frame_bgr.shape[:2]

    if bbox is None:
        # Yedek: görüntünün ortasından kare kırp (en-boy oranını bozmadan)
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        crop = frame_bgr[y1 : y1 + side, x1 : x1 + side]
    else:
        x, y, bw, bh = bbox
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        side = max(bw, bh) * BOX_SCALE

        x1 = int(round(cx - side / 2.0))
        y1 = int(round(cy - side / 2.0))
        x2 = int(round(cx + side / 2.0))
        y2 = int(round(cy + side / 2.0))

        # Sınır dışına taşarsa yansıtma yerine sınır pikseli ile doldur (1:1 oranı koru)
        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - w)
        pad_bottom = max(0, y2 - h)

        cx1 = max(0, x1)
        cy1 = max(0, y1)
        cx2 = min(w, x2)
        cy2 = min(h, y2)

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            side_fb = min(h, w)
            crop = frame_bgr[
                (h - side_fb) // 2 : (h + side_fb) // 2,
                (w - side_fb) // 2 : (w + side_fb) // 2,
            ]
        elif pad_left or pad_top or pad_right or pad_bottom:
            crop = cv2.copyMakeBorder(
                crop,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_REPLICATE,
            )

    interp = cv2.INTER_AREA if crop.shape[0] > IMAGE_SIZE else cv2.INTER_CUBIC
    return cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interp)


def make_video_id(video_path: Path, folder: str) -> str:
    safe_folder = folder.replace(" ", "_").replace("/", "_").replace("\\", "_")
    return f"{safe_folder}_{video_path.stem}"


def process_single_video(row_dict, output_dir: Path, overwrite: bool = False):
    video_path = Path(row_dict["video_path"])
    folder = str(row_dict.get("folder", video_path.parent.name))
    raw_label = row_dict.get("label", None)
    label = -1 if pd.isna(raw_label) else int(raw_label)

    video_id = make_video_id(video_path, folder)
    video_out = output_dir / video_id

    # Önceden tamamlanmış mı kontrol et
    if not overwrite and video_out.exists():
        existing = sorted(video_out.glob("frame_*.jpg"))
        if len(existing) == NUM_FRAMES:
            # Sadece dosya boyutları > 0 ise hızlıca atla
            if all(p.stat().st_size > 500 for p in existing):
                records = [
                    {
                        "video_id": video_id,
                        "video_path": str(video_path),
                        "frame_path": str(p),
                        "source": folder,
                        "label": label,
                        "frame_index": idx,
                        "face_detected": 1,
                    }
                    for idx, p in enumerate(existing, 1)
                ]
                return {"status": "skipped", "records": records, "faces_found": NUM_FRAMES}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"status": "failed", "reason": f"Açılamadı: {video_path}", "records": []}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < NUM_FRAMES:
        cap.release()
        return {
            "status": "failed",
            "reason": f"Yetersiz kare ({total_frames}): {video_path}",
            "records": [],
        }

    positions = [
        round(i * (total_frames - 1) / (NUM_FRAMES - 1))
        for i in range(NUM_FRAMES)
    ]

    sampled_frames = []
    bboxes = []
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, frame = cap.read()
        if not ok or frame is None:
            sampled_frames.append(None)
            bboxes.append(None)
            continue
        sampled_frames.append(frame)
        bboxes.append(detect_main_face(frame))

    cap.release()

    # Eksik okuma varsa videoyu CSV'ye yarım yazma
    if any(f is None for f in sampled_frames):
        return {
            "status": "failed",
            "reason": f"Eksik kare okundu: {video_path}",
            "records": [],
        }

    # Yüz bulunamayan nadir kareler için aynı videodaki en yakın bulunan yüz kutusunu kullan
    valid_indices = [i for i, b in enumerate(bboxes) if b is not None]
    faces_found = len(valid_indices)

    video_out.mkdir(parents=True, exist_ok=True)
    for old in video_out.glob("frame_*.jpg"):
        old.unlink()

    records = []
    for idx, (frame, bbox) in enumerate(zip(sampled_frames, bboxes), 1):
        detected_flag = 1
        use_bbox = bbox
        if use_bbox is None:
            detected_flag = 0
            if valid_indices:
                nearest = min(valid_indices, key=lambda vi: abs(vi - (idx - 1)))
                use_bbox = bboxes[nearest]

        face_img = crop_square_face(frame, use_bbox)
        frame_path = video_out / f"frame_{idx:02d}.jpg"
        ok = cv2.imwrite(
            str(frame_path),
            face_img,
            [int(cv2.IMWRITE_JPEG_QUALITY), 95],
        )
        if not ok:
            return {"status": "failed", "reason": f"Yazma hatası: {frame_path}", "records": []}

        records.append(
            {
                "video_id": video_id,
                "video_path": str(video_path),
                "frame_path": str(frame_path),
                "source": folder,
                "label": label,
                "frame_index": idx,
                "face_detected": detected_flag,
            }
        )

    return {"status": "ok", "records": records, "faces_found": faces_found}


def extract_split(split_name: str, workers: int, limit: int, overwrite: bool):
    cfg = SPLIT_CONFIG[split_name]
    df = pd.read_csv(cfg["input_csv"])
    if limit > 0:
        df = df.head(limit)

    output_dir: Path = cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"FACE CROP KARE ÇIKARMA — SPLIT: {split_name.upper()} ({len(df)} video)")
    print("=" * 60)

    t0 = time.time()
    all_records = []
    ok_count = 0
    skip_count = 0
    fail_count = 0
    total_faces = 0
    zero_face_videos = 0

    rows = df.to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(process_single_video, r, output_dir, overwrite)
            for r in rows
        ]
        done = 0
        for fut in as_completed(futures):
            done += 1
            res = fut.result()
            status = res["status"]
            if status == "ok":
                ok_count += 1
                all_records.extend(res["records"])
                total_faces += res["faces_found"]
                if res["faces_found"] == 0:
                    zero_face_videos += 1
            elif status == "skipped":
                skip_count += 1
                all_records.extend(res["records"])
                total_faces += res["faces_found"]
            else:
                fail_count += 1
                if fail_count <= 10:
                    print("HATA:", res.get("reason", "bilinmeyen"))

            if done % 250 == 0 or done == len(rows):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(rows) - done) / max(rate, 1e-6)
                print(
                    f"[{split_name}] {done}/{len(rows)} | "
                    f"Yeni: {ok_count} | Atlanan: {skip_count} | Hatalı: {fail_count} | "
                    f"{rate:.1f} vid/sn | Kalan: ~{eta:.0f}s",
                    flush=True,
                )

    out_df = pd.DataFrame(all_records)
    if not out_df.empty:
        out_df = out_df.sort_values(["video_id", "frame_index"]).reset_index(drop=True)

    # Sadece limit=0 (tam koşu) ise metadata CSV'yi yaz
    if limit == 0:
        out_df.to_csv(cfg["output_csv"], index=False)
        print(f"CSV kaydedildi: {cfg['output_csv']} ({len(out_df)} satır)")

    total_ok_videos = ok_count + skip_count
    det_rate = (
        100.0 * total_faces / (total_ok_videos * NUM_FRAMES)
        if total_ok_videos > 0
        else 0.0
    )
    print(
        f"Özet [{split_name}]: Başarılı={total_ok_videos}, Hatalı={fail_count}, "
        f"Yüz tespit oranı=%{det_rate:.2f}, Hiç yüz bulunamayan video={zero_face_videos}, "
        f"Süre={time.time() - t0:.1f}s\n"
    )


def main():
    parser = argparse.ArgumentParser(description="YuNet ile Yüz Kırpmalı Kare Çıkarma")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Hızlı test için video sınırı")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not YUNET_PATH.is_file():
        raise FileNotFoundError(f"YuNet modeli bulunamadı: {YUNET_PATH}")

    splits = ["val", "train", "test"] if args.split == "all" else [args.split]
    for sp in splits:
        extract_split(sp, workers=args.workers, limit=args.limit, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
