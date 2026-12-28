import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


YUNET_PATH = Path("models/face_detection_yunet_2023mar.onnx")
SFACE_PATH = Path("models/face_recognition_sface_2021dec.onnx")
TRAIN_CSV = Path("data/processed/face_train_metadata.csv")
VAL_CSV = Path("data/processed/face_val_metadata.csv")

_thread_local = threading.local()


def get_models():
    models = getattr(_thread_local, "models", None)
    if models is None:
        det = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (224, 224), 0.4, 0.3, 5)
        rec = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")
        models = (det, rec)
        _thread_local.models = models
    return models


def extract_video_embedding(video_id: str, frame_paths: list[str]):
    det, rec = get_models()
    # 3 temsili kare kullan (2., 5., 8. kareler) -> hız + kararlılık
    pick_indices = [1, 4, 7] if len(frame_paths) >= 8 else list(range(len(frame_paths)))
    feats = []
    for idx in pick_indices:
        img = cv2.imread(frame_paths[idx])
        if img is None:
            continue
        h, w = img.shape[:2]
        det.setInputSize((w, h))
        _, faces = det.detect(img)
        if faces is None or len(faces) == 0:
            continue
        best_face = max(faces, key=lambda f: float(f[14]) ** 2 * max(1.0, float(f[2]) * float(f[3])))
        aligned = rec.alignCrop(img, best_face)
        feat = rec.feature(aligned).reshape(-1).astype(np.float32)
        norm = np.linalg.norm(feat)
        if norm > 1e-8:
            feats.append(feat / norm)

    if not feats:
        return video_id, None

    mean_feat = np.mean(feats, axis=0)
    norm = np.linalg.norm(mean_feat)
    if norm > 1e-8:
        mean_feat = mean_feat / norm
    return video_id, mean_feat


def compute_embeddings(df: pd.DataFrame, workers: int = 8):
    grouped = []
    for vid, grp in df.groupby("video_id", sort=True):
        grp = grp.sort_values("frame_index")
        grouped.append(
            (
                vid,
                int(grp["label"].iloc[0]),
                str(grp["source"].iloc[0]),
                grp["frame_path"].tolist(),
            )
        )

    emb_map = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(extract_video_embedding, vid, paths): (vid, lbl, src)
            for vid, lbl, src, paths in grouped
        }
        for fut in as_completed(futs):
            vid, feat = fut.result()
            if feat is not None:
                emb_map[vid] = feat

    meta = []
    matrix = []
    for vid, lbl, src, _ in grouped:
        if vid in emb_map:
            meta.append({"video_id": vid, "label": lbl, "source": src})
            matrix.append(emb_map[vid])

    return pd.DataFrame(meta), np.vstack(matrix).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="SFace ile Train-Validation Kimlik Sızıntısı Analizi")
    parser.add_argument("--train-csv", type=str, default=str(TRAIN_CSV))
    parser.add_argument("--val-csv", type=str, default=str(VAL_CSV))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if not SFACE_PATH.is_file():
        raise FileNotFoundError(f"SFace modeli bulunamadı: {SFACE_PATH}")

    t0 = time.time()
    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)

    print("=" * 60)
    print("KİMLİK / KİŞİ BAZLI VERİ SIZINTISI ANALİZİ (SFace)")
    print("=" * 60)

    print("Train yüz embedding'leri çıkarılıyor...")
    train_meta, train_emb = compute_embeddings(train_df, workers=args.workers)
    print(f"Train embedding: {train_emb.shape} ({time.time() - t0:.1f}s)")

    t1 = time.time()
    print("Validation yüz embedding'leri çıkarılıyor...")
    val_meta, val_emb = compute_embeddings(val_df, workers=args.workers)
    print(f"Val embedding:   {val_emb.shape} ({time.time() - t1:.1f}s)")

    # Kosinüs benzerliği: val x train
    sim_matrix = val_emb @ train_emb.T
    best_idx = np.argmax(sim_matrix, axis=1)
    best_sim = sim_matrix[np.arange(len(val_meta)), best_idx]

    val_meta["max_train_sim"] = best_sim
    val_meta["nearest_train_id"] = train_meta["video_id"].iloc[best_idx].values
    val_meta["nearest_train_label"] = train_meta["label"].iloc[best_idx].values
    val_meta["nearest_train_source"] = train_meta["source"].iloc[best_idx].values

    print("\n" + "-" * 60)
    print("GENEL KİMLİK BENZERLİĞİ (SFace resmi eşik = 0.363)")
    print("-" * 60)
    for thresh in (0.363, 0.45, 0.55):
        cnt = int((val_meta["max_train_sim"] >= thresh).sum())
        pct = 100.0 * cnt / len(val_meta)
        print(f"max_sim >= {thresh:.3f} : {cnt:4d} / {len(val_meta)} (%{pct:.1f})")

    print("\n" + "-" * 60)
    print("KAYNAK BAZLI KİMLİK ÇAKIŞMASI (eşik >= 0.45)")
    print("-" * 60)
    for src, grp in val_meta.groupby("source"):
        c36 = int((grp["max_train_sim"] >= 0.363).sum())
        c45 = int((grp["max_train_sim"] >= 0.45).sum())
        c55 = int((grp["max_train_sim"] >= 0.55).sum())
        same_lbl = int(((grp["max_train_sim"] >= 0.45) & (grp["label"] == grp["nearest_train_label"])).sum())
        print(
            f"{src:<20} | N={len(grp):4d} | >=0.363: {100*c36/len(grp):5.1f}% | "
            f">=0.45: {100*c45/len(grp):5.1f}% (aynı etiket: {same_lbl}) | >=0.55: {100*c55/len(grp):5.1f}%"
        )

    out_csv = Path("data/processed/identity_leakage_audit.csv")
    val_meta.to_csv(out_csv, index=False)
    print(f"\nDetaylı kimlik analizi kaydedildi: {out_csv}")
    print(f"Toplam süre: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
