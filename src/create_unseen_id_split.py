import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering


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
        best_face = max(
            faces,
            key=lambda f: float(f[14]) ** 2 * max(1.0, float(f[2]) * float(f[3])),
        )
        aligned = rec.alignCrop(img, best_face)
        feat = rec.feature(aligned).reshape(-1).astype(np.float32)
        norm = np.linalg.norm(feat)
        if norm > 1e-8:
            feats.append(feat / norm)

    if not feats:
        return video_id, np.zeros(128, dtype=np.float32)

    mean_feat = np.mean(feats, axis=0)
    norm = np.linalg.norm(mean_feat)
    if norm > 1e-8:
        mean_feat = mean_feat / norm
    return video_id, mean_feat


def main():
    parser = argparse.ArgumentParser(description="59 Ünlü Kümeli Kişi-Ayrık (Unseen-Celebrity) Split")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=str, default="data/processed/sface_embeddings.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    df_tr = pd.read_csv(TRAIN_CSV)
    df_va = pd.read_csv(VAL_CSV)
    full_df = pd.concat([df_tr, df_va], ignore_index=True)

    grouped = []
    for vid, grp in full_df.groupby("video_id", sort=True):
        grp = grp.sort_values("frame_index")
        if len(grp) != 10:
            continue
        grouped.append(
            (
                vid,
                int(grp["label"].iloc[0]),
                str(grp["source"].iloc[0]),
                grp["frame_path"].tolist(),
            )
        )

    meta = pd.DataFrame(
        [{"video_id": vid, "label": lbl, "source": src} for vid, lbl, src, _ in grouped]
    )

    cache_path = Path(args.cache)
    X = None
    if cache_path.is_file():
        npz = np.load(cache_path, allow_pickle=True)
        if list(npz["video_ids"]) == list(meta["video_id"]):
            X = npz["embeddings"].astype(np.float32)
            print(f"Embedding önbellekten yüklendi: {cache_path} ({X.shape})")

    if X is None:
        print(f"Toplam video: {len(grouped)} — SFace embedding çıkarılıyor...")
        emb_map = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(extract_video_embedding, vid, paths) for vid, _, _, paths in grouped]
            for fut in as_completed(futs):
                vid, feat = fut.result()
                emb_map[vid] = feat
        X = np.vstack([emb_map[vid] for vid in meta["video_id"]]).astype(np.float32)
        np.savez_compressed(cache_path, video_ids=meta["video_id"].values, embeddings=X)

    # 1. Yalnızca Celeb-real videolarını kümele (face-swap köprüleri olmadan 59 gerçek ünlü!)
    cr_idx = np.where(meta["source"].values == "Celeb-real")[0]
    cr_cl = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average", distance_threshold=0.55
    ).fit_predict(X[cr_idx])

    celeb_ids = sorted(set(cr_cl))
    print(f"Celeb-real içinden çıkarılan benzersiz ünlü sayısı: {len(celeb_ids)}")

    # Her ünlünün normalize centroid vektörü
    centroids = []
    for cid in celeb_ids:
        c_vec = X[cr_idx[cr_cl == cid]].mean(axis=0)
        c_vec /= max(np.linalg.norm(c_vec), 1e-8)
        centroids.append(c_vec)
    centroids = np.vstack(centroids).astype(np.float32)  # (59, 128)

    # 12 ünlüyü (%20) tamamen unseen validation olarak ayır
    perm_celebs = rng.permutation(len(celeb_ids))
    n_val_celebs = max(1, round(len(celeb_ids) * 0.20))
    val_celeb_set = set(perm_celebs[:n_val_celebs].tolist())
    train_celeb_set = set(perm_celebs[n_val_celebs:].tolist())

    # Celeb-real ataması
    val_indices = []
    train_indices = []
    excluded_bridges = 0

    for local_i, global_i in enumerate(cr_idx):
        cid = int(cr_cl[local_i])
        if cid in val_celeb_set:
            val_indices.append(global_i)
        else:
            train_indices.append(global_i)

    # 2. Celeb-Youtube-fake ataması (en yakın ünlü centroidine göre + çapraz köprü temizliği)
    fk_idx = np.where(meta["source"].values == "Celeb-Youtube-fake")[0]
    sim_fk_to_celebs = X[fk_idx] @ centroids.T  # (N_fake, 59)
    val_celeb_list = sorted(val_celeb_set)
    train_celeb_list = sorted(train_celeb_set)

    for local_i, global_i in enumerate(fk_idx):
        sims = sim_fk_to_celebs[local_i]
        best_cid = int(np.argmax(sims))
        max_val_sim = float(sims[val_celeb_list].max())
        max_tr_sim = float(sims[train_celeb_list].max())

        if best_cid in val_celeb_set:
            # Sadece gerçekten unseen ünlüye aitse (train ünlülerine güçlü benzemiyorsa) val'e koy
            if max_tr_sim < 0.45:
                val_indices.append(global_i)
            else:
                excluded_bridges += 1
        else:
            # Train'de unseen ünlü yüzü sızdıran köprü fake'leri hariç tut
            if max_val_sim < 0.45:
                train_indices.append(global_i)
            else:
                excluded_bridges += 1

    # 3. YouTube-real küme bazlı %20 bölünme
    yt_idx = np.where(meta["source"].values == "YouTube-real")[0]
    yt_cl = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average", distance_threshold=0.55
    ).fit_predict(X[yt_idx])
    yt_clusters = sorted(set(yt_cl))
    perm_yt = rng.permutation(yt_clusters)
    n_val_yt = max(1, round(len(yt_clusters) * 0.20))
    val_yt_set = set(perm_yt[:n_val_yt].tolist())

    for local_i, global_i in enumerate(yt_idx):
        if int(yt_cl[local_i]) in val_yt_set:
            val_indices.append(global_i)
        else:
            train_indices.append(global_i)

    tr_idx = np.array(sorted(train_indices))
    va_idx = np.array(sorted(val_indices))

    # Çapraz benzerlik doğrulaması
    sim_va_tr = X[va_idx] @ X[tr_idx].T
    max_sim = sim_va_tr.max(axis=1)
    va_meta = meta.iloc[va_idx].copy()
    va_meta["max_train_sim"] = max_sim

    print("\n" + "=" * 60)
    print("KİŞİ-AYRIK (UNSEEN-CELEBRITY) SPLIT ÖZETİ")
    print("=" * 60)
    print(f"Eğitim ünlüleri: {len(train_celeb_set)} | Doğrulama (unseen) ünlüleri: {len(val_celeb_set)}")
    print(f"Train video: {len(tr_idx)} | Val video: {len(va_idx)} | Çıkarılan köprü video: {excluded_bridges}")
    print("\nDoğrulama kaynak dağılımı:")
    for src, grp in va_meta.groupby("source"):
        c45 = int((grp["max_train_sim"] >= 0.45).sum())
        c55 = int((grp["max_train_sim"] >= 0.55).sum())
        print(
            f"  {src:<20} | N={len(grp):4d} | max_sim>=0.45: {100*c45/len(grp):5.1f}% | "
            f"max_sim>=0.55: {100*c55/len(grp):5.1f}%"
        )

    tr_vids = set(meta.iloc[tr_idx]["video_id"])
    va_vids = set(meta.iloc[va_idx]["video_id"])

    out_train = Path("data/processed/face_train_unseen_id.csv")
    out_val = Path("data/processed/face_val_unseen_id.csv")
    full_df[full_df["video_id"].isin(tr_vids)].to_csv(out_train, index=False)
    full_df[full_df["video_id"].isin(va_vids)].to_csv(out_val, index=False)
    print(f"\nKaydedildi:\n  {out_train}\n  {out_val}")
    print(f"Süre: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
