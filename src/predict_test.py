import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from data_loader import DeepfakeDataset
from model import DeepfakeCNNLSTM


def load_face_model(model_path: Path, device, unfreeze_blocks=4, pooling="mean"):
    model = DeepfakeCNNLSTM(
        hidden_size=256,
        num_layers=2,
        num_classes=2,
        dropout=0.3,
        unfreeze_last_blocks=unfreeze_blocks,
        pooling=pooling,
    ).to(device)
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.eval()
    return model


def predict_loader(model, loader, device, use_tta=True):
    probs_out = []
    labels_out = []
    with torch.inference_mode():
        for videos, labels in loader:
            videos = videos.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(videos)
                p = torch.softmax(logits.float(), dim=1)[:, 1]
                if use_tta:
                    logits_flip = model(torch.flip(videos, dims=[-1]))
                    p_flip = torch.softmax(logits_flip.float(), dim=1)[:, 1]
                    p = 0.5 * (p + p_flip)
            probs_out.extend(p.cpu().numpy())
            labels_out.extend(labels.numpy())
    return np.array(probs_out, dtype=np.float32), np.array(labels_out, dtype=np.int64)


def find_optimal_threshold(y_true, y_prob):
    best_t, best_ba = 0.5, 0.0
    for t in np.arange(0.10, 0.91, 0.01):
        ba = balanced_accuracy_score(y_true, (y_prob >= t).astype(int))
        if ba > best_ba:
            best_ba = ba
            best_t = float(t)
    return best_t, best_ba


def main():
    parser = argparse.ArgumentParser(description="518 Test Videosu için Face-Crop Ensemble + TTA Tahmini")
    parser.add_argument("--test-csv", type=str, default="data/processed/face_test_metadata.csv")
    parser.add_argument("--val-csv", type=str, default="data/processed/face_val_metadata.csv")
    parser.add_argument("--sample-sub", type=str, default="data/raw/sample_submission.csv")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["models/best_model_face.pth", "models/best_model_face_unseen_id.pth"],
        help="Bir veya daha fazla model ağırlığı (Ensemble ortalaması alınır)",
    )
    parser.add_argument("--out-sub", type=str, default="data/processed/submission_face_ensemble.csv")
    parser.add_argument("--out-detailed", type=str, default="data/processed/test_predictions_ensemble_detailed.csv")
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "last"])
    parser.add_argument("--threshold", type=float, default=-1.0, help="<0 ise validation'dan otomatik seç")
    parser.add_argument("--no-tta", action="store_true", help="Yatay çevirme TTA kapat")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_tta = not args.no_tta
    model_paths = [Path(p) for p in args.models if Path(p).is_file()]
    if not model_paths:
        raise FileNotFoundError(f"Hiçbir model dosyası bulunamadı: {args.models}")

    print("=" * 60)
    print(f"TEST TAHMİNİ (Ensemble={len(model_paths)} model | TTA={'Açık' if use_tta else 'Kapalı'} | Cihaz={device})")
    print("=" * 60)
    for mp in model_paths:
        print(f"  Model: {mp}")

    val_ds = DeepfakeDataset(args.val_csv, augment=False)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda")
    )

    test_ds = DeepfakeDataset(args.test_csv, augment=False)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda")
    )

    val_probs_list = []
    test_probs_list = []
    val_labels = None

    for mp in model_paths:
        model = load_face_model(mp, device, args.unfreeze_blocks, args.pooling)
        vp, vl = predict_loader(model, val_loader, device, use_tta=use_tta)
        tp, _ = predict_loader(model, test_loader, device, use_tta=use_tta)
        val_labels = vl
        val_probs_list.append(vp)
        test_probs_list.append(tp)
        print(f"  [{mp.name}] Val ROC-AUC: {roc_auc_score(vl, vp):.4f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ens_val_prob = np.mean(val_probs_list, axis=0)
    ens_test_prob = np.mean(test_probs_list, axis=0)
    ens_val_auc = roc_auc_score(val_labels, ens_val_prob)

    if args.threshold < 0:
        threshold, val_ba = find_optimal_threshold(val_labels, ens_val_prob)
        print(f"\nEnsemble Val ROC-AUC: {ens_val_auc:.4f} | Seçilen eşik: {threshold:.2f} (Val BalAcc: {val_ba:.4f})")
    else:
        threshold = args.threshold
        print(f"\nEnsemble Val ROC-AUC: {ens_val_auc:.4f} | Sabit eşik: {threshold:.2f}")

    # Modeller arası tutarlılık (agreement) analizi
    if len(test_probs_list) >= 2:
        p0 = (test_probs_list[0] >= threshold).astype(int)
        p1 = (test_probs_list[1] >= threshold).astype(int)
        agree = float((p0 == p1).mean() * 100.0)
        corr = float(np.corrcoef(test_probs_list[0], test_probs_list[1])[0, 1])
        mean_abs_diff = float(np.mean(np.abs(test_probs_list[0] - test_probs_list[1])))
        print(
            f"Test Seti Model Uyumu ({model_paths[0].name} vs {model_paths[1].name}): "
            f"Sınıf Uyumu=%{agree:.2f} | Korelasyon={corr:.4f} | Ort. Olasılık Farkı={mean_abs_diff:.4f}"
        )

    pred_rows = []
    for idx, v_info in enumerate(test_ds.videos):
        fname = Path(v_info["video_path"].replace("\\", "/")).name
        row = {
            "id": fname,
            "video_id": v_info["video_id"],
            "fake_probability": float(ens_test_prob[idx]),
            "real_probability": float(1.0 - ens_test_prob[idx]),
            "label": int(ens_test_prob[idx] >= threshold),
        }
        for m_i, mp in enumerate(model_paths):
            row[f"prob_{mp.stem}"] = float(test_probs_list[m_i][idx])
        pred_rows.append(row)

    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(args.out_detailed, index=False)

    sub_df = pd.read_csv(args.sample_sub)
    merged = sub_df[["id"]].merge(pred_df[["id", "label", "fake_probability"]], on="id", how="left")
    missing = int(merged["label"].isna().sum())
    if missing > 0:
        print(f"UYARI: {missing} test videosu bulunamadı, varsayılan 0 atandı.")
        merged["label"] = merged["label"].fillna(0).astype(int)
    else:
        merged["label"] = merged["label"].astype(int)

    merged[["id", "label"]].to_csv(args.out_sub, index=False)

    print("\n" + "=" * 60)
    print("ENSEMBLE + TTA TEST TAHMİNİ TAMAMLANDI")
    print("=" * 60)
    print(f"Toplam test videosu: {len(merged)}")
    print("Tahmin dağılımı (0=Gerçek, 1=Sahte):")
    print(merged["label"].value_counts().sort_index().to_string())
    print(f"\nSubmission dosyası:  {args.out_sub}")
    print(f"Detaylı olasılıklar: {args.out_detailed}")


if __name__ == "__main__":
    main()
