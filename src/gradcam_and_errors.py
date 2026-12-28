import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data_loader import DeepfakeDataset
from model import DeepfakeCNNLSTM


MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def load_video_tensor(frame_paths: list[str]):
    frames = []
    raws = []
    for p in frame_paths:
        with Image.open(p) as img:
            rgb = img.convert("RGB")
            if rgb.size != (224, 224):
                rgb = rgb.resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.array(rgb, dtype=np.float32) / 255.0
            raws.append((arr * 255).astype(np.uint8))
            t = torch.from_numpy(arr).permute(2, 0, 1)
            frames.append((t - MEAN) / STD)
    return torch.stack(frames).unsqueeze(0), raws


def compute_gradcam_for_video(model, video_tensor, device, target_class=1):
    """Son EfficientNet konvolüsyon bloğu üzerinde her kare için Grad-CAM üretir."""
    activations = []
    gradients = []

    target_layer = model.cnn.features[-1]

    def fwd_hook(_module, _inp, output):
        activations.append(output)

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.eval()
    model.zero_grad(set_to_none=True)

    # cuDNN RNN backward yalnızca train modunda desteklendiği için LSTM için geçici mod
    # (dropout=0 ve eval BatchNorm koruyarak)
    lstm_training_prev = model.lstm.training
    lstm_dropout_prev = model.lstm.dropout
    model.lstm.train()
    model.lstm.dropout = 0.0

    try:
        x = video_tensor.to(device).requires_grad_(True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        score = logits[0, target_class]
        score.backward()

        act = activations[0].detach()   # (10, C, H, W)
        grad = gradients[0].detach()    # (10, C, H, W)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cams = torch.relu((weights * act).sum(dim=1))  # (10, H, W)
        cams = cams.cpu().numpy()
    finally:
        model.lstm.dropout = lstm_dropout_prev
        model.lstm.train(lstm_training_prev)
        h1.remove()
        h2.remove()

    # Orta kareyi (5. kare, indeks 4) döndür
    cam = cams[4]
    if cam.max() > 1e-8:
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    return cam, probs


def overlay_cam(rgb_uint8, cam):
    cam_resized = cv2.resize(cam, (rgb_uint8.shape[1], rgb_uint8.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = (0.55 * rgb_uint8 + 0.45 * heatmap).astype(np.uint8)
    return blended


def run_error_analysis(model, val_csv, device, out_all_csv, out_err_csv):
    ds = DeepfakeDataset(val_csv, augment=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    rows = []
    idx = 0
    model.eval()
    with torch.inference_mode():
        for videos, labels in loader:
            videos = videos.to(device)
            logits = model(videos)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            labels_np = labels.numpy()
            for i in range(len(labels_np)):
                v = ds.videos[idx]
                real_l = int(labels_np[i])
                pred_l = int(preds[i])
                rows.append(
                    {
                        "video_id": v["video_id"],
                        "video_path": v["video_path"],
                        "source": v["source"],
                        "real_label": real_l,
                        "predicted_label": pred_l,
                        "real_probability": float(probs[i, 0]),
                        "fake_probability": float(probs[i, 1]),
                        "correct": real_l == pred_l,
                        "frame_paths": ";".join(v["frames"]),
                    }
                )
                idx += 1

    df = pd.DataFrame(rows)
    df.to_csv(out_all_csv, index=False)
    errs = df[~df["correct"]].copy()
    errs["error_type"] = np.where(
        errs["real_label"] == 0,
        "Gerçek video, sahte tahmin edildi (FP)",
        "Sahte video, gerçek tahmin edildi (FN)",
    )
    errs.to_csv(out_err_csv, index=False)

    print("=" * 60)
    print(f"YENİ MODEL HATA ANALİZİ ({len(errs)}/{len(df)} hata)")
    print("=" * 60)
    for _, r in errs.iterrows():
        print(
            f"  {r['video_id']:<26} | {r['source']:<18} | "
            f"Gerçek={r['real_label']} Tahmin={r['predicted_label']} | "
            f"FakeProb={r['fake_probability']:.4f}"
        )
    return df, errs


def main():
    parser = argparse.ArgumentParser(description="Face-Crop Hata Analizi ve Grad-CAM Karşılaştırması")
    parser.add_argument("--old-csv", type=str, default="data/processed/validation_frame_metadata.csv")
    parser.add_argument("--new-csv", type=str, default="data/processed/face_val_metadata.csv")
    parser.add_argument("--old-model", type=str, default="models/best_model_balanced.pth")
    parser.add_argument("--new-model", type=str, default="models/best_model_face.pth")
    parser.add_argument("--out-gradcam", type=str, default="models/gradcam_comparison.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Yeni modeli yükle ve hata analizi yap
    new_model = DeepfakeCNNLSTM(
        hidden_size=256, num_layers=2, num_classes=2, dropout=0.3,
        unfreeze_last_blocks=4, pooling="mean"
    ).to(device)
    new_model.load_state_dict(torch.load(args.new_model, map_location=device, weights_only=True))
    new_model.eval()

    df_new, _ = run_error_analysis(
        new_model,
        args.new_csv,
        device,
        "data/processed/all_predictions_face.csv",
        "data/processed/error_analysis_face.csv",
    )

    # 2. Eski modeli yükle ve aynı 3 örnek video üzerinde Grad-CAM karşılaştır
    # (1 Celeb-real eski modelin yanıldığı & yeni modelin bildiği, 1 Fake, 1 YouTube-real)
    old_model = DeepfakeCNNLSTM(
        hidden_size=256, num_layers=2, num_classes=2, dropout=0.3,
        unfreeze_last_blocks=2, pooling="last"
    ).to(device)
    old_model.load_state_dict(torch.load(args.old_model, map_location=device, weights_only=True))
    old_model.eval()

    old_meta = pd.read_csv(args.old_csv)
    new_meta = pd.read_csv(args.new_csv)

    # video_path üzerinden eşleştir
    sample_specs = [
        ("Celeb-real", "Celeb-real (Gerçek)"),
        ("Celeb-Youtube-fake", "Celeb-Youtube-fake (Sahte)"),
        ("YouTube-real", "YouTube-real (Gerçek)"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    col_titles = [
        "Eski Giriş (Full-Frame)",
        "Eski Model Grad-CAM",
        "Yeni Giriş (Face-Crop)",
        "Yeni Model Grad-CAM",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=11, fontweight="bold")

    for row_idx, (src_name, label_txt) in enumerate(sample_specs):
        # Yeni modelin doğru bildiği yüksek güvenli örnek seç
        cand = df_new[(df_new["source"] == src_name) & (df_new["correct"])]
        if src_name == "Celeb-real":
            # Özellikle eski modelin yanıldığı (Celeb-real_317 gibi) bir örneği tercih et
            preferred = cand[cand["video_id"] == "Celeb-real_317"]
            chosen = preferred.iloc[0] if not preferred.empty else cand.iloc[0]
        else:
            chosen = cand.iloc[0]

        vpath = chosen["video_path"]
        old_paths = (
            old_meta[old_meta["video_path"] == vpath]
            .sort_values("frame_index")["frame_path"]
            .tolist()
        )
        new_paths = (
            new_meta[new_meta["video_path"] == vpath]
            .sort_values("frame_index")["frame_path"]
            .tolist()
        )

        old_tensor, old_raws = load_video_tensor(old_paths)
        new_tensor, new_raws = load_video_tensor(new_paths)

        old_cam, old_probs = compute_gradcam_for_video(old_model, old_tensor, device, target_class=1)
        new_cam, new_probs = compute_gradcam_for_video(new_model, new_tensor, device, target_class=1)

        axes[row_idx, 0].imshow(old_raws[4])
        axes[row_idx, 0].set_ylabel(label_txt, fontsize=10, fontweight="bold")
        axes[row_idx, 1].imshow(overlay_cam(old_raws[4], old_cam))
        axes[row_idx, 1].set_xlabel(f"Fake P = {old_probs[1]:.3f}", fontsize=10)

        axes[row_idx, 2].imshow(new_raws[4])
        axes[row_idx, 3].imshow(overlay_cam(new_raws[4], new_cam))
        axes[row_idx, 3].set_xlabel(f"Fake P = {new_probs[1]:.3f}", fontsize=10)

        for c in range(4):
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])

    plt.suptitle(
        "Grad-CAM Karşılaştırması: Eski Full-Frame Model vs Yeni Face-Crop Model",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(args.out_gradcam, dpi=220)
    plt.close()
    print(f"\nGrad-CAM karşılaştırması kaydedildi: {args.out_gradcam}")


if __name__ == "__main__":
    main()
