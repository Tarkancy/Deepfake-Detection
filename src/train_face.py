import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from data_loader import DeepfakeDataset
from model import DeepfakeCNNLSTM


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_epoch(model, loader, criterion, device, use_amp, sources):
    model.eval()
    total_loss = 0.0
    total = 0

    all_labels = []
    all_probs = []
    all_preds = []

    with torch.inference_mode():
        for videos, labels in loader:
            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(videos)
                loss = criterion(outputs, labels)

            probs = torch.softmax(outputs.float(), dim=1)[:, 1]
            preds = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)
    y_pred = np.array(all_preds)

    val_loss = total_loss / max(total, 1)
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    overall_auc = roc_auc_score(y_true, y_prob)

    fake_prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    fake_rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    fake_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    real_prec = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    real_rec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    real_f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    # Kaynak bazlı metrikler (kestirme kontrolü)
    src_metrics = {}
    fake_mask = y_true == 1
    for src in sorted(set(sources)):
        mask = sources == src
        src_metrics[f"{src}_acc"] = accuracy_score(y_true[mask], y_pred[mask])
        real_src_mask = mask & (y_true == 0)
        if real_src_mask.sum() > 0 and fake_mask.sum() > 0:
            pair = real_src_mask | fake_mask
            src_metrics[f"{src}_auc"] = roc_auc_score(y_true[pair], y_prob[pair])

    return {
        "loss": val_loss,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "overall_auc": overall_auc,
        "fake_precision": fake_prec,
        "fake_recall": fake_rec,
        "fake_f1": fake_f1,
        "real_precision": real_prec,
        "real_recall": real_rec,
        "real_f1": real_f1,
        "src_metrics": src_metrics,
        "y_true": y_true,
        "y_prob": y_prob,
    }


def find_best_threshold(y_true, y_prob):
    best_t, best_ba = 0.5, 0.0
    for t in np.arange(0.10, 0.91, 0.02):
        ba = balanced_accuracy_score(y_true, (y_prob >= t).astype(int))
        if ba > best_ba:
            best_ba = ba
            best_t = float(t)
    return best_t, best_ba


def main():
    parser = argparse.ArgumentParser(description="Face-Crop Deepfake CNN-LSTM Eğitimi")
    parser.add_argument("--train-csv", type=str, default="data/processed/face_train_metadata.csv")
    parser.add_argument("--val-csv", type=str, default="data/processed/face_val_metadata.csv")
    parser.add_argument("--model-out", type=str, default="models/best_model_face.pth")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--cnn-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "last"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model_path = Path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DEEPFAKE FACE-CROP CNN-LSTM EĞİTİMİ")
    print("=" * 60)
    print(f"Cihaz: {device} | AMP: {use_amp} | Batch: {args.batch_size} | Pooling: {args.pooling}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_dataset = DeepfakeDataset(args.train_csv, augment=True)
    val_dataset = DeepfakeDataset(args.val_csv, augment=False)
    val_sources = np.array([v["source"] for v in val_dataset.videos])

    labels = [v["label"] for v in train_dataset.videos]
    class_counts = np.bincount(labels, minlength=2)
    class_weights = torch.tensor(
        len(labels) / (2.0 * np.maximum(class_counts, 1)),
        dtype=torch.float32,
        device=device,
    )

    print(f"Eğitim dağılımı -> Gerçek: {class_counts[0]} | Sahte: {class_counts[1]}")
    print(f"Sınıf ağırlıkları: {class_weights.tolist()}")

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": (device.type == "cuda"),
    }
    if args.workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    model = DeepfakeCNNLSTM(
        hidden_size=256,
        num_layers=2,
        num_classes=2,
        dropout=0.3,
        unfreeze_last_blocks=args.unfreeze_blocks,
        pooling=args.pooling,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parametreler -> Toplam: {total_params:,} | Eğitilebilir: {trainable_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    cnn_params = [p for p in model.cnn.parameters() if p.requires_grad]
    other_params = [
        p for name, p in model.named_parameters()
        if not name.startswith("cnn.") and p.requires_grad
    ]

    optimizer = optim.AdamW(
        [
            {"params": cnn_params, "lr": args.cnn_lr},
            {"params": other_params, "lr": args.head_lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_score = 0.0
    best_epoch = 0
    best_metrics = None
    early_stop = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for videos, batch_labels in train_loader:
            videos = videos.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(videos)
                loss = criterion(outputs, batch_labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss += loss.item() * batch_labels.size(0)
            tr_correct += (outputs.argmax(dim=1) == batch_labels).sum().item()
            tr_total += batch_labels.size(0)

        scheduler.step()

        train_loss = tr_loss / max(tr_total, 1)
        train_acc = tr_correct / max(tr_total, 1)

        val_m = evaluate_epoch(model, val_loader, criterion, device, use_amp, val_sources)
        celeb_auc = val_m["src_metrics"].get("Celeb-real_auc", val_m["overall_auc"])
        yt_auc = val_m["src_metrics"].get("YouTube-real_auc", val_m["overall_auc"])
        celeb_acc = val_m["src_metrics"].get("Celeb-real_acc", 0.0)
        yt_acc = val_m["src_metrics"].get("YouTube-real_acc", 0.0)

        # Seçim metriği: Celeb-real vs Fake AUC ağırlıklı (kestirmeyi önlemek için)
        selection_score = 0.6 * celeb_auc + 0.4 * val_m["overall_auc"]
        best_t, best_t_ba = find_best_threshold(val_m["y_true"], val_m["y_prob"])

        elapsed = time.time() - t0
        print(
            f"\nEpoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:.1f}s) | "
            f"LR(cnn/head)={optimizer.param_groups[0]['lr']:.2e}/{optimizer.param_groups[1]['lr']:.2e}"
        )
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(
            f"  Val Loss:   {val_m['loss']:.4f} | Acc: {val_m['accuracy']:.4f} | "
            f"BalAcc@0.5: {val_m['balanced_accuracy']:.4f} | BestBalAcc@{best_t:.2f}: {best_t_ba:.4f}"
        )
        print(
            f"  ROC-AUC -> Genel: {val_m['overall_auc']:.4f} | "
            f"Celeb-real vs Fake: {celeb_auc:.4f} | YouTube-real vs Fake: {yt_auc:.4f}"
        )
        print(
            f"  Doğruluk -> Celeb-real: {celeb_acc:.4f} | YouTube-real: {yt_acc:.4f} | "
            f"Fake: {val_m['fake_recall']:.4f} | Real F1: {val_m['real_f1']:.4f} | Fake F1: {val_m['fake_f1']:.4f}"
        )

        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch
            best_metrics = (val_m, celeb_auc, yt_auc, celeb_acc, yt_acc, best_t, best_t_ba)
            torch.save(model.state_dict(), model_path)
            print(f"  >>> EN İYİ MODEL KAYDEDİLDİ! (Seçim Skoru: {selection_score:.4f})", flush=True)
            early_stop = 0
        else:
            early_stop += 1
            print(f"  İyileşme yok ({early_stop}/{args.patience})", flush=True)
            if early_stop >= args.patience:
                print("\nEarly stopping devreye girdi!")
                break

    print("\n" + "=" * 60)
    print("FACE-CROP MODEL EĞİTİMİ TAMAMLANDI")
    print("=" * 60)
    if best_metrics is not None:
        val_m, celeb_auc, yt_auc, celeb_acc, yt_acc, best_t, best_t_ba = best_metrics
        print(f"En iyi epoch:             {best_epoch}")
        print(f"Genel ROC-AUC:            {val_m['overall_auc']:.4f}")
        print(f"Celeb-real vs Fake AUC:   {celeb_auc:.4f}")
        print(f"YouTube-real vs Fake AUC: {yt_auc:.4f}")
        print(f"Balanced Acc @0.50:       {val_m['balanced_accuracy']:.4f}")
        print(f"Balanced Acc @{best_t:.2f}:       {best_t_ba:.4f}")
        print(f"Celeb-real Recall:        {celeb_acc:.4f}")
        print(f"YouTube-real Recall:      {yt_acc:.4f}")
        print(f"Fake Recall:              {val_m['fake_recall']:.4f}")
        print(f"Kaydedilen model:         {model_path}")


if __name__ == "__main__":
    main()
