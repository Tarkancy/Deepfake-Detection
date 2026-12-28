"""Tek koşu: python egit.py --kol maskeli --tohum 42. src/train_face.py tarifi + epoch sonunda kaldığı yerden devam."""
import argparse, json, os, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.dont_write_bytecode = True
sys.path.insert(0, "src")
from torch.utils.data import DataLoader, Dataset, Sampler
from sklearn.metrics import roc_auc_score
from data_loader import DeepfakeDataset
from model import DeepfakeCNNLSTM
from train_face import evaluate_epoch, set_seed
from predict_test import predict_loader, find_optimal_threshold

OUT = Path(__file__).resolve().parent.relative_to(Path.cwd().resolve())
KOLLAR = ("maskeli", "yuz_ort", "tam", "yuz")


def csv_of(kol, split):
    return f"data/processed/face_{split}_metadata.csv" if kol.startswith("yuz") else str(OUT / f"{kol}_{split}.csv")


class MeanPool(DeepfakeCNNLSTM):
    """LSTM yerine kare özelliklerinin düz ortalaması; CNN, dropout ve çıkış katmanı aynı."""
    def __init__(self, **k):
        super().__init__(**k)
        self.fc = nn.Linear(self.lstm.input_size, self.fc.out_features)
        del self.lstm

    def forward(self, x):
        b, t = x.shape[:2]
        return self.fc(self.dropout(self.cnn(x.flatten(0, 1)).reshape(b, t, -1).mean(1)))


class SeededAug(Dataset):
    """Artırma, işçiden bağımsız olarak (tohum, epoch, video) ile belirlenir: devam eden koşu aynı veriyi görür."""
    def __init__(self, ds, seed): self.ds, self.seed = ds, seed
    def __len__(self): return len(self.ds)
    def __getitem__(self, key):
        ep, i = divmod(key, len(self.ds))
        random.seed(f"{self.seed}-{ep}-{i}")
        return self.ds[i]


class EpochSampler(Sampler):
    def __init__(self, n, seed): self.n, self.seed, self.epoch = n, seed, 0
    def __len__(self): return self.n
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        return iter((torch.randperm(self.n, generator=g) + self.epoch * self.n).tolist())


def save(obj, path):
    tmp = path.with_suffix(".tmp"); torch.save(obj, tmp)
    for k in range(30):  # OneDrive dosyayı kısa süre kilitleyebilir
        try: os.replace(tmp, path); return
        except PermissionError: time.sleep(1)
    raise RuntimeError(f"Yazılamadı: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kol", choices=KOLLAR, required=True); ap.add_argument("--tohum", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--deneme", type=int, default=0, help=">0: bu kadar videoyla hızlı kontrol")
    ap.add_argument("--dur", type=int, default=0, help="deneme: bu epoch'tan sonra kesilmiş gibi çık")
    a = ap.parse_args()
    run = OUT / ("deneme" if a.deneme else "kosular") / f"{a.kol}_s{a.tohum}"; run.mkdir(parents=True, exist_ok=True)
    if (run / "sonuc.json").exists(): print("zaten bitmiş"); return
    set_seed(a.tohum); dev = torch.device("cuda")
    tr, va, te = (DeepfakeDataset(csv_of(a.kol, s), augment=s == "train") for s in ("train", "val", "test"))
    if a.deneme:  # küçük alt küme
        for d in (tr, va, te): random.Random(0).shuffle(d.videos); d.videos = d.videos[:a.deneme]
    src = np.array([v["source"] for v in va.videos])
    cnt = np.bincount([v["label"] for v in tr.videos], minlength=2)
    cw = torch.tensor(len(tr) / (2.0 * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    sampler = EpochSampler(len(tr), a.tohum)
    kw = dict(batch_size=16, pin_memory=True)
    trl = DataLoader(SeededAug(tr, a.tohum), sampler=sampler, drop_last=True, num_workers=a.workers, persistent_workers=True, **kw)
    val = DataLoader(va, shuffle=False, num_workers=3, persistent_workers=True, **kw)
    cls = MeanPool if a.kol == "yuz_ort" else DeepfakeCNNLSTM
    model = cls(hidden_size=256, num_layers=2, num_classes=2, dropout=0.3, unfreeze_last_blocks=4, pooling="mean").to(dev)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.cnn.parameters() if p.requires_grad], "lr": 1e-4},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("cnn.") and p.requires_grad], "lr": 3e-4}],
        weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    st = dict(epoch=0, best=0.0, best_epoch=0, stall=0, hist=[])
    ck = run / "devam.pt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        for o, k in ((model, "model"), (opt, "opt"), (sch, "sch"), (scaler, "scaler")): o.load_state_dict(c[k])
        torch.set_rng_state(c["rng"]); torch.cuda.set_rng_state(c["cuda_rng"]); st = c["st"]
        print(f"Devam: epoch {st['epoch']} sonrası", flush=True)
    while st["epoch"] < a.epochs and st["stall"] < 4:
        ep = st["epoch"] + 1; t0 = time.time(); sampler.epoch = ep; model.train(); tl = ok = n = 0
        for x, y in trl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"): o = model(x); loss = crit(o, y)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); ok += (o.argmax(1) == y).sum().item(); n += len(y)
        sch.step()
        m = evaluate_epoch(model, val, crit, dev, True, src); s = m["src_metrics"]
        celeb = s.get("Celeb-real_auc", m["overall_auc"]); score = 0.6 * celeb + 0.4 * m["overall_auc"]
        if not np.isfinite(tl): raise RuntimeError("kayıp sonlu değil")
        better = score > st["best"]
        st["hist"].append(dict(epoch=ep, train_loss=tl / n, train_acc=ok / n, val_loss=m["loss"], val_auc=m["overall_auc"],
                               val_auc_celeb=celeb, val_auc_yt=s.get("YouTube-real_auc"), skor=score, sure=time.time() - t0))
        st.update(epoch=ep, stall=0 if better else st["stall"] + 1)
        if better: st.update(best=score, best_epoch=ep); save(model.state_dict(), run / "en_iyi.pth")
        save(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(),
                  rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), st=st), ck)
        h = st["hist"][-1]
        print(f"[{a.kol} s{a.tohum}] epoch {ep}/{a.epochs} {h['sure']:.0f}s kayıp={h['train_loss']:.4f} val AUC={h['val_auc']:.4f} "
              f"celeb={celeb:.4f} yt={h['val_auc_yt'] or float('nan'):.4f}{' *' if better else ''}", flush=True)
        if a.dur and ep == a.dur: print("DENEME KESİNTİSİ", flush=True); os._exit(3)
    model.load_state_dict(torch.load(run / "en_iyi.pth", map_location=dev, weights_only=True)); model.eval()
    pv, yv = predict_loader(model, val, dev)
    pt, _ = predict_loader(model, DataLoader(te, shuffle=False, num_workers=3, **kw), dev)
    if not (np.isfinite(pv).all() and np.isfinite(pt).all()): raise RuntimeError("tahminde NaN")
    thr, ba = find_optimal_threshold(yv, pv)
    for name, d, p in (("dogrulama", va, pv), ("test", te, pt)):
        pd.DataFrame(dict(video_id=[v["video_id"] for v in d.videos],
            dosya=[Path(v["video_path"].replace("\\", "/")).name for v in d.videos],
            kaynak=[v["source"] for v in d.videos], etiket=[v["label"] for v in d.videos], p_sahte=p)).to_csv(run / f"tahmin_{name}.csv", index=False)
    pd.DataFrame(st["hist"]).to_csv(run / "epochlar.csv", index=False)
    (run / "sonuc.json").write_text(json.dumps(dict(kol=a.kol, tohum=a.tohum, en_iyi_epoch=st["best_epoch"], epoch_sayisi=st["epoch"],
        esik=thr, val_dengeli=ba, val_auc_tta=float(roc_auc_score(yv, pv)), vram_gb=torch.cuda.max_memory_allocated() / 1e9), indent=1))
    ck.unlink(missing_ok=True)
    print(f"[{a.kol} s{a.tohum}] KOSU BITTI en iyi epoch={st['best_epoch']} val AUC(TTA)={roc_auc_score(yv, pv):.4f}", flush=True)


if __name__ == "__main__":
    main()
