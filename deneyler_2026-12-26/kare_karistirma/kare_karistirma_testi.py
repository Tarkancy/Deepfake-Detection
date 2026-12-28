"""D3 kare karıştırma testi: 10 karenin sırası değişince mevcut modellerin başarısı değişiyor mu?
Mevcut kod ve ağırlıklar yalnızca okunur. Proje kökünden çalıştırılır."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from data_loader import DeepfakeDataset
from predict_test import load_face_model

OUT = Path(__file__).parent
N_PERM, N_BOOT, T = 200, 2000, 10
dev = torch.device("cuda")
MODELS = {"ana": "models/best_model_face.pth", "kisi_ayrik": "models/best_model_face_unseen_id.pth"}
VAL = {"ana": "data/processed/face_val_metadata.csv", "kisi_ayrik": "data/processed/face_val_unseen_id.csv"}
TEST = "data/processed/face_test_metadata.csv"


def features(model, csv):
    ds = DeepfakeDataset(csv)
    dl = DataLoader(ds, batch_size=16, num_workers=4, pin_memory=True)
    out, ys = [], []
    with torch.inference_mode(), torch.amp.autocast("cuda"):
        for x, y in dl:
            x = x.to(dev)
            v = []
            for xx in (x, torch.flip(x, dims=[-1])):  # TTA, projedeki gibi
                b, t = xx.shape[:2]
                v.append(model.cnn(xx.reshape(b * t, *xx.shape[2:])).reshape(b, t, -1))
            out.append(torch.stack(v)); ys.append(y.numpy())
    return ds, torch.cat(out, dim=1), np.concatenate(ys)


def head(model, feats, order=None):
    """order: (video, 10) kare sırası; her video kendi sırasını alır."""
    ps = []
    with torch.inference_mode(), torch.amp.autocast("cuda"):
        for f in feats:
            if order is not None:
                f = torch.gather(f, 1, order.unsqueeze(-1).expand_as(f))
            h, _ = model.lstm(f)
            ps.append(torch.softmax(model.fc(h.mean(1)).float(), 1)[:, 1])
    return torch.stack(ps).mean(0).cpu().numpy()


def orders(n, rng):
    return torch.from_numpy(np.argsort(rng.random((n, T)), axis=1)).to(dev)


def boot_diff(y, p0, P, clusters, rng):
    """Sıralı AUC - ortalama karıştırılmış AUC için eşli, kümeli bootstrap."""
    cl = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    d = []
    while len(d) < N_BOOT:
        i = np.concatenate([cl[k] for k in rng.integers(len(cl), size=len(cl))])
        if len(np.unique(y[i])) < 2: continue
        d.append(roc_auc_score(y[i], p0[i]) - np.mean([roc_auc_score(y[i], p[i]) for p in P[:20]]))
    return np.percentile(d, [2.5, 97.5]).tolist()


def summarize(name, split, y, p0, prev, P, clusters, rng):
    auc = np.array([roc_auc_score(y, p) for p in P])
    r = dict(model=name, set=split, n=len(y), n_kume=len(np.unique(clusters)),
        auc_sirali=roc_auc_score(y, p0), auc_ters=roc_auc_score(y, prev),
        auc_karisik_ort=auc.mean(), auc_karisik_min=auc.min(), auc_karisik_max=auc.max(),
        dogruluk_sirali=accuracy_score(y, p0 >= .5),
        dogruluk_karisik_ort=np.mean([accuracy_score(y, p >= .5) for p in P]),
        dengeli_sirali=balanced_accuracy_score(y, p0 >= .5),
        dengeli_karisik_ort=np.mean([balanced_accuracy_score(y, p >= .5) for p in P]),
        ort_mutlak_olasilik_farki=np.abs(P - p0).mean(), maks_olasilik_farki=np.abs(P - p0).max(),
        karari_degisen_video_ort=((P >= .5) != (p0 >= .5)).sum(1).mean())
    r["auc_fark"] = r["auc_sirali"] - r["auc_karisik_ort"]
    r["auc_fark_ga95_alt"], r["auc_fark_ga95_ust"] = boot_diff(y, p0, P, clusters, rng)
    return r


def main():
    rng = np.random.default_rng(20261226)
    rows, test_store, rows_vid = [], {}, []
    for name, path in MODELS.items():
        model = load_face_model(Path(path), dev)
        for split, csv in (("dogrulama", VAL[name]), ("test", TEST)):
            ds, f, y = features(model, csv)
            files = [Path(v["video_path"].replace("\\", "/")).name for v in ds.videos]
            if split == "test":  # etiket dosya adından: idA_idB_xxxx = sahte
                y = np.array([int(bool(re.match(r"id\d+_id\d+_", n))) for n in files])
                m = [re.match(r"(id\d+)_", n) for n in files]
                cl = np.array([a.group(1) if a else n for a, n in zip(m, files)])
            else:
                cl = np.arange(len(y))  # doğrulamada kesin kişi bilgisi yok: video bazlı
            n = len(y)
            p0 = head(model, f)
            rev = head(model, f, torch.arange(T - 1, -1, -1, device=dev).expand(n, T))
            P = np.stack([head(model, f, orders(n, rng)) for _ in range(N_PERM)])
            rows.append(summarize(name, split, y, p0, rev, P, cl, rng))
            rows_vid.append(pd.DataFrame(dict(model=name, set=split, dosya=files, etiket=y, sirali=p0,
                ters=rev, karisik_ort=P.mean(0), karisik_std=P.std(0))))
            if split == "test": test_store[name] = (files, y, cl, p0, rev, P)
            print(json.dumps(rows[-1], indent=1, default=float), flush=True)
    (files, y, cl, *a), (_, _, _, *b) = test_store.values()
    e = [(u + v) / 2 for u, v in zip(a, b)]
    rows.append(summarize("topluluk", "test", y, *e, cl, rng))
    print(json.dumps(rows[-1], indent=1, default=float))
    old = pd.read_csv("yeniden_calistirma_2026-12-26/test_tahminleri_yeniden.csv").set_index("id").loc[files]
    print("Önceki koşuyla en büyük fark (sıralı):",
          np.abs(a[0] - old.prob_best_model_face).max(), np.abs(b[0] - old.prob_best_model_face_unseen_id).max(),
          "| etiket uyumu:", (y == old.label_from_filename).all())
    pd.DataFrame(rows).to_csv(OUT / "ozet.csv", index=False)
    pd.concat(rows_vid).to_csv(OUT / "video_bazinda.csv", index=False)


if __name__ == "__main__":
    main()
