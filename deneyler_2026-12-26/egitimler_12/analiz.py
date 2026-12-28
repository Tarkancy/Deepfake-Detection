"""ANALIZ_PLANI.md'deki hesaplar. Yalnız kosular/ altındaki kayıtlı tahminleri okur."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest, rankdata
H = Path(__file__).resolve().parent; SEEDS = (42, 43, 44); B = 2000
KOL = ("maskeli", "tam", "yuz", "yuz_ort")


def auc(y, p):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(split):
    P = {}
    for k in KOL:
        ds = [pd.read_csv(H / "kosular" / f"{k}_s{s}" / f"tahmin_{split}.csv") for s in SEEDS]
        assert all((d.video_id == ds[0].video_id).all() for d in ds)
        P[k] = np.stack([d.p_sahte for d in ds]); base = ds[0]
    f = base.dosya
    if split == "test":
        y = f.str.match(r"id\d+_id\d+_").astype(int).values
        src = np.where(y == 1, "sahte", np.where(f.str.match(r"id\d+_"), "celeb", "yt"))
        cl = np.array([re.match(r"id\d+", n).group() if n.startswith("id") else n for n in f])
    else:
        y = base.etiket.values
        src = base.kaynak.map({"Celeb-Youtube-fake": "sahte", "Celeb-real": "celeb", "YouTube-real": "yt"}).values; cl = base.video_id.values
    return y, src, cl, P


def stats(y, src, P, i):
    y, src = y[i], src[i]; out = {}
    for k, p in P.items():
        for name, m in (("genel", src != ""), ("yt", src != "celeb"), ("celeb", src != "yt")):
            out[k, name] = np.mean([auc(y[m], q[i][m]) for q in p])
    out["H1_fark", ""] = out["maskeli", "yt"] - out["maskeli", "celeb"]
    out["H3_fark", ""] = out["yuz", "genel"] - out["yuz_ort", "genel"]
    out["yuz_eksi_tam", ""] = out["yuz", "genel"] - out["tam", "genel"]
    return out


def main():
    rng = np.random.default_rng(20261226); rows = []; pvals = {}
    for split in ("test", "dogrulama"):
        y, src, cl, P = load(split)
        print(split, pd.Series(src).value_counts().to_dict(), "küme:", len(set(cl)))
        pt = stats(y, src, P, np.arange(len(y))); groups = [np.flatnonzero(cl == c) for c in np.unique(cl)]; bs = []
        while len(bs) < B:
            i = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
            if {"sahte", "celeb", "yt"} <= set(src[i]): bs.append(stats(y, src, P, i))
        for k in pt:
            v = np.array([b[k] for b in bs]); lo, hi = np.percentile(v, [2.5, 97.5])
            r = dict(set=split, kol=k[0], karsilastirma=k[1], deger=pt[k], ga_alt=lo, ga_ust=hi)
            if not k[1]: r["p"] = min(1, 2 * (min((v <= 0).sum(), (v >= 0).sum()) + 1) / (B + 1))
            if split == "test" and k[0] in ("H1_fark", "H3_fark"): pvals[k[0]] = r["p"]
            rows.append(r)
        for k in KOL:
            for s, p in zip(SEEDS, P[k]):
                m1, m2 = src != "celeb", src != "yt"
                rows.append(dict(set=split, kol=k, karsilastirma=f"tohum{s} genel/yt/celeb", deger=auc(y, p), ga_alt=auc(y[m1], p[m1]), ga_ust=auc(y[m2], p[m2])))
        if split == "test":
            ok = {}
            for k in KOL:
                for j, s in enumerate(SEEDS):
                    t = json.loads((H / "kosular" / f"{k}_s{s}" / "sonuc.json").read_text())["esik"]
                    d = (P[k][j] >= t).astype(int); ok[k, s] = d == y
                    rows.append(dict(set=split, kol=k, karsilastirma=f"tohum{s} doğruluk/gerçek duyarlılık/sahte duyarlılık", deger=(d == y).mean(), ga_alt=(d == y)[y == 0].mean(), ga_ust=(d == y)[y == 1].mean()))
            for a, b in (("yuz", "yuz_ort"), ("yuz", "tam")):
                for s in SEEDS:
                    n10, n01 = (ok[a, s] & ~ok[b, s]).sum(), (~ok[a, s] & ok[b, s]).sum()
                    rows.append(dict(set=split, kol=f"McNemar {a}-{b}", karsilastirma=f"tohum{s} yalnız a / yalnız b doğru", deger=n10, ga_alt=n01, p=binomtest(int(n10), int(n10 + n01)).pvalue if n10 + n01 else 1.0))
    (a, pa), (b, pb) = sorted(pvals.items(), key=lambda t: t[1])
    print("Holm:", {a: min(1, 2 * pa), b: max(min(1, 2 * pa), pb)})
    df = pd.DataFrame(rows); df.to_csv(H / "sonuclar.csv", index=False)
    print(df.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
