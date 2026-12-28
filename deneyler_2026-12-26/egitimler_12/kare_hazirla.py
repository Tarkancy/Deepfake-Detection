"""Tam ve yüzü kapatılmış kareleri aynı çözülmüş kareden üretir. Kaldığı yerden devam eder.
Proje kökünden: python kare_hazirla.py [--limit N]"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.dont_write_bytecode = True
sys.path.insert(0, "src")
from extract_face_frames import get_detector, BOX_SCALE, NUM_FRAMES, IMAGE_SIZE

OUT = Path(__file__).resolve().parent.relative_to(Path.cwd().resolve())
GRAY = (104, 116, 124)  # BGR, ImageNet ortalaması


def faces_of(frame):
    """Ana yüz (projedeki seçimle aynı) + karedeki diğer yüzler, tam çözünürlükte."""
    h, w = frame.shape[:2]
    s = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else frame
    # Tek geçiş yeter: 0,35 eşiğiyle bul, 0,55 üstü varsa ana yüzü onlardan seç (iki geçişle aynı sonuç, denendi)
    det = get_detector(0.35)
    det.setInputSize((small.shape[1], small.shape[0]))
    _, f = det.detect(small)
    if f is None or len(f) == 0: return None, []
    strong = [r for r in f if r[14] >= 0.55] or list(f)
    main = max(strong, key=lambda r: float(r[14]) ** 2 * max(1.0, float(r[2]) * float(r[3])))[:4] / s
    others = [r[:4] / s for r in f]
    return main, others


def paint(img, box):
    x, y, bw, bh = map(float, box)
    side = max(bw, bh) * BOX_SCALE
    cx, cy = x + bw / 2, y + bh / 2
    a, b = int(round(cx - side / 2)), int(round(cy - side / 2))
    c, d = int(round(cx + side / 2)), int(round(cy + side / 2))
    img[max(0, b):max(0, d), max(0, a):max(0, c)] = GRAY


def do_video(vid, vpath, split):
    dirs = {k: OUT / "kareler" / k / split / vid for k in ("tam", "maskeli")}
    meta = dirs["maskeli"] / "meta.json"
    if meta.exists(): return json.loads(meta.read_text())  # en son yazılır: varsa video tamam
    cap = cv2.VideoCapture(vpath)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, found = [], []
    for i in range(NUM_FRAMES):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(i * (n - 1) / (NUM_FRAMES - 1)))
        ok, fr = cap.read()
        if not ok: cap.release(); return {"video_id": vid, "hata": f"kare {i} okunamadı"}
        frames.append(fr); found.append(faces_of(fr))
    fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
    good = [i for i, f in enumerate(found) if f[0] is not None]
    if not good: return {"video_id": vid, "hata": "hiç yüz yok"}
    for d in dirs.values(): d.mkdir(parents=True, exist_ok=True)
    area, residual, extra = [], 0, 0
    for i, fr in enumerate(frames):
        main, others = found[i] if i in good else found[min(good, key=lambda g: abs(g - i))]
        m = fr.copy()
        paint(m, main)
        for b in others: paint(m, b)
        _, left = faces_of(m)          # maskeden sonra kalan yüz varsa onu da kapat
        if left:
            extra += 1
            for b in left: paint(m, b)
            residual += int(any(True for _ in faces_of(m)[1]))
        area.append(float((m == np.array(GRAY, np.uint8)).all(-1).mean()))
        for k, im in (("tam", fr), ("maskeli", m)):
            im = cv2.resize(im, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(dirs[k] / f"frame_{i+1:02d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                return {"video_id": vid, "hata": "yazılamadı"}
    r = dict(video_id=vid, w=fr.shape[1], h=fr.shape[0], n_kare=n, fps=fps, yuzsuz_kare=NUM_FRAMES - len(good),
             maske_orani=float(np.mean(area)), ek_maskeli_kare=extra, kalan_yuz_kare=residual)
    meta.write_text(json.dumps(r))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    cv2.setNumThreads(1)
    t0, stats, bad = time.time(), [], 0
    for split in ("val", "test", "train"):
        src = pd.read_csv(f"data/processed/face_{split}_metadata.csv")
        vids = src.drop_duplicates("video_id")
        if a.limit: vids = vids.sample(a.limit, random_state=0)
        with ThreadPoolExecutor(a.workers) as ex:
            fs = [ex.submit(do_video, r.video_id, r.video_path, split) for r in vids.itertuples()]
            for j, f in enumerate(as_completed(fs), 1):
                r = f.result(); r["split"] = split; stats.append(r)
                if "hata" in r: bad += 1; print("HATA", r, flush=True)
                if j % 500 == 0 or j == len(fs): print(f"[{split}] {j}/{len(fs)} {time.time()-t0:.0f}s", flush=True)
        if not a.limit:
            for k in ("tam", "maskeli"):
                d = src.copy()
                d["frame_path"] = [str(OUT / "kareler" / k / split / v / f"frame_{i:02d}.jpg") for v, i in zip(d.video_id, d.frame_index)]
                d.to_csv(OUT / f"{k}_{split}.csv", index=False)
    if not a.limit: pd.DataFrame(stats).to_csv(OUT / "kare_istatistik.csv", index=False)
    print(f"BITTI hata={bad} sure={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
