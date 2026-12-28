"""12 koşuyu sırayla yürütür; biten koşuyu atlar, yarım kalanı son epoch'tan sürdürür."""
import json, msvcrt, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]
lock = open(H / "calisiyor.lock", "w")
try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
except OSError: sys.exit("Eğitimler zaten çalışıyor.")
jobs = [(k, s) for s in (42, 43, 44) for k in ("maskeli", "yuz_ort", "tam", "yuz")]
fail = []
for i, (k, s) in enumerate(jobs, 1):
    done = H / "kosular" / f"{k}_s{s}" / "sonuc.json"
    for attempt in range(3):  # çıkış kodu değil, sonuç dosyası belirler
        if done.exists(): break
        print(f"--- {i}/12 {k} tohum {s} (deneme {attempt+1}) {time.strftime('%H:%M')}", flush=True)
        subprocess.run([sys.executable, "-u", str((H / "egit.py").relative_to(ROOT)), "--kol", k, "--tohum", str(s)], cwd=ROOT)
    if not done.exists(): fail.append((k, s)); print("KOSU BASARISIZ", k, s, flush=True)
print("HEPSI BITTI" if not fail else f"EKSIK KALDI {fail}", flush=True)
