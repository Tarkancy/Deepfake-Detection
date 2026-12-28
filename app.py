import argparse
import base64
import json
import sys
import tempfile
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from extract_face_frames import NUM_FRAMES, YUNET_PATH
from gradcam_and_errors import compute_gradcam_for_video, overlay_cam
from model import DeepfakeCNNLSTM
from predict_video import crops_to_tensor, extract_faces_from_video


MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB

MODEL_SPECS = [
    ("face_main", "Face-Crop Ana Model", ROOT_DIR / "models" / "best_model_face.pth"),
    ("face_unseen", "Kişi-Ayrık (Unseen-ID) Model", ROOT_DIR / "models" / "best_model_face_unseen_id.pth"),
]


class DeepfakeEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        self.lock = threading.Lock()
        self.models = []

        if not YUNET_PATH.is_file():
            raise FileNotFoundError(f"YuNet modeli bulunamadı: {YUNET_PATH}")

        for key, display_name, path in MODEL_SPECS:
            if not path.is_file():
                continue
            model = DeepfakeCNNLSTM(
                hidden_size=256,
                num_layers=2,
                num_classes=2,
                dropout=0.3,
                unfreeze_last_blocks=4,
                pooling="mean",
            ).to(self.device)
            model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
            model.eval()
            self.models.append((key, display_name, model))

        if not self.models:
            raise FileNotFoundError("Hiçbir Face-Crop modeli bulunamadı (models/best_model_face.pth).")

    @staticmethod
    def _rgb_to_b64_jpeg(rgb_uint8: np.ndarray, quality: int = 88) -> str:
        bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return ""
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def analyze(
        self,
        video_path: Path,
        threshold: float = 0.79,
        use_tta: bool = True,
        use_ensemble: bool = True,
        with_gradcam: bool = True,
    ):
        t0 = time.time()
        crops_rgb, faces_detected = extract_faces_from_video(video_path)

        x_orig = crops_to_tensor(crops_rgb, hflip=False)
        x_flip = crops_to_tensor(crops_rgb, hflip=True) if use_tta else None

        active_models = self.models if (use_ensemble and len(self.models) > 1) else self.models[:1]
        per_model = []

        with self.lock:
            x_orig_dev = x_orig.to(self.device)
            x_flip_dev = x_flip.to(self.device) if x_flip is not None else None

            with torch.inference_mode():
                for key, display_name, model in active_models:
                    with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                        p = torch.softmax(model(x_orig_dev).float(), dim=1)[0, 1].item()
                        if x_flip_dev is not None:
                            p_flip = torch.softmax(model(x_flip_dev).float(), dim=1)[0, 1].item()
                            p = 0.5 * (p + p_flip)
                    per_model.append(
                        {
                            "key": key,
                            "name": display_name,
                            "fake_probability": float(p),
                            "real_probability": float(1.0 - p),
                        }
                    )

            gradcam_orig_b64 = ""
            gradcam_overlay_b64 = ""
            if with_gradcam:
                primary_model = active_models[0][2]
                cam, _ = compute_gradcam_for_video(primary_model, x_orig, self.device, target_class=1)
                mid_rgb = crops_rgb[min(4, len(crops_rgb) - 1)]
                gradcam_orig_b64 = self._rgb_to_b64_jpeg(mid_rgb)
                gradcam_overlay_b64 = self._rgb_to_b64_jpeg(overlay_cam(mid_rgb, cam))

        fake_prob = float(np.mean([m["fake_probability"] for m in per_model]))
        real_prob = 1.0 - fake_prob
        pred_label = 1 if fake_prob >= threshold else 0

        crops_b64 = [self._rgb_to_b64_jpeg(c, quality=82) for c in crops_rgb]

        return {
            "verdict": "SAHTE (DEEPFAKE)" if pred_label == 1 else "GERÇEK (REAL)",
            "predicted_label": pred_label,
            "fake_probability": fake_prob,
            "real_probability": real_prob,
            "threshold": threshold,
            "faces_detected": faces_detected,
            "total_frames": NUM_FRAMES,
            "tta": use_tta,
            "ensemble": len(active_models) > 1,
            "per_model": per_model,
            "device": str(self.device),
            "gpu_name": self.gpu_name,
            "elapsed_sec": round(time.time() - t0, 2),
            "gradcam_orig": gradcam_orig_b64,
            "gradcam_overlay": gradcam_overlay_b64,
            "crops": crops_b64,
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Deepfake Tespit Stüdyosu — YuNet + EfficientNet-LSTM</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #111827;
      --card2: #1e293b;
      --border: #263248;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --real: #22c55e;
      --fake: #ef4444;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top, #13203b 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    .container {
      max-width: 1040px;
      margin: 0 auto;
      padding: 28px 20px 60px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 22px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 16px;
    }
    h1 {
      margin: 0;
      font-size: 1.55rem;
      letter-spacing: -0.02em;
    }
    .subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
    .pill {
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.35);
      color: #7dd3fc;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      margin-bottom: 18px;
      box-shadow: 0 10px 28px rgba(0,0,0,0.28);
    }
    .dropzone {
      border: 2px dashed #3b4f73;
      border-radius: 12px;
      padding: 36px 20px;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s ease;
      background: rgba(30, 41, 59, 0.45);
    }
    .dropzone:hover, .dropzone.dragover {
      border-color: var(--accent);
      background: rgba(56, 189, 248, 0.08);
    }
    .dropzone strong { font-size: 1.05rem; display: block; margin-bottom: 6px; }
    .dropzone span { color: var(--muted); font-size: 0.88rem; }
    .file-info {
      margin-top: 12px;
      font-size: 0.9rem;
      color: #7dd3fc;
      font-weight: 600;
    }
    .controls {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px;
      margin-top: 18px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      align-items: center;
    }
    label.chk {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.9rem;
      cursor: pointer;
      user-select: none;
    }
    .slider-wrap {
      display: flex;
      flex-direction: column;
      gap: 4px;
      font-size: 0.86rem;
    }
    input[type="range"] { width: 100%; accent-color: var(--accent); }
    .btn {
      margin-top: 18px;
      width: 100%;
      padding: 13px 18px;
      border: none;
      border-radius: 10px;
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      color: #081222;
      background: linear-gradient(135deg, #38bdf8, #818cf8);
      transition: transform 0.12s ease, opacity 0.2s ease;
    }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn:not(:disabled):hover { transform: translateY(-1px); }
    .status {
      margin-top: 14px;
      text-align: center;
      color: #7dd3fc;
      font-size: 0.92rem;
      display: none;
    }
    .error-box {
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 10px;
      background: rgba(239, 68, 68, 0.14);
      border: 1px solid rgba(239, 68, 68, 0.45);
      color: #fca5a5;
      display: none;
      font-size: 0.9rem;
    }
    .result { display: none; }
    .verdict-banner {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      padding: 18px 20px;
      border-radius: 12px;
      margin-bottom: 18px;
    }
    .verdict-real {
      background: rgba(34, 197, 94, 0.14);
      border: 1px solid rgba(34, 197, 94, 0.5);
    }
    .verdict-fake {
      background: rgba(239, 68, 68, 0.14);
      border: 1px solid rgba(239, 68, 68, 0.5);
    }
    .verdict-title { font-size: 1.55rem; font-weight: 800; }
    .verdict-real .verdict-title { color: #4ade80; }
    .verdict-fake .verdict-title { color: #f87171; }
    .meta-row {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      color: var(--muted);
      font-size: 0.85rem;
      margin-top: 4px;
    }
    .prob-bar-wrap { margin: 12px 0 18px; }
    .prob-labels {
      display: flex;
      justify-content: space-between;
      font-size: 0.92rem;
      font-weight: 600;
      margin-bottom: 6px;
    }
    .prob-track {
      height: 16px;
      border-radius: 999px;
      background: #1e293b;
      overflow: hidden;
      display: flex;
      border: 1px solid var(--border);
    }
    .prob-real-fill { background: linear-gradient(90deg, #16a34a, #4ade80); height: 100%; }
    .prob-fake-fill { background: linear-gradient(90deg, #f87171, #dc2626); height: 100%; }
    .model-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }
    .mini-card {
      background: var(--card2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }
    .mini-card .k { font-size: 0.82rem; color: var(--muted); }
    .mini-card .v { font-size: 1.08rem; font-weight: 700; margin-top: 4px; }
    .section-title {
      font-size: 1rem;
      font-weight: 700;
      margin: 18px 0 10px;
      color: #cbd5e1;
    }
    .gradcam-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 14px;
      max-width: 560px;
    }
    .img-box {
      background: var(--card2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      text-align: center;
    }
    .img-box img {
      width: 100%;
      border-radius: 8px;
      display: block;
    }
    .img-box span {
      display: block;
      margin-top: 6px;
      font-size: 0.82rem;
      color: var(--muted);
    }
    .crops-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(92px, 1fr));
      gap: 8px;
    }
    .crops-grid img {
      width: 100%;
      border-radius: 8px;
      border: 1px solid var(--border);
      display: block;
    }
    .warn-banner {
      background: rgba(245, 158, 11, 0.14);
      border: 1px solid rgba(245, 158, 11, 0.45);
      color: #fcd34d;
      padding: 10px 14px;
      border-radius: 10px;
      font-size: 0.88rem;
      margin-bottom: 14px;
      display: none;
    }
    footer {
      text-align: center;
      color: var(--muted);
      font-size: 0.82rem;
      margin-top: 24px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Deepfake Video Tespit Arayüzü</h1>
        <div class="subtitle">OpenCV YuNet Yüz Kırpma + EfficientNet-B0 &amp; Mean-Pooled LSTM + Grad-CAM</div>
      </div>
      <div class="pill" id="devicePill">Model yükleniyor...</div>
    </header>

    <div class="card">
      <div class="dropzone" id="dropzone">
        <strong>Video dosyasını buraya sürükleyip bırakın veya tıklayıp seçin</strong>
        <span>Desteklenen biçimler: .mp4, .avi, .mov, .mkv (en fazla 250 MB)</span>
        <div class="file-info" id="fileInfo"></div>
        <input type="file" id="fileInput" accept=".mp4,.avi,.mov,.mkv,video/*" style="display:none" />
      </div>

      <div class="controls">
        <label class="chk"><input type="checkbox" id="chkEnsemble" checked /> 2-Model Ensemble</label>
        <label class="chk"><input type="checkbox" id="chkTta" checked /> TTA (Yatay Çevirme)</label>
        <label class="chk"><input type="checkbox" id="chkGradcam" checked /> Grad-CAM Odak Haritası</label>
        <div class="slider-wrap">
          <span>Karar Eşiği (Threshold): <strong id="threshVal">0.79</strong></span>
          <input type="range" id="threshSlider" min="0.10" max="0.95" step="0.01" value="0.79" />
        </div>
      </div>

      <button class="btn" id="analyzeBtn" disabled>Videoyu Analiz Et</button>
      <div class="status" id="statusBox">Yüzler tespit ediliyor ve CNN-LSTM + Grad-CAM analizi yapılıyor...</div>
      <div class="error-box" id="errorBox"></div>
    </div>

    <div class="card result" id="resultCard">
      <div class="warn-banner" id="warnBanner">
        Uyarı: Bu videoda net insan yüzü tespit edilemedi; sonuç güvenilir olmayabilir.
      </div>
      <div class="verdict-banner" id="verdictBanner">
        <div>
          <div class="verdict-title" id="verdictTitle">—</div>
          <div class="meta-row" id="metaRow"></div>
        </div>
        <div style="text-align:right">
          <div style="font-size:0.82rem;color:#94a3b8">Sahte (Deepfake) Olasılığı</div>
          <div style="font-size:1.7rem;font-weight:800" id="fakePctMain">—</div>
        </div>
      </div>

      <div class="prob-bar-wrap">
        <div class="prob-labels">
          <span style="color:#4ade80" id="realPctLabel">Gerçek: %0</span>
          <span style="color:#f87171" id="fakePctLabel">Sahte: %0</span>
        </div>
        <div class="prob-track">
          <div class="prob-real-fill" id="realFill" style="width:50%"></div>
          <div class="prob-fake-fill" id="fakeFill" style="width:50%"></div>
        </div>
      </div>

      <div class="model-grid" id="modelGrid"></div>

      <div id="gradcamSection" style="display:none">
        <div class="section-title">Grad-CAM Odaklanma Haritası (Modelin Karar Verirken Baktığı Bölge)</div>
        <div class="gradcam-grid">
          <div class="img-box">
            <img id="gradcamOrig" alt="Kırpılmış Yüz" />
            <span>Orta Kare — Kırpılmış Yüz (224×224)</span>
          </div>
          <div class="img-box">
            <img id="gradcamOverlay" alt="Grad-CAM" />
            <span>Grad-CAM Isı Haritası (Kırmızı = Yüksek Dikkat)</span>
          </div>
        </div>
      </div>

      <div class="section-title">Analiz Edilen 10 Yüz Karesi</div>
      <div class="crops-grid" id="cropsGrid"></div>
    </div>

    <footer>
      Not: Bu model Celeb-DF yüz değiştirme (face-swap) veri setiyle eğitilmiştir. Yeni nesil diffusion AI videoları veya yüz içermeyen sahneler eğitim kapsamı dışındadır.
    </footer>
  </div>

  <script>
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const fileInfo = document.getElementById('fileInfo');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const statusBox = document.getElementById('statusBox');
    const errorBox = document.getElementById('errorBox');
    const resultCard = document.getElementById('resultCard');
    const threshSlider = document.getElementById('threshSlider');
    const threshVal = document.getElementById('threshVal');
    let selectedFile = null;

    fetch('/api/health').then(r => r.json()).then(d => {
      document.getElementById('devicePill').textContent = `${d.gpu_name} · ${d.models.length} Model Hazır`;
      if (d.models.length < 2) {
        document.getElementById('chkEnsemble').checked = false;
        document.getElementById('chkEnsemble').disabled = true;
      }
    }).catch(() => {
      document.getElementById('devicePill').textContent = 'Bağlantı kontrol edilemedi';
    });

    threshSlider.addEventListener('input', () => {
      threshVal.textContent = Number(threshSlider.value).toFixed(2);
    });

    function setFile(f) {
      if (!f) return;
      selectedFile = f;
      const mb = (f.size / (1024 * 1024)).toFixed(2);
      fileInfo.textContent = `Seçilen dosya: ${f.name} (${mb} MB)`;
      analyzeBtn.disabled = false;
      errorBox.style.display = 'none';
    }

    dropzone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => setFile(e.target.files[0]));
    dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
      setFile(e.dataTransfer.files[0]);
    });

    analyzeBtn.addEventListener('click', async () => {
      if (!selectedFile) return;
      analyzeBtn.disabled = true;
      statusBox.style.display = 'block';
      errorBox.style.display = 'none';
      resultCard.style.display = 'none';

      const params = new URLSearchParams({
        filename: selectedFile.name,
        threshold: threshSlider.value,
        tta: document.getElementById('chkTta').checked ? '1' : '0',
        ensemble: document.getElementById('chkEnsemble').checked ? '1' : '0',
        gradcam: document.getElementById('chkGradcam').checked ? '1' : '0',
      });

      try {
        const res = await fetch('/api/analyze?' + params.toString(), {
          method: 'POST',
          headers: { 'Content-Type': 'application/octet-stream' },
          body: selectedFile,
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Analiz başarısız oldu.');
        renderResult(data);
      } catch (err) {
        errorBox.textContent = 'Hata: ' + err.message;
        errorBox.style.display = 'block';
      } finally {
        statusBox.style.display = 'none';
        analyzeBtn.disabled = false;
      }
    });

    function renderResult(d) {
      resultCard.style.display = 'block';
      document.getElementById('warnBanner').style.display = d.faces_detected === 0 ? 'block' : 'none';

      const banner = document.getElementById('verdictBanner');
      banner.className = 'verdict-banner ' + (d.predicted_label === 1 ? 'verdict-fake' : 'verdict-real');
      document.getElementById('verdictTitle').textContent = d.verdict;

      const fakePct = (d.fake_probability * 100).toFixed(2);
      const realPct = (d.real_probability * 100).toFixed(2);
      document.getElementById('fakePctMain').textContent = `%${fakePct}`;
      document.getElementById('realPctLabel').textContent = `Gerçek: %${realPct}`;
      document.getElementById('fakePctLabel').textContent = `Sahte: %${fakePct}`;
      document.getElementById('realFill').style.width = `${realPct}%`;
      document.getElementById('fakeFill').style.width = `${fakePct}%`;

      document.getElementById('metaRow').innerHTML = `
        <span>Yüz tespiti: <b>${d.faces_detected}/${d.total_frames}</b> kare</span>
        <span>·</span>
        <span>Eşik: <b>${d.threshold.toFixed(2)}</b></span>
        <span>·</span>
        <span>TTA: <b>${d.tta ? 'Açık' : 'Kapalı'}</b></span>
        <span>·</span>
        <span>Süre: <b>${d.elapsed_sec} sn</b></span>
      `;

      const mg = document.getElementById('modelGrid');
      mg.innerHTML = d.per_model.map(m => `
        <div class="mini-card">
          <div class="k">${m.name}</div>
          <div class="v">Sahte: %${(m.fake_probability * 100).toFixed(2)} · Gerçek: %${(m.real_probability * 100).toFixed(2)}</div>
        </div>
      `).join('');

      const gcSec = document.getElementById('gradcamSection');
      if (d.gradcam_overlay) {
        gcSec.style.display = 'block';
        document.getElementById('gradcamOrig').src = d.gradcam_orig;
        document.getElementById('gradcamOverlay').src = d.gradcam_overlay;
      } else {
        gcSec.style.display = 'none';
      }

      const cg = document.getElementById('cropsGrid');
      cg.innerHTML = d.crops.map((src, i) => `<img src="${src}" title="Kare ${i+1}" alt="Kare ${i+1}" />`).join('');
    }
  </script>
</body>
</html>
"""


def make_handler(engine: DeepfakeEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            print(f"[HTTP] {self.address_string()} - {format % args}", flush=True)

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "device": str(engine.device),
                        "gpu_name": engine.gpu_name,
                        "models": [{"key": k, "name": n} for k, n, _ in engine.models],
                    }
                )
                return

            self._send_json({"error": "Bulunamadı"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/analyze":
                self._send_json({"error": "Bulunamadı"}, status=HTTPStatus.NOT_FOUND)
                return

            content_len = int(self.headers.get("Content-Length", "0"))
            if content_len <= 0:
                self._send_json({"error": "Boş dosya gönderildi."}, status=HTTPStatus.BAD_REQUEST)
                return
            if content_len > MAX_UPLOAD_BYTES:
                self._send_json({"error": "Dosya 250 MB sınırını aşıyor."}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return

            qs = parse_qs(parsed.query)
            filename = qs.get("filename", ["upload.mp4"])[0]
            suffix = Path(filename).suffix.lower()
            if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
                suffix = ".mp4"

            threshold = float(qs.get("threshold", ["0.79"])[0])
            use_tta = qs.get("tta", ["1"])[0] == "1"
            use_ensemble = qs.get("ensemble", ["1"])[0] == "1"
            with_gradcam = qs.get("gradcam", ["1"])[0] == "1"

            body = self.rfile.read(content_len)
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(body)
                    tmp_path = Path(tmp.name)
                result = engine.analyze(
                    tmp_path,
                    threshold=threshold,
                    use_tta=use_tta,
                    use_ensemble=use_ensemble,
                    with_gradcam=with_gradcam,
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            finally:
                if tmp_path is not None and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Deepfake Tespit Web Demo Sunucusu")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Tarayıcıyı otomatik aç")
    args = parser.parse_args()

    print("Deepfake Tespit Motoru başlatılıyor...")
    engine = DeepfakeEngine()
    print(f"Cihaz: {engine.gpu_name} | Yüklü modeller: {[n for _, n, _ in engine.models]}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"\nWeb arayüzü hazır: {url}")
    print("Durdurmak için Ctrl+C tuşlarına basın.\n", flush=True)

    if args.open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatıldı.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
