# Deepfake Video Detection (YuNet Face-Crop + EfficientNet-B0 + LSTM)

Celeb-DF tabanlı deepfake video tespit projesi. Videolardan OpenCV **YuNet** ile yüz kırpma (1:1 kare, %25 margin), video-tutarlı veri artırma (augmentation), kısmen eğitime açık **EfficientNet-B0** öznitelik çıkarıcı ve **mean-pooled 2 katmanlı LSTM** mimarisini kullanır.

---

## Performans Karşılaştırması

| Deney / Model | Doğrulama Seti | Genel Accuracy | Balanced Acc (@0.50) | Genel ROC-AUC | `Celeb-real vs Fake` AUC | `Celeb-real` Recall | `YouTube-real` Recall | `Fake` Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (Full-Frame)** — `best_model_balanced.pth` | 1.203 video (rastgele split) | %80.88 | %65.07 | 0.7065 | 0.6021 | %25.00 | %84.78 | %85.77 |
| **Face-Crop CNN-LSTM** — `best_model_face.pth` | 1.203 video (rastgele split) | **%99.00** | **%98.21** *(0.79'da %98.99)* | **0.9988** | **0.9990** | **%96.88** | **%97.83** | **%99.25** |
| **Face-Crop (Kişi-Ayrık / Unseen-Celebrity)** — `best_model_face_unseen_id.pth` | 830 video (12 unseen ünlü) | **%96.39** | **%96.20** *(0.64'te %96.93)* | **0.9966** | **0.9961** | **%95.00** | **%97.87** | **%96.49** |

> **Temel Bulgu:** Yüz kırpma olmadan eğitilen baseline model, arka plan/stüdyo kestirmesi öğrendiği için `Celeb-real` videolarının %75'ini sahte sanıyordu (`Grad-CAM` analizinde doğrudan arka plan logolarına baktığı görüldü). Yüz kırpma + veri artırma + `BATCH_SIZE=16` + `mean` pooling sonrası model yüz manipülasyon bölgelerine odaklandı ve eğitimde hiç görmediği 12 ünlü üzerinde dahi **`0.9961`** `Celeb-real vs Fake` ROC-AUC elde etti.

---

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Gerekli OpenCV Zoo yüz modelleri (`models/` klasöründe bulunur):
- `models/face_detection_yunet_2023mar.onnx` (YuNet yüz dedektörü)
- `models/face_recognition_sface_2021dec.onnx` (SFace kimlik embedding modeli)

---

## Çalıştırma Akışı

### 1. Yüz Kırpmalı Kare Çıkarma (Train / Val / Test)
```powershell
python src\extract_face_frames.py --split all --workers 8
```
Çıktılar `data/processed/face_frames/{train,val,test}/` klasörüne ve `data/processed/face_{train,val,test}_metadata.csv` dosyalarına yazılır.

### 2. Kimlik Sızıntısı Denetimi ve Kişi-Ayrık Split
```powershell
python src\audit_identity_leakage.py --workers 8
python src\create_unseen_id_split.py --workers 8
```

### 3. Model Eğitimi
Standart split üzerinde:
```powershell
python src\train_face.py --epochs 12 --batch-size 16 --workers 4
```
Kişi-ayrık (unseen-celebrity) split üzerinde:
```powershell
python src\train_face.py `
  --train-csv data\processed\face_train_unseen_id.csv `
  --val-csv data\processed\face_val_unseen_id.csv `
  --model-out models\best_model_face_unseen_id.pth `
  --epochs 10 --batch-size 16 --workers 4
```

### 4. Kaynak Bazlı Değerlendirme & Grad-CAM Hata Analizi
```powershell
python src\evaluate.py `
  --csv data\processed\face_val_metadata.csv `
  --model models\best_model_face.pth `
  --unfreeze-blocks 4 --pooling mean --batch-size 16 `
  --out-cm models\confusion_matrix_face.png --no-show

python src\gradcam_and_errors.py
```

### 5. Canlı Sürükle-Bırak Web Arayüzü (Önerilen)
Tarayıcıdan sürükle-bırak video yükleyip **2-Model Ensemble + TTA + Grad-CAM + 10 Yüz Karesi** sonuçlarını anlık görmek için (ekstra paket gerektirmez):
```powershell
python app.py --open
```
Sunucu `http://127.0.0.1:8000` adresinde açılır.

### 6. Tek Video Tahmini (CLI + TTA)
Herhangi bir `.mp4` / `.avi` / `.mov` / `.mkv` videosunu doğrudan terminalden analiz etmek için:
```powershell
python src\predict_video.py yol\video.mp4
```
Opsiyonel parametreler: `--model`, `--threshold 0.79`, `--no-tta`, `--save-crops cikti_klasoru`.

### 7. 518 Test Videosu için Ensemble + TTA Submission Üretimi
```powershell
python src\predict_test.py --batch-size 16
```
İki bağımsız model (`best_model_face.pth` + `best_model_face_unseen_id.pth`) ve TTA ortalamasıyla 518 test videosunu tahmin eder (**%97.49 sınıf uyumu**, **0.9619 korelasyon**, `176 Gerçek / 342 Sahte`). Çıktılar: `data/processed/submission_face_ensemble.csv` ve `data/processed/test_predictions_ensemble_detailed.csv`.

---

## Proje Yapısı

```text
Deepfake-Detection/
├── app.py                           # Sıfır bağımlılıklı sürükle-bırak Web Demo arayüzü
├── .gitignore
├── requirements.txt
├── README.md
├── Deepfake_Detection_Gelisme_Raporu.docx
├── src/
│   ├── prepare_dataset.py           # Ham videolardan metadata CSV üretimi
│   ├── split_dataset.py             # İlk 80/20 stratify video bölünmesi
│   ├── extract_face_frames.py       # YuNet ile 1:1 kare Face-Crop çıkarma
│   ├── audit_identity_leakage.py    # YuNet alignCrop + SFace kimlik sızıntısı denetimi
│   ├── create_unseen_id_split.py    # 59 ünlü kümelemesi ile kişi-ayrık split
│   ├── data_loader.py               # DeepfakeDataset (video-tutarlı augmentation dahil)
│   ├── model.py                     # DeepfakeCNNLSTM (EfficientNet-B0 + LSTM)
│   ├── train_face.py                # AMP + AdamW + CosineLR Face-Crop eğitimi
│   ├── evaluate.py                  # Genel ve kaynak bazlı ROC-AUC / Confusion Matrix
│   ├── gradcam_and_errors.py        # Grad-CAM karşılaştırması ve hata analizi
│   ├── predict_video.py             # Tek video CLI tahmin aracı (TTA destekli)
│   ├── predict_test.py              # 518 test videosu için Ensemble + TTA submission
│   └── train.py / auc_analysis.py / threshold_analysis.py / probability_analysis.py
├── models/
│   ├── best_model_face.pth          # Ana Face-Crop CNN-LSTM modeli
│   ├── best_model_face_unseen_id.pth# Kişi-ayrık doğrulama modeli
│   ├── best_model_balanced.pth      # Korunan eski full-frame baseline modeli
│   ├── confusion_matrix_face.png    # Yeni model confusion matrix
│   ├── gradcam_comparison.png       # Eski vs yeni model Grad-CAM karşılaştırması
│   └── face_detection_yunet_2023mar.onnx / face_recognition_sface_2021dec.onnx
├── archive/                         # Arşivlenen eski/çelişkili kopyalar
└── data/processed/                  # Metadata CSV'leri, yüz kareleri ve tahmin çıktıları
```

---

## Kapsam ve Sınırlılıklar
- Model **Celeb-DF** (yüz değiştirme / face-swap) veri seti üzerinde eğitilmiştir; bu alanda yüksek doğruluk sağlar.
- Sıfırdan üretilen modern diffusion / text-to-video (Sora, Kling, Veo vb.) içerikleri veya yüz içermeyen sahneler eğitim dağılımının dışındadır; bu tür içerikler için çok-kaynaklı ek eğitim verisi gerekir.
