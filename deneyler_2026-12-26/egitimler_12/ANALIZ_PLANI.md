# D1 ve D3 analiz planı (eğitimler başlamadan yazıldı, 26 Aralık 2026)

**Koşullar** (her biri 3 tohum: 42, 43, 44; tarif `src/train_face.py` ile aynı, 12 epoch):
| Kol | Girdi | Model |
|---|---|---|
| `tam` | Tam kare, 224x224 | CNN + LSTM |
| `yuz` | Yalnız yüz kırpması (mevcut kareler) | CNN + LSTM |
| `maskeli` | Tam kare, yüz bölgesi gri | CNN + LSTM |
| `yuz_ort` | Yalnız yüz kırpması | CNN + düz ortalama (LSTM yok) |

- `tam` ve `maskeli` aynı çözülmüş kareden üretilir. Maske, ana yüzde yüz kırpmasıyla aynı kutudur (YuNet kutusu x 1,5); karede bulunan diğer yüzler de kapatılır.
- Epoch ve eşik yalnızca doğrulama setinde seçilir (`train_face.py` seçim skoru; eşik dengeli doğruluğa göre). Test her koşuda bir kez, en sonda tahmin edilir ve ayar için kullanılmaz.
- Tahminlerde projedeki gibi yatay çevirme ortalaması (TTA) kullanılır.

**Ölçütler (test):** Kol içindeki AUC = üç tohumun AUC ortalaması. %95 GA: kişi bazlı bootstrap (2000 tekrar; küme = dosya adındaki ilk kişi, YouTube-real'de video).
- **H1 (birincil):** `maskeli` kolda AUC(YouTube-real, sahte) - AUC(Celeb-real, sahte). H1 desteklenir: farkın GA'sı 0'ın üstünde VE YouTube AUC GA'sı 0,5'in üstünde. "Ayıramaz" kısmı ayrıca Celeb-real AUC GA'sının 0,5'i içermesine (veya altında kalmasına) bakılarak yazılır. AUC'ler benzerse H1 yanlışlanır.
- **H3 (birincil):** `yuz` - `yuz_ort` genel AUC farkı. GA 0'ın üstündeyse LSTM daha iyidir ve H3 yanlışlanır. GA tümüyle +-0,01 içindeyse "pratikte eşdeğer", değilse "fark gösterilemedi" denir.
- İkincil: `yuz` - `tam` AUC farkı; tohum bazında McNemar. Birincil iki testin p değerlerine Holm düzeltmesi.

**Bilinen sınırlar:** Test etiketleri dosya adından çıkarıldı. Maskenin yeri ve boyu görünür kalır. Sahte videolar yeniden kodlandığı için arka planda sıkıştırma izi olabilir. Doğrulama videolarının sahne ve kişileri eğitimle ortak olabilir.
