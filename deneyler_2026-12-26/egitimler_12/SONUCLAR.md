# D1 ve D3 sonuçları (26 Aralık 2026)

Test: 518 video (340 sahte, 108 Celeb-real, 70 YouTube-real). Değerler üç tohumun AUC ortalaması; parantezde kişi bazlı bootstrap ile %95 güven aralığı (GA). Kurallar `ANALIZ_PLANI.md` dosyasında, eğitimlerden önce yazıldı. Tüm sayılar `sonuclar.csv` dosyasında.

| Kol | Genel | YouTube-real / sahte | Celeb-real / sahte |
|---|---|---|---|
| Yüzü kapatılmış kare | 0,646 (0,600-0,694) | 0,861 (0,801-0,912) | 0,507 (0,461-0,550) |
| Tam kare | 0,896 (0,862-0,927) | 0,962 (0,932-0,987) | 0,852 (0,802-0,896) |
| Yalnız yüz, LSTM | 0,991 (0,982-0,998) | 0,994 (0,982-1,000) | 0,990 (0,977-0,999) |
| Yalnız yüz, düz ortalama | 0,997 (0,994-1,000) | 0,999 (0,997-1,000) | 0,996 (0,991-1,000) |

- **H1 desteklendi.** Yüzü kapatılmış karede iki karşılaştırmanın AUC farkı 0,354 (0,282-0,424), Holm düzeltmeli p = 0,002. Doğrulama setinde fark 0,420 (0,351-0,488).
- **H3 çürütülmedi.** LSTM eksi düz ortalama: -0,006 (-0,013 ile -0,001), Holm düzeltmeli p = 0,014. LSTM daha iyi değil, çok az daha kötü. GA önceden konan +-0,01 sınırını aştığı için "pratikte eşdeğer" denemez. Karar düzeyinde (McNemar) üç tohumun hiçbirinde fark gösterilemedi (p = 0,22; 0,21; 1,00).
- **İkincil:** Yalnız yüz eksi tam kare: 0,096 (0,066-0,128). McNemar üç tohumda da p < 0,001.

## Sınırlar
- Test etiketleri dosya adından çıkarıldı, resmi listeyle doğrulanmadı.
- GA'lar video/kişi örneklemesini kapsar, eğitim tohumu değişkenliğini kapsamaz (yalnız 3 tohum).
- Maskenin yeri ve boyu görünür kaldı. YouTube-real ile sahteyi ayıran ipucu arka plan içeriği, giysi/beden, kadraj veya video kalitesi olabilir; bu deney bunları birbirinden ayırmaz.
- Epoch seçim skoru Celeb-real AUC ağırlıklı (0,6). Maskeli kolda bu AUC şans düzeyinde olduğu için seçim gürültülü ve erken epoch'lara düştü (1, 1, 3).
- Tam kare 224x224'e küçültüldüğü için yüz az piksel kaplıyor. Tam kare ile yalnız yüz arasındaki fark, arka planın yanı sıra yüz çözünürlüğünden de gelebilir.
