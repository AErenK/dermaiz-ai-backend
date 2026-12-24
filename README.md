# Dermaİz AI Backend

**Dermaİz** cilt lezyonu ön değerlendirme ve teletriyaj mobil uygulaması (Android & iOS) için geliştirilmiş **FastAPI + PyTorch** yapay zekâ servisi.

> **Klinik Sorumluluk Sınırı:** Bu servis kesin tıbbi tanı koymaz; yalnızca hekim değerlendirmesine ön triyaj ve açıklanabilir karar desteği sağlar.

## Özellikler

- **Hibrit Derin Öğrenme Modeli:** `EfficientNet-B2` (`260×260`) omurgası ile dermatoskopik (`HAM10000`) ve akıllı telefon (`PAD-UFES-20`) görüntüleri üzerinde eğitim; 13 sınıflı (`Skin22` dahil) genişletilmiş `v3` eğitim hattı.
- **Kalibrasyon & Belirsizlik:** `Temperature Scaling (T=1.5)`, **4-yönlü Test-Time Augmentation (TTA)** ve **Shannon Entropisi** tabanlı belirsizlik tespiti.
- **Açıklanabilir Yapay Zekâ (XAI):** Her analiz için **Grad-CAM** odak ısı haritası üretimi ve temel morfolojik öznitelik çıkarımı (`asymmetry_score`, `border_irregularity`, `color_variation`, `derma_evidence_score`).
- **Görüntü Kalite Filtresi:** OpenCV tabanlı çözünürlükten bağımsız bulanıklık (`512×512` Laplacian varyansı) ve parlaklık denetimi.
- **Güvenlik Katmanı:** IP tabanlı rate limiting (`20 req/dk`), `8 MB` yükleme ve decompression-bomb (`12 MP`) sınırı, MIME & Pillow magic-byte doğrulaması, güvenlik HTTP başlıkları ve opsiyonel `DERMAIZ_API_KEY` doğrulaması.

## Deneysel Sonuçlar

| Model | Veri Seti | Test Doğruluğu | Macro F1 | Melanom (`mel`) F1 |
| :--- | :--- | :---: | :---: | :---: |
| Baseline (`EfficientNet-B0`) | HAM10000 (`n=1494`) | %80.46 | 0.6970 | 0.5196 |
| Hibrit v1 (`EfficientNet-B0`) | HAM10000 + PAD-UFES-20 (`n=1859`) | %79.72 | 0.7128 | 0.5519 |
| Hibrit v2 (`EfficientNet-B2`, 7 Sınıf) | HAM10000 + PAD-UFES-20 (`n=1859`) | %81.76 | 0.7219 | **0.6266** |
| Hibrit v3 (`EfficientNet-B2`, 13 Sınıf) | HAM10000 + PAD-UFES-20 + Skin22 (`n=3328`) | %81.85 | 0.7936 | 0.6161 |
| **Hibrit v5 (`ConvNeXt-Tiny`, 19 Sınıf)** | HAM10000 + PAD-UFES-20 + Skin22 (`n=3328`) | **%83.68** | 0.7868 | 0.6145 |

- **Temperature Scaling (`T=1.5`) Kalibrasyonu:** HAM10000 test setinde ECE değeri `0.0857` → **`0.0285`** seviyesine düşürülmüştür.
- **Akıllı Telefon Alt Kümesi (`PAD-UFES-20`, `n=329`):** Hibrit v2 ile **%76.29** doğruluk (`weighted F1: 0.7611`).
- **Triyaj Kıyaslaması & McNemar Testi (`25` Senaryo):** Yaklaşım 1 (`%36.0`, `16` düşük öncelik hatası) vs. Yaklaşım 2 (**`%96.0`**, **`0`** düşük öncelik hatası) — McNemar $\chi^2 = 11.53$, **$p = 0.000275$**.

## Kurulum ve Çalıştırma

```bash
conda activate base
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Opsiyonel API anahtarı ile başlatmak için:

```bash
export DERMAIZ_API_KEY="gizli-anahtar"
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Uç Noktalar

- `GET /health` — Servis durumu ve aktif model bilgisi
- `POST /analyze` — Görsel (`multipart/form-data`, `file`) alır; sınıf tahmini, kalibre edilmiş güven skoru, entropi, kalite sonucu, morfolojik skorlar ve Base64 Grad-CAM döndürür.

## Dosya Yapısı

- `main.py` — FastAPI analiz servisi, kalite filtresi, TTA, Grad-CAM ve güvenlik ara katmanları
- `train_ham10000.py` — HAM10000 temel eğitim betiği (`7` sınıf)
- `train_hybrid.py` — HAM10000 + PAD-UFES-20 hibrit `v1` eğitim betiği (`EfficientNet-B0`)
- `train_hybrid_v2.py` — `EfficientNet-B2` + `WeightedRandomSampler` + `Macro F1` checkpoint (`v2`)
- `train_hybrid_v3.py` — HAM10000 + PAD-UFES-20 + Skin22 (`13` sınıf) kapsamlı cilt hastalıkları eğitimi
- `train_hybrid_v5_19class.py` — Dengeli `19` sınıf eğitimi (`vitiligo`, `rosacea`, `scc`, `bullous`, `drug_eruption`, `bites` ayrılmış; `ConvNeXt-Tiny` / `EfficientNet-B2`)
- `evaluate_experiments.py` — Karışıklık matrisi, ECE kalibrasyonu ve Yaklaşım 1 vs. Yaklaşım 2 triyaj kıyaslaması
