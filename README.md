# Yoğun Bakımda Sepsis Erken Uyarı Sistemi

Yoğun bakım hastalarının saatlik zaman serilerinden sepsisi **klinik tanıdan 4–12 saat önce** öngörmeye çalışan,
derin öğrenme tabanlı bir karar destek prototipi. Sakarya Üniversitesi Bilgisayar Mühendisliği Tasarımı dersi projesidir.

> ⚠️ Araştırma prototipidir; klinik kullanım için değildir.

## Özet

| | |
|---|---|
| **Veri** | PhysioNet/CinC Challenge 2019: 2 hastane, 40.336 hasta, saatlik 40 değişken |
| **Ana model** | Nedensel TCN (5 blok, genişleme 1–16, 63 saatlik geçmiş), 103 özellik |
| **Karşılaştırılan modeller** | HGB (referans), GRU, nedensel Transformer |
| **Alarm kuralı** | Risk, doğrulama kümesinden seçilen eşiğin (saatlerin %10'u) üstünde **3 saat art arda** |
| **Açıklanabilirlik** | Expected Gradients (gradyan tabanlı SHAP) |
| **Arayüz** | Streamlit paneli + SQLite (alarm, açıklama, klinisyen geri bildirimi) |

### Nihai test sonuçları (6051 test hastası, %95 bootstrap güven aralığı)

| Ölçüt | Değer |
|---|---|
| AUPRC | 0.131 [0.114–0.154] |
| AUROC | 0.827 [0.811–0.843] |
| PhysioNet Utility | 0.353 [0.315–0.391] |
| Yakalanan sepsis | %63.2 [58.0–68.4] |
| Sepsisten ≥4 saat önce alarm | %58.2 [53.5–63.4] |
| 4–12 saat penceresinde alarm | %52.1 [46.9–57.3] |
| Yanlış alarmlı sağlıklı hasta | %14.1 [13.2–15.1] |
| Alarm / 100 hasta-gün | 14.1 [13.1–15.1] |

Hastaneler arası testte, eğitimde görülmeyen hastanede AUPRC %34–51 düşmüştür. Model yeni bir hastanede
yerel veriyle yeniden değerlendirilmeden kullanılmamalıdır.

## Kurulum ve çalıştırma

Python 3.10 veya üstü gerekir.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Panel tarayıcıda `http://localhost:8501` adresinde açılır.

## Testler

```bash
python test_core.py          # ön işleme ve risk Colab ile aynı mı, nedensellik, alarm kuralı, SHAP tamlığı, hız
python test_database.py      # SQLite katmanı: kayıt, tekrar alarm önleme, geri bildirim, bütünlük kuralları
python test_performance.py   # panelin test kümesi ölçütleri, nihai test sonuçlarıyla aynı mı
```

Toplam 20 test; hepsi geçmektedir.

## Proje yapısı

```
├── app.py               Streamlit paneli (hasta izleme + model performansı sekmeleri)
├── core.py              Model, ön işleme, risk, SHAP açıklaması, alarm kuralı
├── database.py          SQLite şeması ve sorguları
├── performance.py       Test kümesi değerlendirmesi (hasta düzeyi ölçütler, eşik eğrisi)
├── test_*.py            Testler
├── data/                Eğitilmiş model, ön işleme parametreleri, test hastaları
└── notebooks/           Colab notebook'ları (veri hazırlama → eğitim → XAI → nihai test)
```

### Notebook'lar

| Notebook | İçerik |
|---|---|
| `01_veri_hazirlama` | Veriyi indirme, hasta düzeyinde katmanlı bölme (eğitim / doğrulama / test) |
| `02_onisleme_baseline` | Kırpma, ileri doldurma, maske ve son ölçümden geçen süre, z-skor; HGB referans modeli |
| `03_gru` | GRU, nedensel TCN ve Transformer eğitimi |
| `04_xai_ablasyon` | SHAP açıklamaları, ablasyon, hastane kısayolu analizi, hastaneler arası test |
| `05_final_test` | Eşik seçimi, test kümesinde tek seferlik değerlendirme, bootstrap güven aralıkları |

## Panel

- **Hasta izleme:** Test hastasının verisi saat saat akar; her saatte risk hesaplanır, alarm kuralı uygulanır.
  Alarmlar SHAP açıklamasıyla birlikte veritabanına kaydedilir ve klinisyen alarmı "yerinde" ya da "gereksiz"
  olarak işaretleyebilir.
- **Model performansı:** Seçilen eşik ve kuralla tüm test kümesinde hasta düzeyi ölçütler, erken uyarı ile
  yanlış alarm arasındaki denge eğrisi ve nihai test sonuçları.
- **Değerlendirme modu:** Gerçek sepsis bilgisini ve örnek hasta gruplarını gösterir. Kapatıldığında panel
  yalnızca klinikte bilinebilecek bilgileri gösterir.

## Veri kaynağı ve lisans

Veri: Reyna, M. A. vd. (2020). *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in
Cardiology Challenge 2019.* Critical Care Medicine, 48(2), 210–217. Veri kümesi PhysioNet üzerinden
CC BY 4.0 lisansıyla yayımlanmıştır: https://physionet.org/content/challenge-2019/

## Yazar

Sude Naz Çimen, Sakarya Üniversitesi, Bilgisayar ve Bilişim Bilimleri Fakültesi, Bilgisayar Mühendisliği
