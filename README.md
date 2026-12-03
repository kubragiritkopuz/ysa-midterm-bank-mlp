# YSA Vize Projesi – Bank Marketing Verisinde MLP ile İkili Sınıflandırma

Üsküdar Üniversitesi, Yapay Zekâ Mühendisliği Yüksek Lisans – Yapay Sinir Ağları dersi vize projesi.
Öğrenci: Kübra Girit Kopuz (244329057)

Veri sızıntısız kat-içi ön işleme, 6 manuel + 6 otomatik hiperparametre adayı, 3×3 nested cross-validation
ve tahminleri önceden kilitlenmiş bağımsız test ile PyTorch MLP değerlendirmesi.

## Veri
- **UCI Bank Marketing**, yalnızca `bank-additional.csv` (4.119 gözlem, 20 girdi, hedef `y`)
- Kaynak: https://archive.ics.uci.edu/dataset/222/bank+marketing — DOI: https://doi.org/10.24432/C5K306
- Ham veri repoya eklenmemiştir; `01_eda.ipynb` veriyi UCI'dan otomatik indirir.
- `duration` değişkeni hedef sızıntısı nedeniyle modelden çıkarılmıştır.

## Kurulum
**Google Colab (önerilen):** Notebook'ları Colab'da açın; ilk hücre Google Drive'ı bağlar.
Proje klasörü: `MyDrive/YSA_Midterm` (gerekirse `PROJECT_DIR` değişkenini değiştirin).

**Yerel:**
```bash
pip install -r requirements.txt
```
(Notebook'lardaki `google.colab` satırlarını kaldırıp `PROJECT_DIR`'i yerel klasöre ayarlayın.)

## Çalıştırma sırası
| Sıra | Notebook | İçerik | Ürettiği ana dosyalar |
|---|---|---|---|
| 1 | `01_eda.ipynb` | Veri indirme, kopya kontrolü, stratified %80/%20 split, **yalnızca development** üzerinde EDA | `results/dataset_split.csv`, `figures/eda_*.png`, `configs/data_dictionary.csv` |
| 2 | `02_nested_cv.ipynb` | Kat-içi ön işleme, PyTorch MLP, aday kaydı, 3×3 nested CV, referans modeller | `configs/*.json`, `results/manual_search_results.csv`, `results/random_search_results.csv`, `results/outer_cv_results.csv` |
| 3 | `03_final_test.ipynb` | Tam development'ta nihai seçim, 3 seed ile eğitim, **etiketsiz** test tahminlerinin kilitlenmesi; commit'ten **sonra** test metrikleri | `results/final_hyperparameters.json`, `results/test_predictions_locked.csv`, `results/test_metrics.csv`, `results/seed_stability_results.csv` |

Ortak kod: `src/ysa_lib.py` (ön işleme, MLP, eğitim döngüsü, metrikler).

> ⚠️ `03_final_test.ipynb` iki aşamalıdır: (A) hücre 03-0 → 03-5 test etiketlerini okumadan tahminleri kilitler ve commit eder;
> (B) hücre 03-6 ve sonrası yalnızca kilitleme commit'inden sonra çalıştırılır.

## Tekrarlanabilirlik – seed politikası
Temel seed = öğrenci numarasının son 5 hanesi + 2026 = 29057 + 2026 = **31083**

| Kaynak | Seed |
|---|---|
| Python / NumPy / PyTorch | 31083 / 31084 / 31085 |
| Train–test split | 31086 |
| Dış CV / İç CV | 31087 / 31088 |
| Random search (SGD / Adam / AdamW) | 31089 / 31090 / 31091 |
| MLP ağırlık başlangıcı (tüm CV eğitimleri) | 31085 |
| Nihai model seed'leri (birincil önce) | 31085, 31183, 31283 |
| Bootstrap | 31090 |

## Zaman sıralı deney kaydı (commit geçmişi)
| Commit | İçerik |
|---|---|
| `278988f` | Aday konfigürasyonlar (M1–M6, R1–R6), arama uzayı, eğitim ayarları — **nested CV öncesi** |
| `2c187d0` | Nested CV sonuçları |
| `a629297` | Nihai model + **etiketsiz** test tahminleri (kilitleme) |
| `7caf67c` | Test metrikleri, bootstrap GA, seed kararlılığı, hata analizi |

Kamusal veri setinde test etiketlerine erişilebildiğinden bu kayıt kör test garantisi değil, zaman sıralı deney kaydıdır.

## Temel sonuçlar
| | AP | ROC-AUC |
|---|---|---|
| Dış CV – manuel arama (MLP) | 0,395 ± 0,042 | 0,739 ± 0,032 |
| Dış CV – otomatik arama (MLP) | 0,391 ± 0,030 | 0,743 ± 0,032 |
| Dış CV – Logistic Regression | 0,402 ± 0,038 | 0,751 ± 0,045 |
| **Test – MLP M4 (seed 31085)** | **0,497** [0,392; 0,605] | **0,842** [0,788; 0,888] |
| Test – Logistic Regression | 0,516 [0,409; 0,630] | 0,833 [0,774; 0,886] |

## Sistem
Google Colab, CPU (AMD EPYC 7B12, 2 çekirdek, 12 GB RAM, GPU yok), Linux 6.6, Python 3.13.18.
Nested CV süresi ≈ 3,8 dk.

## Klasör yapısı
```
configs/   arama uzayı, manuel/otomatik adaylar, eğitim ayarları, veri sözlüğü
results/   split, iç/dış CV sonuçları, eğitim kayıtları, kilitli tahminler, test metrikleri
figures/   raporda kullanılan grafikler
models/    nihai MLP ağırlıkları, ön işleme nesneleri, Logistic Regression
src/       ortak Python kodu
report.pdf bilimsel teknik rapor
```
