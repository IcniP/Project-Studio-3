# Studio Proyek 3 — Fine-Tuning Transformer Pretrained untuk Klasifikasi Sentimen SmSA

**Mata Kuliah:** Pembelajaran Mendalam (`IF25-40401`)  
**Repository:** [IcniP/Project-Studio-3](https://github.com/IcniP/Project-Studio-3)

## Anggota Kelompok

| No. | Nama | NIM | GitHub |
| --- | --- | --- | --- |
| 1 | Awi Septian Prasetyo | `123140201` | [@Awesome1209](https://github.com/Awesome1209) |
| 2 | Dzaky Pramadhani | `123140208` | [@WillJe65](https://github.com/WillJe65) |
| 3 | M Farisi Suyitno | `123140152` | [@IcniP](https://github.com/IcniP) |

## Gambaran Umum Eksperimen Notebook

Notebook utama ([`STUDIO3_123140201_123140208_123140152.ipynb`](STUDIO3_123140201_123140208_123140152.ipynb)) membandingkan performa dan efisiensi tiga model Transformer *pretrained* dengan dua strategi *fine-tuning* untuk klasifikasi sentimen bahasa Indonesia pada dataset **SmSA (IndoNLU)** dengan 3 kelas (`negative`, `neutral`, `positive`).

### Dataset & Baseline
- **Sumber data:** IndoNLU SmSA (`train_preprocess.tsv`: 11.000 teks, `valid_preprocess.tsv`: 1.260 teks, `test_preprocess.tsv`: 500 teks), diverifikasi dengan checksum SHA-256.
- **Pembersihan & split:** Duplikat, teks dengan label bertentangan, dan tumpang tindih dengan teks uji dibuang. Data latih disampel secara terstratifikasi menjadi **3.000 teks**; data validasi dipakai memilih epoch terbaik; **500 teks uji** dipakai sekali per run untuk evaluasi akhir.
- **Baseline:** TF-IDF (word 1–2 gram + char 3–5 gram) + Logistic Regression menghasilkan **Akurasi 0,7240** dan **Macro F1 0,6119** (recall kelas `neutral` ≈ 0,17).

### Rancangan Eksperimen (18 Run)
- **Backbone (3):**
  - **IndoBERT** (`indobenchmark/indobert-base-p1`)
  - **mBERT** (`google-bert/bert-base-multilingual-cased`)
  - **mDistilBERT** (`distilbert/distilbert-base-multilingual-cased`)
- **Strategi Fine-Tuning (2):**
  - **Full Fine-Tuning (`full`)**: seluruh parameter backbone dan classification head dilatih.
  - **Partial Freezing (`partial`)**: embedding dan separuh blok transformer awal dibekukan (6 dari 12 blok pada IndoBERT & mBERT; 3 dari 6 blok pada mDistilBERT).
- **Seed (3):** `42`, `123`, `2026` (total 3 × 2 × 3 = **18 run**).
- **Hyperparameter seragam:** `max_length=128`, `batch_size=16`, `epochs=3`, AdamW (`lr=3e-5`, `weight_decay=0.01`), linear warmup 10%, gradient clipping `1.0`, dan AMP FP16.

### Hipotesis yang Diuji
1. **H1 — Didukung:** Macro F1 IndoBERT `full` lebih tinggi daripada mBERT `full` (+12,28 poin persentase).
2. **H2 — Didukung:** mDistilBERT `full` lebih cepat daripada mBERT `full` baik pada waktu latih maupun latensi forward.
3. **H3 — Didukung sebagian:** Partial freezing menekan waktu latih dan memori GPU di ketiga backbone, tetapi hanya kompetitif (penurunan Macro F1 ≤ 1 pp) pada **IndoBERT**.

## Ringkasan Hasil Eksperimen

Nilai rata-rata ± simpangan baku dari 3 seed berdasarkan [`Berkas Hasil/rekap_agregat_smsa_7bdfbc765a9d.csv`](Berkas%20Hasil/rekap_agregat_smsa_7bdfbc765a9d.csv):

| Backbone | Strategi | Accuracy | Macro F1 (Mean ± SD) | Macro F1 Max | Waktu Latih (s) | Forward (ms) | Peak GPU (MiB) | Params Trainable / Total |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IndoBERT** | `partial` | **0,9060 ± 0,0072** | **0,8752 ± 0,0088** | **0,8837** | 38,24 | 13,47 | 1.269,97 | 42,5M / 123,9M |
| IndoBERT | `full` | 0,8987 ± 0,0031 | 0,8649 ± 0,0013 | 0,8664 | 67,44 | 9,95 | 2.414,79 | 123,9M / 123,9M |
| mBERT | `full` | 0,8000 ± 0,0106 | 0,7421 ± 0,0045 | 0,7464 | 89,63 | 10,93 | 3.432,39 | 177,3M / 177,3M |
| mBERT | `partial` | 0,7300 ± 0,0020 | 0,6909 ± 0,0139 | 0,7027 | 43,13 | 10,45 | 1.537,94 | 42,5M / 177,3M |
| mDistilBERT | `full` | 0,7440 ± 0,0092 | 0,6991 ± 0,0153 | 0,7129 | 55,76 | 4,85 | 2.605,90 | 134,7M / 134,7M |
| mDistilBERT | `partial` | 0,6573 ± 0,0221 | 0,6084 ± 0,0260 | 0,6323 | **21,64** | 5,27 | **961,08** | 21,3M / 134,7M |

**Kesimpulan utama:** **IndoBERT + Partial Freezing** memberikan trade-off terbaik sesuai kriteria toleransi 1 poin persentase: mencapai Macro F1 tertinggi (**0,8752 ± 0,0088**), sekitar **43% lebih cepat** waktu latihnya, dan sekitar **47% lebih hemat** puncak memori GPU dibanding IndoBERT Full Fine-Tuning.

> **Catatan:** Narasi evaluasi di dalam notebook merujuk pada waktu latih dan latensi forward sedikit berbeda (mis. IndoBERT `partial`: 38,89 s dan 10,52 ms) akibat variasi pengukuran waktu GPU; metrik akurasi, Macro F1, memori puncak GPU, dan jumlah parameter konsisten dengan berkas CSV.

## Struktur Berkas

```text
.
├── Berkas Hasil/
│   ├── hasil_smsa_7bdfbc765a9d.csv           # Log metrik lengkap 18 run
│   └── rekap_agregat_smsa_7bdfbc765a9d.csv   # Rekap agregat (mean, std, max) 3 seed
├── STUDIO3_123140201_123140208_123140152.ipynb
├── STUDIO3_123140201_123140208_123140152.pdf
├── LAPORAN HASIL EKSPLORASI STUDIO 3 - Google Docs.pdf
├── Studio Proyek 3 — Fine-Tuning Transformer SmSA.pptx
└── README.md
```
