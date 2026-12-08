# 🧠 Alzheimer's Disease Clinical Screening & LSB Steganography (Streamlit App)

> **Aplikasi Clinical Decision Support System (CDSS) Berstandar CRISP-DM**  
> Menggabungkan **Machine Learning Klasifikasi Biner dengan Scikit-Learn Pipeline Bebas Data Leakage** dan modul **Keamanan Data Medis (Steganografi LSB + Enkripsi AES-256-GCM)** dalam satu aplikasi **Streamlit** terpadu.

---

## 1. Ringkasan Eksekutif

- **Masalah Klinis:** Deteksi dini risiko Penyakit Alzheimer sebagai alat bantu skrining awal (*triage* / CDSS) sebelum evaluasi lanjutan dokter spesialis (bukan pengganti diagnosis medis resmi).
- **Dataset:** `alzheimers_disease_data.csv` — **2.149 rekam medis pasien** (usia 60–90 tahun), `35` kolom awal → **`32` fitur aktif + `1` target `Diagnosis`** (`64,63%` Negatif vs `35,37%` Positif; `0` missing values, `0` duplikat).
- **Jaminan Zero Data Leakage:**
  1. `train_test_split(..., test_size=0.15, stratify=y, random_state=42)` dieksekusi **terlebih dahulu** sebelum imputasi, scaling, atau encoding apa pun.
  2. Seluruh preprocessing (`SimpleImputer`, satu `StandardScaler`, `OneHotEncoder(drop="first")`) dibungkus di dalam `ColumnTransformer` + `sklearn.pipeline.Pipeline` dan masuk langsung ke `GridSearchCV(cv=StratifiedKFold(5))`.
  3. Menghapus *double scaling* redundan (`MinMaxScaler` + `StandardScaler`) dan *dummy trap* (`_0`/`_1` pada fitur biner).
  4. Pemilihan model terbaik dilakukan berdasarkan **5-Fold Stratified CV F1-Score pada `X_train`**, dan kalibrasi ambang klinis dilakukan dari **Out-of-Fold `X_train`** (tidak menyentuh `X_test`).
- **Hasil Champion Model (`Gradient Boosting Classifier`, bebas leakage):**
  - **5-Fold Stratified CV F1 (`X_train`):** `92,15% ± 1,44%` (Overfit gap hanya `2,14%`)
  - **Holdout Test Set (`N = 323`):** **Akurasi `95,98%`**, **Positive Recall (Sensitivity) `94,74%`**, **Positive Precision `93,91%`**, **Positive F1 `94,32%`**, **Specificity `96,65%`**, **ROC-AUC `0,9508`**, **PR-AUC `0,9368`**, **False Negative turun dari `9` → `6` kasus**.
- **Proteksi Data Klinis Terintegrasi:** Output prediksi model secara otomatis mengalir ke modul **Steganografi LSB (kanal Merah PNG lossless)** dengan opsi enkripsi **AES-256-GCM (PBKDF2-SHA256)** dan dapat didekode kembali 100% utuh.

---

## 2. Struktur Proyek

```text
E:\alzheimer\
├── app.py                                           # Aplikasi utama Streamlit (5 halaman CRISP-DM end-to-end)
├── train_pipeline.py                                # Skrip CLI pelatihan & evaluasi Pipeline anti-leakage
├── run_app.bat                                      # Peluncur cepat Streamlit di Windows
├── requirements.txt                                 # Daftar dependensi Python
├── alzheimers_disease_data.csv                      # Dataset pasien Alzheimer (2.149 × 35)
├── stegblo_Binary_classification_alzheimers.ipynb   # Notebook eksplorasi CRISP-DM asli
├── src/
│   ├── __init__.py
│   ├── config.py                                    # Skema 32 fitur, Kamus Data, label kategori, & preset pasien
│   ├── pipeline.py                                  # ColumnTransformer + Pipeline, 5-Fold Stratified CV, OOF threshold, fairness & error analysis
│   └── steganography.py                             # LSB Steganography (ALZ2 + AES-256-GCM + kompatibel format legacy [END])
└── artifacts/
    ├── best_model_pipeline.joblib                   # Artefak Pipeline lengkap (preprocessor + Champion GBC)
    └── evaluation_summary.json                      # Ringkasan benchmark 6 model, kurva ROC/PR, XAI, fairness, & error analysis
```

---

## 3. Cara Menjalankan Aplikasi

### Opsi A — Peluncur Cepat Windows
Klik dua kali [`run_app.bat`](./run_app.bat), atau jalankan dari PowerShell/CMD:
```powershell
cd E:\alzheimer
.\.venv\Scripts\streamlit.exe run app.py
```

### Opsi B — Melatih Ulang Pipeline dari CLI
```powershell
cd E:\alzheimer
.\.venv\Scripts\python.exe train_pipeline.py
```

---

## 4. Fitur Utama Aplikasi Streamlit (`app.py`)

1. **🏠 1. Bisnis & Ringkasan:** KPI eksekutif, disclaimer klinis, matriks risiko FN vs FP, dan peta alur CRISP-DM.
2. **📊 2. Data & Audit EDA:** Kamus Data 32 fitur aktif, distribusi interaktif (termasuk bimodal `MMSE`), perbaikan label `FamilyHistoryAlzheimers` & binning usia (`include_lowest=True`), uji hipotesis **Chi-Square ($\chi^2$)**, dan korelasi fitur.
3. **🔧 3. Pipeline Anti-Leakage:** Tabel audit *Sebelum vs Sesudah*, skema `ColumnTransformer`, bukti *Stratified Split*, 7 guardrail anti-leakage, dan tombol **Latih Ulang Pipeline** langsung dari antarmuka.
4. **📈 4. Modeling & Evaluasi:** Benchmark 6 algoritma (CV F1 ± std, Overfit Gap, Positive Recall/F1, ROC-AUC, PR-AUC, FN), kurva ROC & PR, *Confusion Matrix* + simulasi threshold OOF, **Feature Importance bersih** (tanpa pemecahan `_0`/`_1`), *Error Analysis* kasus FN, dan *Subgroup Fairness*.
5. **🩺 5. Skrining & Proteksi LSB (End-to-End):**
   - **Skrining Pasien Tunggal:** Preset profil / sampel holdout test nyata, gauge probabilitas risiko, perbandingan terhadap populasi latih (`X_train`), dan tombol langsung **Encode LSB (+ AES-256-GCM)** ke citra PNG lossless (dengan metrik PSNR & kapasitas).
   - **Skrining Massal (Batch CSV):** Unduh template, unggah CSV mentah, dan unduh hasil prediksi.
   - **Decode & Verifikasi Stego:** Ekstrak dan verifikasi catatan klinis dari citra PNG stego (format `ALZ2` maupun legacy notebook `[END]`).
