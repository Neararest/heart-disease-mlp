# Product Requirements Document (PRD) & Panduan Kerja Proyek

**Prediksi Risiko Penyakit Jantung Menggunakan Neural Network (MLP) dengan Analisis Hyperparameter dan Perbandingan Algoritma Machine Learning**

## 1. Informasi Proyek & Tujuan

* **Mata Kuliah:** Kecerdasan Artifisial — S1 Sains Data, FMIPA Universitas Negeri Surabaya (Gasal 2026/2027)

* **Tim Pengembang (Kelompok 1):**

  1. Muhammad Alvian Alpha Romeo (`25031554080`)

  2. Mochammad Fawwaz Muslih (`25031554126`)

  3. Ibnu A. Zahran Latua (`25031554053`)

* **Dosen Pengampu:** Dr. Heri Purnawan, S.Si., M.Si. & Kartika Chandra Dewi, S.Si., M.Si.

* **Tujuan Utama Sistem:**

  1. Menganalisis pengaruh variasi hyperparameter (epoch, learning rate, jumlah hidden layer, jumlah neuron, dan fungsi aktivasi) terhadap performa model Neural Network (**Multilayer Perceptron / MLP**).

  2. Membandingkan performa model **MLP** terbaik dengan algoritma **Random Forest** dan **K-Nearest Neighbor (KNN)** menggunakan metrik Accuracy, Precision, Recall, F1-Score, AUC-ROC, dan Confusion Matrix.

  3. Menyediakan interpretabilitas model berbasis **SHAP (SHapley Additive exPlanations)** untuk menjelaskan kontribusi fitur terhadap prediksi.

  4. Mengimplementasikan model terbaik ke dalam **aplikasi web interaktif berbasis Streamlit** sebagai alat bantu skrining awal risiko penyakit jantung (bukan pengganti diagnosis medis).

### Ruang Lingkup

**In scope** (sesuai proposal):

* EDA, preprocessing (hapus duplikat, encoding kategorikal, normalisasi numerik).

* Split 80:20, SMOTE hanya pada data latih.

* MLP (TensorFlow/Keras) dengan analisis 5 hyperparameter; Random Forest dan KNN (Scikit-learn).

* Dropout + Early Stopping pada MLP; 5-Fold Cross Validation.

* Metrik: Accuracy, Precision, Recall, F1-Score, AUC-ROC, Confusion Matrix.

* Interpretasi SHAP.

* Aplikasi web Streamlit.

* notebook juga harus jalan lokal di VS Code/Antigravity).

## 2. Pemetaan Struktur Folder & Tanggung Jawab File

Seluruh pengembangan **wajib** mengikuti struktur repositori berikut. File baru hanya ditambahkan sesuai spesifikasi di bawah ini:

```
heart-disease-mlp-main/
├── data/
│   ├── raw/
│   │   └── heart_2022_no_nans.csv          # Dataset mentah CDC 2022 (246.022 baris, 40 kolom) - READ ONLY
│   └── processed/                          # Output data bersih, hasil split (80:20), & data terproses
├── models/                                 # Model tersimpan (.keras/.h5 untuk MLP, .joblib/.pkl untuk RF/KNN & preprocessor)
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb          # Tahap 1: EDA, pembersihan duplikat, split 80:20, encoding & scaling
│   ├── 02_baseline_models.ipynb            # Tahap 2: Pelatihan & 5-Fold CV untuk Random Forest & KNN (+ SMOTE)
│   ├── 03_mlp_hyperparameter_tuning.ipynb  # Tahap 3: Eksperimen OFAT 5 hyperparameter MLP + Dropout + Early Stopping
│   └── 04_evaluation_shap.ipynb            # Tahap 4: Evaluasi komparatif di data uji, Confusion Matrix, ROC, & SHAP
├── outputs/
│   ├── figures/                            # Seluruh grafik resolusi tinggi (.png) untuk laporan
│   │   ├── 01_target_distribution.png      # (Sudah tersedia)
│   │   └── 02_numeric_correlation.png      # (Sudah tersedia)
│   └── logs/                               # Log eksperimen hyperparameter & metrik evaluasi (.csv / .json)
├── reports/                                # Draft & final laporan PDF, ringkasan tabel hasil
├── app.py                                  # [BARU] Aplikasi web interaktif Streamlit (Deployment)
├── PRD.md                                  # Dokumen panduan kerja ini
├── README.md                               # Dokumentasi ringkas repositori & cara menjalankan proyek
└── requirements.txt                        # Daftar dependensi Python

```

## 3. Spesifikasi Data (Data Contract)

* **Sumber Data:** `data/raw/heart_2022_no_nans.csv` (*Indicators of Heart Disease 2022*, survei CDC via Kaggle).

* **Dimensi Awal:** `246.022` baris $\times$ `40` kolom (`39` fitur prediktor + `1` target).

* **Variabel Target:** `HadHeartAttack` (Klasifikasi biner: `Yes` $\rightarrow 1$, `No` $\rightarrow 0$).

* **Karakteristik Imbalance:** Kelas minoritas (`Yes`) sekitar $\approx 5\text{--}6\%$ (rasio ketimpangan $\approx 15 : 1$).

* **Pengelompokan 39 Fitur Prediktor:**

  * **6 Fitur Numerik:** `PhysicalHealthDays`, `MentalHealthDays`, `SleepHours`, `HeightInMeters`, `WeightInKilograms`, `BMI`.

  * **22 Fitur Kategorikal Biner (`Yes`/`No` atau `Male`/`Female`):** `Sex`, `PhysicalActivities`, `AlcoholDrinkers`, `HighRiskLastYear`, `HadAngina`, `HadStroke`, `HadAsthma`, `HadSkinCancer`, `HadCOPD`, `HadDepressiveDisorder`, `HadKidneyDisease`, `HadArthritis`, `ChestScan`, `DeafOrHardOfHearing`, `BlindOrVisionDifficulty`, `DifficultyConcentrating`, `DifficultyWalking`, `DifficultyDressingBathing`, `DifficultyErrands`, `HIVTesting`, `FluVaxLast12`, `PneumoVaxEver`.

  * **6 Fitur Kategorikal Ordinal:**

    * `GeneralHealth`: `Poor` (0) $\rightarrow$ `Fair` (1) $\rightarrow$ `Good` (2) $\rightarrow$ `Very good` (3) $\rightarrow$ `Excellent` (4)

    * `AgeCategory`: 13 rentang berurutan (`Age 18 to 24` = 0 s.d. `Age 80 or older` = 12)

    * `LastCheckupTime`: 4 level berurutan (`Within past year...` s.d. `5 or more years ago`)

    * `RemovedTeeth`: `None of them` (0) $\rightarrow$ `1 to 5` (1) $\rightarrow$ `6 or more, but not all` (2) $\rightarrow$ `All` (3)

    * `SmokerStatus`: `Never smoked` (0) $\rightarrow$ `Former smoker` (1) $\rightarrow$ `Current smoker - now smokes some days` (2) $\rightarrow$ `Current smoker - now smokes every day` (3)

    * `ECigaretteUsage`: 4 level berurutan dari `Never used...` hingga `Use them every day`

  * **5 Fitur Kategorikal Nominal:** `State` (54 kategori), `RaceEthnicityCategory` (5), `HadDiabetes` (4), `TetanusLast10Tdap` (4), `CovidPos` (3).

## 4. Spesifikasi Teknis per Tahap (Workflow Pipeline)

> **Aturan Reproduksibilitas:** Gunakan `RANDOM_STATE = 42` secara konsisten pada seluruh proses split data, SMOTE, Cross-Validation, Scikit-learn, dan TensorFlow/Keras.

### Tahap 1: EDA & Preprocessing (`notebooks/01_eda_preprocessing.ipynb`)

* **Input:** `data/raw/heart_2022_no_nans.csv`

* **Kebutuhan Fungsional:**

  1. **Audit Kualitas Data:** Cek dimensi, tipe data, missing values (konfirmasi 0), dan jumlah baris duplikat.

  2. **EDA Visual & Statistik:**

     * Distribusi kelas target (`01_target_distribution.png`).

     * Statistik deskriptif.

     * Korelasi Spearman fitur numerik (`02_numeric_correlation.png`).

     * Asosiasi fitur kategorikal terhadap target menggunakan Cramér's V (`03_categorical_cramers_v.png`).

  3. **Pembersihan Duplikat:** Hapus baris duplikat dengan `drop_duplicates()` sebelum pemisahan data dan catat jumlah baris yang dihapus.

  4. **Mapping Target & Stratified Train-Test Split (`80:20`):**

     * Petakan target `HadHeartAttack`: `Yes` $\rightarrow 1$, `No` $\rightarrow 0$.

     * Pisahkan `X_train, X_test, y_train, y_test` menggunakan `stratify=y` dan `random_state=42`.

  5. **Encoding & Normalisasi (Ringkas dengan `ColumnTransformer`):**

     * Gunakan `ColumnTransformer` yang memadukan `StandardScaler()` untuk fitur numerik dan `OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False)` untuk fitur kategorikal (hindari pemetaan manual berpuluh-puluh baris kecuali memang diperlukan).

     * Fit preprocessor **hanya** pada `X_train`, lalu transform pada `X_train` dan `X_test` untuk mencegah *data leakage*.

     * *(Catatan: Evaluasi dampak kolom `State` yang memiliki 54 kategori terhadap kecepatan KNN dan kepraktisan input Streamlit; dokumentasikan keputusan apakah `State` dipertahankan atau dikecualikan).*

* **Output Wajib:**

  * Data hasil preprocessing tersimpan di `data/processed/` (`X_train.parquet`, `X_test.parquet`, `y_train.parquet`, `y_test.parquet` atau `.csv`/`.npz`).

  * Objek preprocessor tersimpan di `models/preprocessor.joblib` (sudah mencakup scaler + encoder + nama fitur).

  * Gambar EDA tersimpan di `outputs/figures/`.

### Tahap 2: Model Pembanding (`notebooks/02_baseline_models.ipynb`)

* **Input:** Dataset terproses dari `data/processed/`.

* **Kebutuhan Fungsional:**

  1. Bangun dua algoritma pembanding menggunakan **Scikit-learn**:

     * **Random Forest Classifier** (`n_jobs=-1`, `random_state=42`).

     * **K-Nearest Neighbor (KNN)** (`n_jobs=-1`).

  2. Terapkan skema **5-Fold Stratified Cross Validation** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).

  3. **Aturan Anti-Leakage SMOTE:** Terapkan **SMOTE** secara eksklusif di dalam setiap fold pelatihan menggunakan `imblearn.pipeline.Pipeline` (bukan pada data validasi maupun data uji).

  4. Catat rata-rata dan standar deviasi metrik CV (Accuracy, Precision, Recall, F1-Score, AUC-ROC) serta waktu komputasi.

  5. Latih ulang model final Random Forest dan KNN pada seluruh `X_train` yang telah di-SMOTE, lalu simpan model.

* **Output Wajib:**

  * Model tersimpan di `models/random_forest.joblib` dan `models/knn.joblib`.

  * Log hasil 5-Fold CV tersimpan di `outputs/logs/baseline_cv_results.csv`.

### Tahap 3: Analisis Hyperparameter MLP (`notebooks/03_mlp_hyperparameter_tuning.ipynb`)

* **Input:** Dataset terproses dari `data/processed/`.

* **Framework:** TensorFlow / Keras (`Sequential` / Functional API), optimizer **Adam**, loss **`binary_crossentropy`**, output layer 1 neuron dengan aktivasi **Sigmoid**.

* **Mekanisme Regularisasi Wajib (Sesuai Proposal):**

  * **Dropout Layer** di antara hidden layer (misal `0.2`–`0.3`) untuk mencegah overfitting.

  * **Early Stopping** memantau `val_loss` (misal `patience=10`, `restore_best_weights=True`).

* **Desain Eksperimen Hyperparameter (Metode One-Factor-at-a-Time / OFAT — Sesuai Proposal F.3):**
  Tetapkan konfigurasi *default* terlebih dahulu, lalu ubah **satu hyperparameter pada satu waktu** sambil mempertahankan nilai default lainnya:

  | No | Hyperparameter | Nilai Default | Variasi Uji (Wajib Sesuai Proposal) | 
  | ----- | ----- | ----- | ----- | 
  | 1 | **Epoch** | `100` | `{100, 200, 300}` | 
  | 2 | **Learning Rate** | `0.001` | `{0.001, 0.01}` | 
  | 3 | **Jumlah Hidden Layer** | `2` | `{1, 2, 3}` | 
  | 4 | **Jumlah Neuron per Layer** | `64` | `{64, 128}` | 
  | 5 | **Fungsi Aktivasi** | `ReLU` | `{ReLU, Sigmoid}` | 

* **Validasi:** Gunakan **5-Fold Stratified Cross Validation** dengan SMOTE diterapkan khusus di dalam fold latih.

* **Pemilihan Model Terbaik:** Pilih konfigurasi MLP terbaik berdasarkan kombinasi **F1-Score** dan **AUC-ROC** tertinggi (serta memperhatikan **Recall**), lalu latih model MLP final pada `X_train` (dengan SMOTE) dan simpan *learning curve* (`loss` & `val_loss`, `auc`/`accuracy`).

* **Output Wajib:**

  * Log lengkap seluruh eksperimen hyperparameter di `outputs/logs/mlp_hyperparameter_results.csv`.

  * Grafik perbandingan hyperparameter & *learning curve* overfitting di `outputs/figures/05_mlp_hyperparam_analysis.png` dan `06_mlp_learning_curve.png`.

  * Model MLP terbaik di `models/best_mlp.keras`.

### Tahap 4: Evaluasi Komparatif & Interpretabilitas SHAP (`notebooks/04_evaluation_shap.ipynb`)

* **Input:** `X_test`, `y_test` (data uji murni tanpa SMOTE) + model tersimpan (`best_mlp.keras`, `random_forest.joblib`, `knn.joblib`).

* **Kebutuhan Fungsional:**

  1. Evaluasi ketiga model pada data uji yang sama menggunakan **5 metrik wajib**:

     * `Accuracy`, `Precision`, `Recall` (prioritas medis), `F1-Score`, dan `AUC-ROC`.

  2. Buat **Confusion Matrix** untuk masing-masing model (`outputs/figures/07_confusion_matrices.png`).

  3. Buat kurva perbandingan **ROC-AUC** ketiga model dalam satu grafik (`outputs/figures/08_roc_comparison.png`).

  4. *(Opsional/Rekomendasi untuk Imbalanced Data):* Lakukan analisis *decision threshold* pada probabilitas keluaran (ditentukan dari validation fold, bukan data uji) untuk mengoptimalkan keseimbangan Precision–Recall dan memaksimalkan F1-Score.

  5. **Analisis SHAP:**

     * Hitung nilai SHAP pada model terbaik menggunakan sampel representatif dari data uji (misal 500–1.000 sampel untuk efisiensi komputasi).

     * Hasilkan *SHAP Summary Plot (Beeswarm)* dan *SHAP Bar Plot* (`09_shap_summary.png`, `10_shap_importance.png`) untuk menjelaskan faktor risiko paling berpengaruh.

* **Output Wajib:**

  * Tabel perbandingan final ketiga algoritma di `outputs/logs/final_model_comparison.csv`.

  * Seluruh grafik evaluasi dan SHAP di `outputs/figures/`.

### Tahap 5: Deployment Aplikasi Web Interaktif (`app.py`)

* **Framework:** **Streamlit**

* **Kebutuhan Fungsional:**

  1. **Form Input Pengguna Awam:** Antarmuka input kondisi kesehatan & gaya hidup yang ramah pengguna (dikelompokkan dalam bagian yang jelas: Demografi, Gaya Hidup, Riwayat Penyakit, Kondisi Fisik). Nilai input dipetakan secara otomatis ke pipeline preprocessing (`models/preprocessor.joblib`) yang identik dengan tahap pelatihan.

  2. **Output Prediksi Risiko:** Menampilkan probabilitas risiko penyakit jantung (%), kategori risiko (misal Rendah / Sedang / Tinggi), serta indikator visual.

  3. **Penjelasan Fitur (Explainability):** Menampilkan faktor utama yang mendorong hasil prediksi pengguna (berbasis SHAP *waterfall/force* atau kontribusi fitur utama).

  4. **Disclaimer Etis (Wajib Sesuai Proposal):** Menampilkan peringatan secara jelas dan mencolok bahwa aplikasi ini adalah **alat bantu skrining awal berbasis data survei CDC (AS) dan BUKAN pengganti diagnosis dokter atau tenaga medis profesional**, serta mencantumkan keterbatasan konteks populasi Barat vs Indonesia.

## 5. Kriteria Keberhasilan (Acceptance Criteria)

Proyek dinyatakan memenuhi target proposal apabila:

1. **Target Kuantitatif (Proposal F.4):** Model terbaik ditargetkan mencapai **`F1-Score > 0.80`** dan **`AUC-ROC > 0.85`** pada data uji, dengan perhatian utama pada tingginya nilai **Recall** untuk meminimalkan *False Negative*. *(Apabila pada rasio imbalance 15:1 nilai F1-Score di data uji murni berada di bawah 0.80, hasil tetap harus dilaporkan secara jujur disertai analisis ilmiah mengenai trade-off Precision–Recall dan efek threshold).*

2. **Bebas Data Leakage:** SMOTE dan preprocessor (`StandardScaler`/`OneHotEncoder`) dipastikan **tidak pernah** menyentuh data validasi maupun `X_test`.

3. **Kelengkapan Eksperimen:** Kelima hyperparameter MLP telah diuji sesuai rentang proposal, dan ketiga algoritma (MLP, Random Forest, KNN) dibandingkan pada data uji yang sama.

4. **Interpretabilitas:** Grafik SHAP berhasil dihasilkan dan selaras dengan logika medis (misal `HadAngina`, `AgeCategory`, `GeneralHealth`, `HadStroke`).

5. **Aplikasi Berjalan Lancar:** `streamlit run app.py` berjalan tanpa error, menerima input pengguna, mengeluarkan prediksi real-time, dan menampilkan disclaimer etis.

## 6. Aturan Coding & Batasan Teknis (Panduan untuk Antigravity)

### 6.1 Prinsip Kode Sederhana & Ringkas (KISS — Anti *Over-Engineering*)

* **Utamakan kesederhanaan:** Tulis kode yang langsung pada inti tujuan menggunakan fungsi/komponen bawaan pustaka (`scikit-learn`, `pandas`, `keras`, `imblearn`).

* **Hindari kompleksitas yang tidak perlu:** Jangan menambahkan *boilerplate* panjang, pemetaan dictionary manual puluhan baris, ekspor file konfigurasi JSON terpisah, validasi berlapis yang berlebihan, atau membungkus proses prosedural sederhana ke dalam fungsi `def`/kelas apabila inti tujuannya sederhana dan bisa diselesaikan dengan kode singkat.

* **Kapan kode kompleks diperbolehkan?** Hanya jika memang benar-benar dibutuhkan secara teknis (misalnya loop 5-Fold CV + SMOTE + Early Stopping pada Keras, atau logika antarmuka interaktif Streamlit).

**Acuan Langsung — Contoh yang DIANJURKAN (Simpel, Bersih, Idiomatik):**

```
num_cols = X_train_raw.select_dtypes(include=['number']).columns.tolist()
cat_cols = X_train_raw.select_dtypes(exclude=['number']).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

X_train_proc = preprocessor.fit_transform(X_train_raw)
X_test_proc = preprocessor.transform(X_test_raw)
feature_names = preprocessor.get_feature_names_out().tolist()

print(f"Jumlah fitur sebelum encoding : {X_train_raw.shape[1]}")
print(f"Jumlah fitur setelah encoding : {X_train_proc.shape[1]}")
print("Contoh 10 nama fitur baru     :", feature_names[:10])

```

**Contoh yang DIHINDARI (Terlalu Kompleks / Verbose untuk Tujuan Sederhana):**

```
# HINDARI pola seperti ini jika ColumnTransformer sudah cukup:
# - Mendefinisikan manual binary_yes_no_cols (22 kolom), sex_map, yes_no_map
# - Mendefinisikan manual ordinal_maps (puluhan baris dictionary)
# - Memanggil pd.get_dummies() terpisah + assert manual
# - Menyimpan encoding_config.json manual untuk direkonstruksi ulang di app.py
# (Cukup simpan satu objek models/preprocessor.joblib dari ColumnTransformer!)

```

### 6.2 Struktur Notebook, Memori, & Integritas Data

1. **Gaya Penulisan Notebook (`notebooks/*.ipynb`):**

   * Setiap *cell* harus memiliki markdown header yang jelas dan informatif.

   * Tulis alur secara prosedural dan mudah dibaca dari atas ke bawah; hindari abstraksi berlebihan.

2. **Manajemen Memori & Kecepatan (Dataset 246.022 Baris):**

   * Gunakan `n_jobs=-1` untuk Random Forest dan KNN.

   * Perhatian khusus untuk **KNN + SMOTE**: pada \~196k baris data latih, SMOTE 1:1 akan menghasilkan \~370k baris yang sangat berat untuk perhitungan jarak KNN. Gunakan `float32` untuk array fitur dan pantau waktu komputasi (jika KNN melebihi batas waktu/RAM di Colab, dokumentasikan strategi mitigasi seperti `algorithm='auto'`/`sampling_strategy` atau penggunaan GPU/sub-sampling yang terdokumentasi jelas).

   * Untuk MLP di Keras, gunakan `batch_size=256` atau `512` dan aktifkan GPU di Google Colab agar pelatihan 5-Fold CV berjalan cepat.

3. **Integritas Data Mentah:** Jangan pernah memodifikasi atau menimpa file di `data/raw/heart_2022_no_nans.csv`.

4. **Dependensi:** Setiap library baru yang digunakan wajib dicatat di `requirements.txt`.

## 7. Aturan untuk AI Coding Agent (Antigravity)

1. **Baca dokumen ini penuh sebelum menulis kode.** Jangan mengubah nilai hyperparameter, rasio split (80:20), jumlah fold (5), metrik, atau kriteria keberhasilan.

2. **Terapkan prinsip KISS (Bagian 6.1):** Selalu pilih implementasi paling sederhana dan idiomatik. Jangan membuat kode bertele-tele jika fitur bawaan `scikit-learn`/`pandas`/`keras` bisa menyelesaikannya dalam beberapa baris.

3. **Dilarang keras:** SMOTE/scaling/fit encoder sebelum split; SMOTE pada validasi atau uji; memakai data uji untuk memilih model; mengganti metrik utama; mengarang hasil. Jangan menulis angka hasil ke laporan sebelum eksperimen benar-benar dijalankan.

4. Notebook harus *runnable end-to-end* berurutan (`01` $\rightarrow$ `04`), mandiri terhadap *state* kernel, dan hemat memori (data $\pm 246$ ribu baris; SMOTE menggandakan kelas minoritas).

5. Komentar kode dan sel markdown dalam **bahasa Indonesia ilmiah, jelas, konsisten**. Tabel dan gambar diberi nomor dan judul agar dapat dirujuk di laporan (Petunjuk no. 3).

6. Simpan semua luaran penting ke berkas (`outputs/`, `models/`, `reports/`) dengan nama deskriptif. Jangan meng-*commit* berkas besar baru tanpa alasan (`data/raw/` sudah ada).

7. Gunakan seed `42` di semua tempat; catat versi pustaka.

8. Bila instruksi pengguna bertentangan dengan proposal, **sebutkan konfliknya** sebelum mengeksekusi.