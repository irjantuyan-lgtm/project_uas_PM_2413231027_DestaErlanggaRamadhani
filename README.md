# Project UAS Pembelajaran Mesin (IF502)
**Klasifikasi Kategori Kualitas Pengalaman Pasien BPJS Kesehatan Menggunakan Decision Tree & Gradient Boosting**

- **Nama:** Desta Erlangga Ramadhani
- **NIM:** 2413231027
- **Program Studi:** Informatika, Fakultas Sains dan Teknologi, UHN I Gusti Bagus Sugriwa Denpasar
- **Dosen Pengampu:** I Made Anom Mahartha Dinata, S.Kom., M.Kom.

## Tautan Dataset
Dataset publik Kaggle: [Pelayanan BPJS Kesehatan & Faskes Primer 2026](https://www.kaggle.com/datasets/luthfimuthathohirin/pelayanan-bpjs-kesehatan-faskes-primer-2026)  
Letakkan file `indonesia_bpjs_kesehatan_faskes_pelayanan_enriched_2026.csv` di folder root repositori ini sebelum menjalankan training.

## Struktur Repositori
- `train_uas.py` : Skrip training end-to-end (bebas data leakage, 3-Fold CV, evaluasi, simpan `.joblib`).
- `predict_baru.py` : Skrip inferensi untuk memprediksi data kunjungan baru menggunakan model tersimpan.
- `model_pipeline_bpjs.joblib` : Artefak preprocessing (`ColumnTransformer`) + model terbaik + `LabelEncoder`.
- `config.json` : Konfigurasi parameter dan `random_state` (`seed = 42`).
- `requirements.txt` : Daftar pustaka Python yang dibutuhkan.
- `Presentasi_UAS_PM_2413231027.pptx` : Slide presentasi UAS (5 slide, 5 menit).

## Cara Menjalankan
1. Instal dependensi: `pip install -r requirements.txt`
2. Jalankan training & evaluasi: `python train_uas.py`
3. Jalankan prediksi pada data baru: `python predict_baru.py`
