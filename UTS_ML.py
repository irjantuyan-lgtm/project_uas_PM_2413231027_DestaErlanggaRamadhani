import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ==============================================================================
# 1. LOAD DATA (DENGAN PENANGANAN ERROR BARIS)
# ==============================================================================
# on_bad_lines='skip' digunakan untuk melewati baris yang formatnya rusak/berantakan
df = pd.read_csv("indonesia_bpjs_kesehatan_faskes_pelayanan_enriched_2026.csv", on_bad_lines='skip')
awal_baris = len(df)

# ==============================================================================
# 2. PREPROCESSING: PEMBERSIHAN & DROP KOLOM
# ==============================================================================
# Menghapus duplikat
df_bersih = df.drop_duplicates()
duplikat_dihapus = awal_baris - len(df_bersih)

# Menghapus kolom teks bebas yang tidak bisa diproses Decision Tree
kolom_buang = ['kunjungan_id', 'teks_evaluasi_pasien', 'penalaran_klinis_pelayanan_cot', 'timestamp_pelayanan']
df_bersih = df_bersih.drop(columns=kolom_buang)

# ==============================================================================
# 3. SPLIT FITUR (X) DAN TARGET (y)
# ==============================================================================
target_col = 'kategori_kualitas_pengalaman_pasien'
X = df_bersih.drop(columns=[target_col])
y = df_bersih[target_col]

# ==============================================================================
# 4. ENCODING
# ==============================================================================
le = LabelEncoder()
y_encoded = le.fit_transform(y)
X_encoded = pd.get_dummies(X, drop_first=True)

# ==============================================================================
# 5. PEMISAHAN DATA (SPLIT 80:20)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y_encoded, test_size=0.2, random_state=42)

# ==============================================================================
# 6. SCALING (NORMALISASI)
# ==============================================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Menggabungkan kembali 5 data pertama untuk ditampilkan di terminal
X_train_df = pd.DataFrame(X_train_scaled, columns=X_encoded.columns)
X_train_df['Target'] = y_train


# ==============================================================================
# 7. CETAK HASIL KE TERMINAL (GAYA PROFESIONAL)
# ==============================================================================
import pandas as pd # Pastikan pandas sudah di-import di atas

# 1. Melebarkan batas tampilan terminal agar tabel tidak terpotong ke bawah
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("\n=== HASIL PREPROCESSING UNTUK UTS ===")
print(f"Baris duplikat/error yang dihapus: {duplikat_dihapus}")
print(f"Baris setelah penghapusan duplikat: {len(df_bersih)}")
print(f"Fitur setelah encoding: {X_train_scaled.shape[1]}")
print(f"Split: {X_train_scaled.shape[0]} baris latih, {X_test_scaled.shape[0]} baris uji")

print("\nDistribusi target (latih):")
target_counts = pd.Series(y_train).value_counts()
for val, count in target_counts.items():
    print(f"{val}    {count}")
print("Name: count, dtype: int64")

print("\nDistribusi target data uji:")
target_test_counts = pd.Series(y_test).value_counts()
for val, count in target_test_counts.items():
    print(f"{val}    {count}")
print("Name: count, dtype: int64")

print("\n5 contoh data latih sesudah preprocessing:")

# 2. Menyiapkan DataFrame khusus untuk dicetak agar rapi
# Kita ambil 4 kolom pertama + Target
kolom_tampil = list(X_train_df.columns[:4]) + ['Target']
df_cetak = X_train_df[kolom_tampil].head(5).round(3)

# 3. Menyingkat nama kolom agar tidak kepanjangan di layar
df_cetak = df_cetak.rename(columns={
    'durasi_tunggu_pelayanan_menit': 'Tunggu(M)',
    'durasi_pemeriksaan_dokter_menit': 'Periksa(M)',
    'biaya_tambahan_out_of_pocket_idr': 'Biaya(IDR)',
    'usia_pasien': 'Usia'
})

print(df_cetak.to_string(index=True))
print("\n")