import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc

with open("config.json", "r") as f:
    cfg = json.load(f)

# 1. Muat model tersimpan & dataset sesuai config.json
artifact = joblib.load(cfg["model_output"])
gb_pipe = artifact["pipeline"]
dt_pipe = artifact["baseline_pipeline"]
le = artifact["label_encoder"]
feature_cols = artifact["feature_columns"]
seed = cfg["seed"]

df = pd.read_csv(cfg["dataset_file"], on_bad_lines="skip", low_memory=False)
df = df.drop_duplicates().dropna(subset=[cfg["target_col"]]).copy()
df = df.drop(columns=[c for c in cfg["drop_cols"] if c in df.columns])

for col in cfg["numeric_fix_cols"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

X = df[feature_cols]
y_enc = le.transform(df[cfg["target_col"]])

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=cfg["test_size"], random_state=seed, stratify=y_enc
)

y_pred_dt = dt_pipe.predict(X_test)
y_prob_dt = dt_pipe.predict_proba(X_test)
y_pred_gb = gb_pipe.predict(X_test)
y_prob_gb = gb_pipe.predict_proba(X_test)

# 2. Grafik 1: Distribusi fitur utama data latih
fitur_utama = [
    ("durasi_tunggu_pelayanan_menit", "Durasi Tunggu (Menit)"),
    ("durasi_pemeriksaan_dokter_menit", "Durasi Periksa (Menit)"),
    ("biaya_tambahan_out_of_pocket_idr", "Biaya Out-of-Pocket (IDR)"),
    ("usia_pasien", "Usia Pasien (Tahun)"),
    ("skor_kemudahan_administrasi", "Skor Kemudahan Admin"),
    ("rating_kepuasan_keseluruhan", "Rating Kepuasan"),
]

fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.2), dpi=180)
for ax, (col, title) in zip(axes.flatten(), fitur_utama):
    vals = X_train[col].fillna(X_train[col].median())
    ax.hist(vals, bins=15, color="#87CEEB", edgecolor="#1E293B", linewidth=0.7)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.grid(True, alpha=0.35)
plt.suptitle("Distribusi Fitur Utama Data Latih Setelah Imputasi Median (Anti-Leakage)", fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("data_distribution_train.png", dpi=180)

# 3. Grafik 2 & 3: Confusion Matrix masing-masing model
label_map = {
    "Baik": "Baik",
    "Buruk / Kritis": "Buruk/\nKritis",
    "Kurang Memuaskan": "Kurang\nMemuaskan",
    "Sangat Baik": "Sangat\nBaik",
}
short_lbl = [label_map.get(c, c) for c in le.classes_]

def simpan_cm(y_true, y_pred, judul, nama_file):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=180)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=short_lbl, yticklabels=short_lbl, ax=ax
    )
    ax.set_title(judul, fontsize=10, fontweight="bold")
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Data Aktual")
    plt.tight_layout()
    plt.savefig(nama_file, dpi=180)

simpan_cm(
    y_test, y_pred_dt,
    f"Confusion Matrix - DecisionTree_Baseline\nAkurasi: {accuracy_score(y_test, y_pred_dt)*100:.2f}%",
    "confusion_matrix_dt.png"
)
simpan_cm(
    y_test, y_pred_gb,
    f"Confusion Matrix - GradientBoosting_Ensemble\nAkurasi: {accuracy_score(y_test, y_pred_gb)*100:.2f}%",
    "confusion_matrix_gb.png"
)

# 4. Grafik 4: Perbandingan Kurva ROC-AUC (Macro-Average OvR)
n_classes = len(le.classes_)
y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

def hitung_macro_roc(y_bin, y_prob):
    fpr_d, tpr_d = {}, {}
    for i in range(n_classes):
        fpr_d[i], tpr_d[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
    all_fpr = np.unique(np.concatenate([fpr_d[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr_d[i], tpr_d[i])
    mean_tpr /= n_classes
    return all_fpr, mean_tpr, auc(all_fpr, mean_tpr)

fpr_dt, tpr_dt, auc_dt = hitung_macro_roc(y_test_bin, y_prob_dt)
fpr_gb, tpr_gb, auc_gb = hitung_macro_roc(y_test_bin, y_prob_gb)

fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=180)
ax.plot(fpr_dt, tpr_dt, lw=2, label=f"DecisionTree_Baseline (Macro AUC = {auc_dt:.4f})")
ax.plot(fpr_gb, tpr_gb, lw=2, label=f"GradientBoosting_Ensemble (Macro AUC = {auc_gb:.4f})")
ax.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Guess")
ax.set_title("Perbandingan ROC-AUC Curve (Macro-Average OvR)", fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right", fontsize=8)
ax.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig("roc_curve_comparison.png", dpi=180)

print("Selesai! 4 file grafik .png tersimpan di folder ini.")
plt.show()