import joblib
import pandas as pd

artifact = joblib.load("model_pipeline_bpjs.joblib")
pipeline = artifact["pipeline"]
le = artifact["label_encoder"]

df_sample = pd.read_csv("indonesia_bpjs_kesehatan_faskes_pelayanan_enriched_2026.csv", on_bad_lines="skip", nrows=5)
X_baru = df_sample[artifact["feature_columns"]].copy()
for col in ["panjang_karakter_evaluasi", "jumlah_kata_evaluasi"]:
    if col in X_baru.columns:
        X_baru[col] = pd.to_numeric(X_baru[col], errors="coerce")

pred_idx = pipeline.predict(X_baru)
pred_prob = pipeline.predict_proba(X_baru).max(axis=1)
pred_label = le.inverse_transform(pred_idx)

for i, (lbl, prob) in enumerate(zip(pred_label, pred_prob), 1):
    print(f"Pasien Baru #{i} -> Prediksi: {lbl} (Keyakinan: {prob:.2%})")
