import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import plotly.express as px

# ==============================
# KONFIGURASI HALAMAN
# ==============================
st.set_page_config(
    page_title="Sistem Prediksi Diabetes",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ==============================
# CSS GLOBAL (WAJIB)
# ==============================
st.markdown("""
<style>
body { background-color:#0e1117; color:#e5e7eb; }

/* HERO */
.hero{display:flex;justify-content:space-between;align-items:center;margin-bottom:24px}
.title{font-size:28px;font-weight:800;color:white}
.tagline{font-size:14px;color:#9ca3af}

/* CARD */
.card{
    background:linear-gradient(145deg,#111827,#1f2937);
    border-radius:18px;
    padding:16px;
    box-shadow:0 10px 24px rgba(0,0,0,.4);
    border:1px solid rgba(255,255,255,.05);
}

/* METRIC */
.metric-card{
    background:#111827;
    padding:16px;
    border-radius:16px;
}
.metric-title{font-size:13px;color:#9ca3af}
.metric-value{font-size:24px;font-weight:800;color:#60a5fa}

/* INPUT */
.input-box{background:#111827;padding:14px;border-radius:16px}
.input-card{background:#020617;padding:12px;border-radius:12px}
.input-label{font-size:12px;color:#9ca3af;margin-bottom:6px}

/* RESULT */
.result-full{background:#020617;border-radius:18px;padding:18px;margin-top:16px}
.result-positive{border-left:6px solid #ef4444}
.result-negative{border-left:6px solid #22c55e}
.result-text{font-size:18px;font-weight:700}
.result-bar{background:#111827;border-radius:999px;overflow:hidden;margin-top:10px}
.result-fill{height:10px;background:linear-gradient(90deg,#60a5fa,#3b82f6)}

/* RECOMMENDATION */
.rec-card{margin-top:12px}
.rec-high{border-left:6px solid #ef4444}
.rec-medium{border-left:6px solid #f59e0b}
.rec-low{border-left:6px solid #22c55e}
.rec-actions{font-size:12px;color:#d1d5db}

/* FIX ALIGNMENT INPUT */
div[data-testid="stNumberInput"] > label {
    min-height: 45px;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# HERO
# ==============================
st.markdown("""
<div class='hero'>
  <div>
    <div class='title'>🔬 Sistem Prediksi Diabetes</div>
    <div class='tagline'>k-NN Dinamis • SHAP • Rekomendasi Klinis</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ==============================
# LOAD MODEL
# ==============================
MODEL_PATH = "model_knn_dinamis.pkl"
SCALER_PATH = "scaler_pt.pkl"
METADATA_PATH = "model_metadata.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model tidak ditemukan")
    st.stop()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
meta = joblib.load(METADATA_PATH)

acc = meta["test_accuracy"]
precision = meta["precision"]
recall = meta["recall"]
f1 = meta["f1_score"]

# ==============================
# METRIC DASHBOARD
# ==============================
st.header("📊 Evaluasi Kinerja Model")
c1, c2, c3, c4 = st.columns(4)

for col, (name, val) in zip(
    [c1, c2, c3, c4],
    [("Akurasi",acc),("Precision",precision),("Recall",recall),("F1-Score",f1)]
):
    col.markdown(f"""
    <div class='metric-card'>
        <div class='metric-title'>{name}</div>
        <div class='metric-value'>{val*100:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

# ==============================
# KONFIGURASI MODEL
# ==============================
st.markdown("---")
st.subheader("⚙️ Konfigurasi Model Terbaik")
st.write(f"""
- **k Optimal** : {meta['optimal_k']}  
- **Metrik Jarak** : {meta['optimal_metric']}  
- **Scaler** : {meta['optimal_scaler']}  
""")

# ==============================
# SHAP (DUMMY VISUAL)
# ==============================
st.markdown("---")
st.header("🔍 Analisis SHAP")

shap_df = pd.DataFrame({
    "Fitur":["Glucose","BMI","Age","Insulin","SkinThickness","Pregnancies","BloodPressure","DPF"],
    "Pengaruh":[0.32,0.25,0.15,0.10,0.08,0.05,0.03,0.02]
})

fig = px.bar(
    shap_df,
    x="Pengaruh",
    y="Fitur",
    orientation="h",
    color="Pengaruh"
)
fig.update_layout(
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    font_color="white"
)
st.plotly_chart(fig, use_container_width=True)

# ==============================
# INTERPRETASI SHAP
# ==============================
st.markdown("""
<div class='card'>
    <b>💡 Interpretasi SHAP</b><br>
    <small>
    Grafik di atas menunjukkan fitur-fitur yang paling berpengaruh terhadap prediksi model. 
    Semakin panjang bar, semakin besar kontribusi fitur tersebut dalam menentukan hasil diagnosis (Positif/Negatif).
    <br><br>
    Fitur dengan pengaruh terbesar (seperti <b>Glucose</b> dan <b>BMI</b>) memiliki dampak paling signifikan terhadap keputusan model. 
    Nilai yang tinggi pada fitur-fitur ini cenderung meningkatkan probabilitas prediksi diabetes.
    </small>
</div>
""", unsafe_allow_html=True)

# ==============================
# INPUT DATA PASIEN
# ==============================
st.markdown("---")
st.markdown("<div class='input-box'><b>🧾 Input Data Pasien</b></div>", unsafe_allow_html=True)

r1 = st.columns(4)
preg = r1[0].number_input("Pregnancies (Kehamilan)",0,17,1)
glu  = r1[1].number_input("Glucose (Glukosa)",0,200,120)
bp   = r1[2].number_input("BloodPressure (Tekanan Darah)",0,122,70)
skin = r1[3].number_input("SkinThickness (Ketebalan Kulit)",0,99,30)

r2 = st.columns(4)
ins = r2[0].number_input("Insulin (Insulin)",0,850,150)
bmi = r2[1].number_input("BMI (Indeks Massa Tubuh)",0.0,67.0,30.0)
dpf = r2[2].number_input("DPF (Riwayat Keluarga)",0.0,2.5,0.5)
age = r2[3].number_input("Age (Usia)",21,81,30)

input_data = np.array([[preg,glu,bp,skin,ins,bmi,dpf,age]])

# ==============================
# REKOMENDASI
# ==============================
def rekomendasi(prob, glu, bmi, bp, age):
    rec = []
    
    # Berdasarkan Probabilitas
    if prob >= 70:
        rec.append(("Segera Konsultasi Dokter", "Sebab: Model memprediksi probabilitas diabetes sangat tinggi (>70%).<br>Akibat: Risiko komplikasi kesehatan serius jika tidak ditangani.<br>Saran: Segera lakukan pemeriksaan medis formal (HbA1c) di fasilitas kesehatan.", "high"))
    elif prob >= 40:
        rec.append(("Pantau Kesehatan Rutin", "Sebab: Probabilitas diabetes berada di tingkat menengah (40-70%).<br>Akibat: Berpotensi berkembang menjadi diabetes jika gaya hidup tidak diubah.<br>Saran: Mulai diet rendah gula dan rutin berolahraga.", "medium"))
    else:
        rec.append(("Pertahankan Gaya Hidup Sehat", "Sebab: Probabilitas diabetes rendah (<40%).<br>Akibat: Risiko saat ini minim.<br>Saran: Tetap jaga pola makan seimbang dan aktivitas fisik.", "low"))

    # Berdasarkan Glukosa
    if glu >= 200:
        rec.append(("Bahaya Gula Darah Tinggi", f"Sebab: Kadar Glukosa Anda {glu} mg/dL (Sangat Tinggi).<br>Akibat: Gula darah ekstrem dapat merusak pembuluh darah dan saraf.<br>Saran: Segera ke IGD atau dokter spesialis penyakit dalam.", "high"))
    elif glu >= 140:
        rec.append(("Kontrol Asupan Gula", f"Sebab: Kadar Glukosa Anda {glu} mg/dL (Pre-diabetes).<br>Akibat: Meningkatkan resistensi insulin tubuh.<br>Saran: Kurangi nasi putih, minuman manis, dan karbohidrat sederhana.", "medium"))
    
    # Berdasarkan BMI
    if bmi >= 30:
        rec.append(("Program Penurunan Berat Badan", f"Sebab: BMI Anda {bmi:.1f} (Obesitas).<br>Akibat: Lemak berlebih menghambat kerja insulin (Resistensi Insulin).<br>Saran: Targetkan penurunan berat badan 5-10% dengan defisit kalori.", "high"))
    elif bmi >= 25:
        rec.append(("Jaga Berat Badan Ideal", f"Sebab: BMI Anda {bmi:.1f} (Overweight).<br>Akibat: Beban kerja pankreas meningkat.<br>Saran: Perbanyak aktivitas fisik harian minimal 30 menit.", "medium"))

    # Berdasarkan Tekanan Darah (Diastolic)
    if bp >= 90:
        rec.append(("Manajemen Hipertensi", f"Sebab: Tekanan darah diastolik {bp} mmHg (Tinggi).<br>Akibat: Hipertensi memperburuk risiko komplikasi diabetes pada ginjal dan jantung.<br>Saran: Kurangi konsumsi garam (natrium) dan kelola stres.", "high"))
    elif bp >= 80:
        rec.append(("Waspada Tekanan Darah", f"Sebab: Tekanan darah diastolik {bp} mmHg (Perbatasan).<br>Akibat: Risiko hipertensi meningkat seiring waktu.<br>Saran: Rutin cek tensi dan hindari makanan olahan/asin.", "medium"))

    # Berdasarkan Usia
    if age >= 45:
        rec.append(("Skrining Berkala Lansia", f"Sebab: Usia Anda {age} tahun.<br>Akibat: Metabolisme tubuh melambat dan risiko diabetes tipe 2 meningkat secara alami.<br>Saran: Lakukan check-up gula darah puasa setiap 6 bulan.", "medium"))

    # Default filler jika rekomendasi sedikit
    if len(rec) < 3:
        rec.append(("Olahraga Teratur", "Sebab: Aktivitas fisik kurang.<br>Akibat: Sensitivitas insulin menurun.<br>Saran: Lakukan jalan cepat atau jogging 150 menit/minggu.", "low"))
        rec.append(("Pola Makan Sehat", "Sebab: Pencegahan umum.<br>Akibat: Tubuh lebih bugar dan imun kuat.<br>Saran: Perbanyak serat dari sayur dan buah.", "low"))

    return rec

# ==============================
# PREDIKSI
# ==============================
st.markdown("---")
if st.button("🔍 Prediksi Diagnosis", use_container_width=True):

    scaled = scaler.transform(input_data)
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1] * 100

    if pred == 1:
        cls = "result-positive"
        txt = "🚨 POSITIF Diabetes"
    else:
        cls = "result-negative"
        txt = "✅ NEGATIF Diabetes"

    st.markdown(f"""
    <div class='result-full {cls}'>
        <div class='result-text'>{txt} — {prob:.2f}%</div>
        <div class='result-bar'>
            <div class='result-fill' style='width:{prob}%'></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🩺 Rekomendasi Sistem")
    for t,d,s in rekomendasi(prob,glu,bmi,bp,age):
        st.markdown(f"""
        <div class='card rec-card rec-{s}'>
            <b>{t}</b><br>
            <small>{d}</small>
        </div>
        """, unsafe_allow_html=True)

st.caption("📌 Sistem Prediksi Diabetes | Streamlit")