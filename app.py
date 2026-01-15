import os
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify

# 1. Inisialisasi Flask dengan jalur statis eksplisit
# Ini memastikan Flask tahu di mana mencari folder static/ jika Anda mengembalikannya
app = Flask(__name__, static_folder='static', static_url_path='/static') 

# 2. Muat Model dan Scaler
MODEL_PATH = 'model_knn_dinamis.pkl'
SCALER_PATH = 'scaler_pt.pkl'

try:
    # Memuat model k-NN Dinamis (Pastikan nama file model dan scaler benar)
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Model k-NN Dinamis dan Scaler berhasil dimuat.")
except FileNotFoundError:
    print(f"ERROR: File model atau scaler tidak ditemukan di path: {MODEL_PATH} atau {SCALER_PATH}")
    # Jika gagal memuat, prediksi akan ditangani di fungsi predict
except Exception as e:
    print(f"ERROR: Gagal memuat model atau scaler: {e}")

# Definisikan urutan fitur yang digunakan model (PENTING!)
FEATURE_ORDER = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
]


@app.route('/')
def home():
    """Rute utama untuk menampilkan halaman input (index.html)."""
    # Pastikan index.html ada di dalam folder 'templates'
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Rute untuk menerima data input dan menjalankan prediksi."""
    # Pastikan model sudah berhasil dimuat sebelum mencoba memprediksi
    if 'model' not in globals() or 'scaler' not in globals():
        return render_template('index.html', 
                               error="Model atau Scaler gagal dimuat. Cek terminal Anda untuk detail error.")
    
    try:
        # 1. Ambil data dari formulir
        data = request.form.to_dict()
        input_data = {}
        for key in FEATURE_ORDER:
            # Mengubah input string menjadi float/int
            input_data[key] = float(data.get(key, 0)) # Gunakan .get() untuk keamanan

        # Konversi ke array NumPy sesuai urutan FEATURES_ORDER
        input_array = np.array([input_data[feature] for feature in FEATURE_ORDER]).reshape(1, -1)

        # 2. Transformasi Data menggunakan scaler yang sudah dimuat
        input_scaled = scaler.transform(input_array)

        # 3. Prediksi
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        # Format output
        output_text = 'POSITIF Diabetes' if prediction == 1 else 'NEGATIF Diabetes'
        # Probabilitas positif adalah indeks 1
        prob_output = f"{prediction_proba[1] * 100:.2f}%"

        # 4. Render hasil prediksi (ini akan memicu tampilan hasil dan grafik di index.html)
        return render_template(
            'index.html',
            prediction_text=f'Hasil Prediksi k-NN Dinamis: {output_text}',
            prob_output=prob_output,
            input_data=input_data # Mengirim kembali data input untuk mengisi formulir
        )

    except Exception as e:
        # Menangani error prediksi (misalnya, input data non-numerik)
        error_message = f"Terjadi kesalahan saat memproses prediksi. Pastikan input Anda numerik. Error: {e}"
        print(f"Prediksi Error: {e}")
        return render_template('index.html', error=error_message)


if __name__ == '__main__':
    # Pastikan server berjalan
    app.run(debug=True)