# dynamic_knn.py

# =========================================================================
# 1. IMPORT LIBRARY
# =========================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
# Impor Model Pembanding
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
# Impor SMOTE (Synthetic Minority Over-sampling Technique)
from imblearn.over_sampling import SMOTE 

import warnings
warnings.filterwarnings('ignore') 


# =========================================================================
# 2. FUNGSI PENCARIAN K OPTIMAL (DINAMIS) - INTI MODEL
# =========================================================================

def find_best_k(X_train, y_train, k_range=range(1, 61)):
    """
    Fungsi inti dari model Dinamis. Mencari nilai k optimal yang memberikan 
    akurasi tertinggi pada data pelatihan.
    """
    best_k = 1
    best_accuracy = 0

    print(f"Status: Mencari k optimal dalam rentang [1-{max(k_range)}]...")
    
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        y_pred_train = knn.predict(X_train)
        current_accuracy = accuracy_score(y_train, y_pred_train)
        
        if current_accuracy > best_accuracy:
            best_accuracy = current_accuracy
            best_k = k
            
    print(f"✅ k Optimal ditemukan: {best_k} (Akurasi Latih Maksimal: {best_accuracy:.4f})")
    return best_k


# =========================================================================
# 3. FUNGSI EVALUASI SEMUA MODEL (UNTUK PERBANDINGAN)
# =========================================================================

def evaluate_models(X_train, X_test, y_train, y_test, optimal_k):
    """
    Melatih dan mengevaluasi semua model pembanding, termasuk k-NN Dinamis.
    """
    
    # DAFTAR MODEL YANG AKAN DIBANDINGKAN
    models = {
        "k-NN Dinamis": KNeighborsClassifier(n_neighbors=optimal_k), 
        "k-NN Statis (k=7)": KNeighborsClassifier(n_neighbors=7), # Representasi k-NN konvensional
        "Logistic Regression (LR)": LogisticRegression(random_state=42, max_iter=1000),
        "Support Vector Machine (SVM)": SVC(random_state=42),
        "Random Forest (RF)": RandomForestClassifier(random_state=42),
        "Decision Tree (DT)": DecisionTreeClassifier(random_state=42),
        "Gradient Boosting (GB)": GradientBoostingClassifier(random_state=42),
        "Naïve Bayes (NB)": GaussianNB()
    }
    
    results = []
    print("\n--- Memulai Pelatihan Model Pembanding ---")
    
    for name, model in models.items():
        try:
            # Latih Model menggunakan data pelatihan yang sudah di-resample (jika SMOTE digunakan)
            model.fit(X_train, y_train)
            
            # Prediksi pada data uji (X_test)
            y_pred = model.predict(X_test)
            
            # Hitung Metrik
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            
            results.append({
                'Model': name,
                'Akurasi': f"{acc:.4f}",
                'Presisi': f"{report['weighted avg']['precision']:.4f}",
                'Recall': f"{report['weighted avg']['recall']:.4f}",
                'F1-score': f"{report['weighted avg']['f1-score']:.4f}"
            })
            print(f"  [Selesai] {name}: Akurasi {acc:.4f}")
            
        except Exception as e:
            print(f"  [ERROR] Gagal menjalankan {name}: {e}")

    # Tampilkan Hasil dalam bentuk Tabel
    results_df = pd.DataFrame(results).set_index('Model')
    
    print("\n=======================================================")
    print("  RINGKASAN HASIL PERBANDINGAN MODEL")
    print("=======================================================")
    print(results_df.sort_values(by='Akurasi', ascending=False))
    
    return results_df


# =========================================================================
# 4. FUNGSI UTAMA EKSEKUSI MODEL (END-TO-END DENGAN SMOTE)
# =========================================================================

def run_dynamic_knn(file_path, target_column, dataset_name):
    print(f"\n==================================================================")
    print(f"  Menganalisis Dataset: {dataset_name}")
    print(f"==================================================================")
    
    # 1. Memuat Dataset dan Pra-pemrosesan Awal
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"🛑 ERROR: File '{file_path}' tidak ditemukan.")
        return

    X = df.drop(columns=[target_column])
    y = df[target_column]

    for col in ['id', 'ID', 'Unnamed: 32', 'name']:
        if col in X.columns:
            X = X.drop(columns=[col])
            print(f"Status: Kolom tidak relevan '{col}' dihapus.")
            
    df_cleaned = pd.concat([X, y], axis=1).dropna()
    X = df_cleaned.drop(columns=[target_column])
    y = df_cleaned[target_column]
    print(f"Status: Data memiliki {len(df_cleaned)} baris (setelah menghapus nilai hilang).")

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # 3. Transformasi Yeo-Johnson
    pt = PowerTransformer(method='yeo-johnson')
    X_train_transformed = pt.fit_transform(X_train)
    X_test_transformed = pt.transform(X_test)
    print("Status: Transformasi Yeo-Johnson Selesai.")
    
    # ------------------------------------------------------------------
    # 📌 INTEGRASI SMOTE DI SINI (SETELAH TRANSFORMASI)
    # ------------------------------------------------------------------
    print("Status: Menerapkan SMOTE untuk menyeimbangkan kelas pelatihan...")
    smote = SMOTE(random_state=42)
    
    # Data yang digunakan untuk training adalah data yang sudah di-resample
    X_train_resampled, y_train_resampled = smote.fit_resample(
        X_train_transformed, 
        y_train
    )

    print(f"Status: Data pelatihan awal: {len(y_train)} baris.")
    print(f"Status: Data pelatihan setelah SMOTE: {len(y_train_resampled)} baris.")
    # ------------------------------------------------------------------
    
    # 4. Cari k Optimal secara Dinamis (Menggunakan Data Resampled)
    optimal_k = find_best_k(X_train_resampled, y_train_resampled)
    
    # 5. Latih dan Evaluasi SEMUA Model (Menggunakan Data Resampled) 🚀
    comparison_results = evaluate_models(
        X_train_resampled,      # Data train menggunakan hasil SMOTE
        X_test_transformed,     # Data test tetap original
        y_train_resampled,
        y_test, 
        optimal_k
    )
    
    print("\nProses Analisis Selesai.")


# =========================================================================
# 5. PANGGILAN EKSEKUSI UTAMA (MAIN EXECUTION)
# =========================================================================

if __name__ == "__main__":
    
    # Pastikan file_path dan target_column sesuai dengan diabetes.csv Anda
    run_dynamic_knn(
        file_path='diabetes.csv', 
        target_column='Outcome', 
        dataset_name='Diabetes PIMA Indian (dengan SMOTE)'
    )