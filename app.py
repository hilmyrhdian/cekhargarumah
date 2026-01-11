import streamlit as st
import joblib
import numpy as np

# Load Model
try:
    model = joblib.load('model_harga_rumah.sav')
except:
    st.error("Model tidak ditemukan. Jalankan training.py dulu!")
    st.stop()

# --- TAMPILAN WEB ---
st.set_page_config(page_title="Prediksi Harga Rumah", page_icon="🏠")

st.title('🏠 Aplikasi Prediksi Harga Rumah')
st.markdown("Dataset: *Data Harga Rumah Jabodetabek (Kaggle)*")
st.write('---')

# Input User dibagi jadi 2 kolom
col1, col2 = st.columns(2)

with col1:
    lt = st.number_input('Luas Tanah (m²)', min_value=10, value=60)
    lb = st.number_input('Luas Bangunan (m²)', min_value=10, value=36)
    garasi = st.selectbox('Kapasitas Garasi (Mobil)', [0, 1, 2, 3, 4])

with col2:
    kt = st.number_input('Jumlah Kamar Tidur', min_value=1, value=2)
    km = st.number_input('Jumlah Kamar Mandi', min_value=1, value=1)

# Tombol Prediksi
if st.button('💰 Hitung Estimasi Harga', type='primary'):
    # Masukkan data sesuai urutan di training.py: [LT, LB, KT, KM, Garasi]
    input_data = np.array([[lt, lb, kt, km, garasi]])
    
    # Prediksi
    prediksi = model.predict(input_data)[0]
    
    # Tampilkan Hasil
    if prediksi < 0:
        st.warning("Spesifikasi input tidak wajar (Hasil negatif). Coba naikkan luas/jumlah kamar.")
    else:
        st.success(f"Estimasi Harga Pasar: **Rp {prediksi:,.0f}**")
        st.caption("*Catatan: Harga bisa bervariasi tergantung lokasi strategis (Fitur lokasi belum dimasukkan di versi simpel ini).*")