import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import joblib
import re

# --- 1. LOAD DATASET ---
print("Membaca data...")
try:
    df = pd.read_csv('datahargarumah.csv')
except FileNotFoundError:
    print("Error: File 'datahargarumah.csv' tidak ditemukan!")
    exit()

# --- 2. FUNGSI PEMBERSIH DATA (DATA CLEANING) ---
# Data kamu isinya teks (contoh: "Rp 2,3 Miliar"), kita harus ubah jadi angka murni.

def bersihkan_harga(text):
    if pd.isna(text): return 0
    text = str(text).lower()
    text = text.replace('rp', '').replace(' ', '').replace(',', '.')
    
    faktor = 1
    if 'miliar' in text:
        faktor = 1_000_000_000
        text = text.replace('miliar', '')
    elif 'juta' in text:
        faktor = 1_000_000
        text = text.replace('juta', '')
    
    try:
        return float(text) * faktor
    except:
        return 0

def bersihkan_luas(text):
    if pd.isna(text): return 0
    text = str(text).lower()
    # Hapus m2, m, koma jadi titik
    text = re.sub(r"[^0-9.]", "", text.replace(',', '.'))
    try:
        return float(text)
    except:
        return 0

# --- 3. TERAPKAN PEMBERSIHAN ---
print("Membersihkan data...")
df['Harga_Angka'] = df['Harga'].apply(bersihkan_harga)
df['LT_Angka'] = df['Luas Tanah'].apply(bersihkan_luas)
df['LB_Angka'] = df['Luas Bangunan'].apply(bersihkan_luas)
df['Garasi'] = df['Garasi'].fillna(0) # Kalau kosong dianggap 0

# Filter data aneh (Misal harga 0 atau Luas 0)
df_clean = df[(df['Harga_Angka'] > 0) & (df['LT_Angka'] > 0)].copy()

print(f"Data siap: {len(df_clean)} baris data valid.")

# --- 4. TENTUKAN FITUR (X) DAN TARGET (y) ---
# Kita pakai 5 Fitur utama
features = ['LT_Angka', 'LB_Angka', 'Kamar Tidur', 'Kamar Mandi', 'Garasi']
target = 'Harga_Angka'

X = df_clean[features]
y = df_clean[target]

# --- 5. TRAINING MODEL ---
print("Melatih model AI...")
model = LinearRegression()
model.fit(X, y)

# --- 6. SIMPAN MODEL ---
filename = 'model_harga_rumah.sav'
joblib.dump(model, filename)

print("="*30)
print(f"SUKSES! Model disimpan sebagai '{filename}'")
print("Sekarang jalankan file app.py")
print("="*30)