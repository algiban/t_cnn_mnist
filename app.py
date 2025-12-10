# ---------------------------------------------------------
# STREAMLIT — Prediksi Angka MNIST dari Kamera Langsung
# ---------------------------------------------------------
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
from PIL import Image

st.set_page_config(page_title="Deteksi Angka dari Kamera", layout="wide")
st.markdown("<h1 style='text-align:center;'>Deteksi Angka (0-9) Menggunakan Kamera</h1>", unsafe_allow_html=True)
st.write("Ambil foto angka tulisan tangan lalu model akan memprediksi angkanya.")

# -----------------------------
# 1. Muat model .h5
# -----------------------------
MODEL_PATH = "mnist_cnn_model.h5"

@st.cache_resource
def load_cnn():
    try:
        model = load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None

model = load_cnn()

if not model:
    st.stop()

# -----------------------------
# 2. Input Kamera
# -----------------------------
st.subheader("📸 Ambil Foto Angka")
img_file = st.camera_input("Arahkan kamera ke angka tulisan tangan, lalu ambil foto.")

# -----------------------------
# 3. Proses Prediksi
# -----------------------------
if img_file is not None:

    # convert ke array
    img = Image.open(img_file)
    img = np.array(img)

    # ubah ke grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # crop tengah agar fokus ke objek utama
    h, w = gray.shape
    crop_size = min(h, w)
    start_x = (w - crop_size) // 2
    start_y = (h - crop_size) // 2
    cropped = gray[start_y:start_y+crop_size, start_x:start_x+crop_size]

    # resize ke 28x28 (input MNIST)
    resized = cv2.resize(cropped, (28, 28), interpolation=cv2.INTER_AREA)

    # invert warna jika background putih & tulisan hitam (opsional)
    # karena model MNIST memakai background hitam + tulisan putih
    if np.mean(resized) > 127:
        resized = 255 - resized        

    # normalisasi
    img_input = resized.reshape(1, 28, 28, 1).astype("float32") / 255.0

    # prediksi
    pred = model.predict(img_input)
    angka = np.argmax(pred)
    confidence = np.max(pred) * 100

    # tampilkan hasil
    st.markdown("---")
    st.subheader("🔍 Hasil Prediksi")
    st.markdown(f"""
        <h2 style='text-align:center; color:#4CAF50;'>
            Model menebak: <b>{angka}</b>
        </h2>
        <p style='text-align:center;'>Tingkat keyakinan: {confidence:.2f}%</p>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1,1,1])
    with col2:
        st.image(resized, width=200, caption="Gambar 28x28 yang digunakan model")


else:
    st.info("Ambil foto terlebih dahulu.")
