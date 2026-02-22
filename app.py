import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
import joblib
from PIL import Image

# 1. Konfigurasi Halaman
st.set_page_config(page_title="Digital Art Detector", layout="centered")

# 2. Fungsi Load Model (Gunakan st.cache agar tidak load berulang kali)
@st.cache_resource
def load_models():
    # Ganti dengan path model Anda yang sebenarnya
    cnn = tf.keras.models.load_model('models/model_art_detector_cnn.h5')
    svm = joblib.load('models/model_art_detector_svm.pkl')
    rf = joblib.load('models/model_art_detector_rf.pkl')
    return cnn, svm, rf

# 3. Fungsi Pra-pemrosesan Gambar
def preprocess_image(image, target_size=(128, 128)):
    # Ubah PIL image ke array
    img = np.array(image.convert('RGB'))
    # Resize menggunakan OpenCV
    img = cv2.resize(img, target_size)
    # Normalisasi
    img = img.astype('float32') / 255.0
    # Tambahkan dimensi batch (1, 128, 128, 3)
    img_expanded = np.expand_dims(img, axis=0)
    return img_expanded, img.flatten().reshape(1, -1)

# --- UI Interface ---
st.title("🎨 Digital Art Detector")
st.write("Unggah gambar karya seni untuk mendeteksi apakah itu buatan Manusia atau AI.")

try:
    cnn_model, svm_model, rf_model = load_models()
    st.success("Model berhasil dimuat!")
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan file .h5 dan .pkl ada di folder yang sama. Error: {e}")
    st.stop()

# Upload File
uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

# ... (kode load model dan preprocessing di atas tetap sama) ...

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Gambar yang diunggah', use_column_width=True)
    
    st.write("---")
    
    # Preprocessing
    cnn_input, ml_input = preprocess_image(image)
    
    if st.button('Mulai Deteksi'):
        # 1. Jalankan Prediksi dari masing-masing model
        pred_cnn = cnn_model.predict(cnn_input)[0][0]  # Nilai probabilitas (0.0 - 1.0)
        pred_svm = svm_model.predict(ml_input)[0]      # Nilai biner (0 atau 1)
        pred_rf = rf_model.predict(ml_input)[0]              # Nilai biner (0 atau 1)

        # 2. Logika Ensemble (Pembobotan)
        # Kita beri bobot 70% untuk CNN karena biasanya lebih akurat untuk gambar
        # dan 30% untuk SVM sebagai pembanding
        final_score = (0.7 * pred_cnn) + (0.3 * float(pred_svm))
        
        # 3. Penentuan Label Akhir
        if final_score > 0.5:
            final_label = "AI Art"
            confidence = final_score
        else:
            final_label = "Human Digital Art"
            confidence = 1 - final_score

        # 4. Tampilkan Hasil Utama ke User
        st.subheader(f"Hasil Prediksi: **{final_label}**")
        st.write(f"Tingkat Keyakinan (Confidence): **{confidence*100:.2f}%**")
        
        # Memberikan Progress Bar visual
        st.progress(float(confidence))

        # 5. Detail Analisis (Opsional, untuk transparansi)
        with st.expander("Lihat Detail Analisis Per Model"):
            col1, col2, col3 = st.columns(3)
            col1.write(f"CNN Score: {pred_cnn:.4f}")
            col2.write(f"SVM Label: {'AI' if pred_svm == 1 else 'Human'}")
            col3.write(f"Random Forest Label: {'AI' if pred_rf == 1 else 'Human'}")
            