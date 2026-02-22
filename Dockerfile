# Gunakan base image Python yang ringan
FROM python:3.9-slim

# Set direktori kerja di dalam container
WORKDIR /app

# Instal dependensi sistem yang dibutuhkan OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Salin file requirements dulu untuk efisiensi cache Docker
COPY requirements.txt .

# Instal library Python
RUN pip install --no-cache-dir -r requirements.txt

# Salin semua file proyek (app.py, model .h5, model .pkl) ke dalam container
COPY . .

# Ekspos port yang digunakan Streamlit (default 8501)
EXPOSE 8501

# Jalankan aplikasi Streamlit saat container dimulai
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]