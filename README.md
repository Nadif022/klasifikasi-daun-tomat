# Klasifikasi Penyakit Daun Tomat

Aplikasi Streamlit untuk mengenali 10 kondisi daun tomat dengan EfficientNet-B0.

## Menjalankan di komputer
1. Pasang Python 3.10 atau lebih baru.
2. Buka terminal di folder proyek ini, lalu (opsional) buat lingkungan virtual:
   `python -m venv venv` lalu aktifkan (`venv\Scripts\activate` di Windows, `source venv/bin/activate` di Mac/Linux).
3. Pasang kebutuhan: `pip install -r requirements.txt`
4. Jalankan: `streamlit run streamlit_app.py`
5. Browser terbuka otomatis di http://localhost:8501

## Mengunggah ke Streamlit Community Cloud
1. Unggah folder ini ke repositori GitHub (file `best_efficientnet_b0.pth` ukurannya sekitar 16 MB, masih diizinkan GitHub).
2. Masuk ke share.streamlit.io dengan akun GitHub, klik "Create app".
3. Pilih repositori, branch `main`, dan file utama `streamlit_app.py`, lalu klik "Deploy".

## Foto contoh (opsional)
Lihat `contoh/PETUNJUK.txt`.
