import os
import pandas as pd
import streamlit as st
import torch, torch.nn as nn
from torchvision import models, transforms as T
from PIL import Image

st.set_page_config(page_title="Klasifikasi Penyakit Daun Tomat", page_icon="🍅", layout="wide")

# ============================ GAYA TAMPILAN ============================
st.markdown("""
<style>
div.block-container {padding-top: 1.5rem; max-width: 1100px;}
.hero {background: linear-gradient(135deg, #2e7d32 0%, #66bb6a 100%); padding: 28px 32px;
       border-radius: 18px; color: white; margin-bottom: 18px;}
.hero h1 {color: white; margin: 0 0 6px 0; font-size: 2rem; padding: 0;}
.hero p {margin: 0; opacity: 0.95; font-size: 1.02rem;}
.result-card {background: #ffffff; border: 1px solid #e0e6e0; border-radius: 14px; padding: 18px 22px;
              box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 14px;}
.result-card .kecil {color: #6b7a6b; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em;}
.result-card .besar {font-size: 1.9rem; font-weight: 700; margin: 2px 0;}
.result-card .yakin {color: #3d4a3d; font-size: 1rem;}
.bar-label {display: flex; justify-content: space-between; font-size: 0.92rem; margin-top: 8px; color: #243024;}
.bar-bg {background: #e8efe8; border-radius: 8px; height: 10px; overflow: hidden;}
.bar-fill {background: linear-gradient(90deg, #43a047, #81c784); height: 10px; border-radius: 8px;}
.catatan {color: #7a867a; font-size: 0.82rem; margin-top: 24px; text-align: center;}
</style>
""", unsafe_allow_html=True)

# ============================ DATA PENYAKIT ============================
INFO = {
    "healthy": {"nama": "Daun Sehat", "sehat": True,
        "ciri": "Warna hijau merata, tanpa bercak, bintik, atau perubahan bentuk daun.",
        "tindakan": "Lanjutkan perawatan rutin: penyiraman cukup, pemupukan seimbang, dan pemantauan berkala."},
    "bacterial_spot": {"nama": "Bercak Bakteri (Bacterial Spot)", "sehat": False,
        "ciri": "Bercak kecil gelap dan berair pada daun, sering dikelilingi warna kuning; bisa menyerang buah.",
        "tindakan": "Buang daun terinfeksi, hindari penyiraman dari atas, lakukan rotasi tanaman, gunakan benih sehat."},
    "early_blight": {"nama": "Hawar Daun Awal (Early Blight)", "sehat": False,
        "ciri": "Bercak cokelat dengan cincin konsentris seperti sasaran, biasanya mulai dari daun bagian bawah.",
        "tindakan": "Buang daun bawah yang terinfeksi, jaga jarak tanam agar sirkulasi udara baik, pertimbangkan fungisida."},
    "late_blight": {"nama": "Hawar Daun Akhir (Late Blight)", "sehat": False,
        "ciri": "Bercak basah abu-kehijauan yang cepat menjadi cokelat; saat lembap tampak lapisan putih di bawah daun.",
        "tindakan": "Menyebar cepat. Musnahkan tanaman terinfeksi, kurangi kelembapan, dan segera konsultasikan penyuluh pertanian."},
    "leaf_mold": {"nama": "Jamur Daun (Leaf Mold)", "sehat": False,
        "ciri": "Bercak kuning di sisi atas daun dan lapisan beludru zaitun di sisi bawah; muncul pada kelembapan tinggi.",
        "tindakan": "Perbaiki ventilasi, turunkan kelembapan, buang daun terinfeksi."},
    "septoria_spot": {"nama": "Bercak Septoria (Septoria Leaf Spot)", "sehat": False,
        "ciri": "Bercak bulat kecil dengan pusat keabu-abuan dan tepi gelap, umumnya pada daun bawah.",
        "tindakan": "Buang daun terinfeksi, hindari percikan air ke daun, lakukan rotasi tanaman."},
    "spotted_spider_mites": {"nama": "Tungau Laba-laba (Spider Mites)", "sehat": False,
        "ciri": "Bintik-bintik kuning halus pada daun, jaring tipis, daun mengering. Ini serangan hama, bukan jamur.",
        "tindakan": "Semprot air pada bagian bawah daun, jaga kelembapan, gunakan sabun insektisida atau akarisida bila perlu."},
    "target_spot": {"nama": "Bercak Target (Target Spot)", "sehat": False,
        "ciri": "Bercak cokelat berbentuk cincin konsentris pada daun, kadang juga pada batang dan buah.",
        "tindakan": "Buang bagian terinfeksi, perbaiki sirkulasi udara, pertimbangkan fungisida sesuai anjuran."},
    "mosaic_virus": {"nama": "Virus Mosaik (Mosaic Virus)", "sehat": False,
        "ciri": "Pola mosaik hijau muda dan tua, daun keriput atau berubah bentuk.",
        "tindakan": "Tidak ada obatnya. Cabut tanaman terinfeksi, cuci tangan dan alat, gunakan benih bebas virus."},
    "yellow_leaf_curl": {"nama": "Virus Keriting Kuning (Yellow Leaf Curl)", "sehat": False,
        "ciri": "Daun menguning dan menggulung ke atas, tanaman kerdil; ditularkan oleh kutu kebul.",
        "tindakan": "Kendalikan kutu kebul, cabut tanaman terinfeksi, gunakan varietas tahan."},
}

# Hasil evaluasi pada data uji (100 gambar), dari Step 5 notebook
HASIL_TEST = pd.DataFrame([
    ["bacterial_spot", 0.8889, 0.8000, 0.8421, 10], ["early_blight", 1.0000, 0.9286, 0.9630, 14],
    ["healthy", 1.0000, 1.0000, 1.0000, 13], ["late_blight", 0.5714, 1.0000, 0.7273, 4],
    ["leaf_mold", 1.0000, 1.0000, 1.0000, 12], ["mosaic_virus", 1.0000, 1.0000, 1.0000, 9],
    ["septoria_spot", 1.0000, 0.8750, 0.9333, 8], ["spotted_spider_mites", 1.0000, 1.0000, 1.0000, 10],
    ["target_spot", 1.0000, 1.0000, 1.0000, 9], ["yellow_leaf_curl", 1.0000, 1.0000, 1.0000, 11],
], columns=["Kelas", "Precision", "Recall", "F1-Score", "Jumlah data"])


# ============================ MODEL ============================
@st.cache_resource
def load_model():
    ckpt = torch.load("best_efficientnet_b0.pth", map_location="cpu")
    classes = ckpt["classes"]
    model = models.efficientnet_b0()
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, len(classes)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tf = T.Compose([T.Resize((ckpt["img_size"], ckpt["img_size"])), T.ToTensor(),
                    T.Normalize(ckpt["mean"], ckpt["std"])])
    return model, classes, tf


model, classes, tf = load_model()


def info_kelas(k):
    return INFO.get(k, {"nama": k.replace("_", " ").title(), "sehat": False, "ciri": "-", "tindakan": "-"})


# ============================ SIDEBAR ============================
with st.sidebar:
    st.markdown("## 🍅 Tentang Aplikasi")
    st.write("Mengenali 10 kondisi daun tomat dari foto menggunakan **EfficientNet-B0**.")
    st.markdown("### 📸 Tips foto yang baik")
    st.markdown("- Daun terlihat jelas dan memenuhi sebagian besar frame\n"
                "- Cahaya cukup, tidak terlalu gelap atau silau\n"
                "- Fokus tajam, tidak buram\n"
                "- Satu daun utama per foto")
    st.markdown("### 🌿 Kelas yang dikenali")
    for k in classes:
        st.markdown(f"- {info_kelas(k)['nama']}")

# ============================ HEADER ============================
st.markdown("""
<div class="hero">
  <h1>🍅 Klasifikasi Penyakit Daun Tomat</h1>
  <p>Unggah foto daun tomat dan dapatkan prediksi penyakitnya beserta saran penanganan awal.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Klasifikasi", "📊 Performa Model", "📖 Panduan Penyakit"])

# ============================ TAB 1: KLASIFIKASI ============================
with tab1:
    sumber = st.radio("Sumber foto", ["📁 Unggah file", "📷 Kamera"], horizontal=True)
    if sumber.startswith("📁"):
        berkas = st.file_uploader("Pilih foto daun tomat (JPG/PNG)", type=["jpg", "jpeg", "png"])
    else:
        berkas = st.camera_input("Ambil foto daun")

    if berkas is None:
        st.info("Belum ada foto. Unggah foto daun tomat untuk memulai klasifikasi.")
    else:
        img = Image.open(berkas).convert("RGB")
        with st.spinner("Menganalisis gambar..."):
            with torch.no_grad():
                prob = torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0]
            top = torch.topk(prob, k=min(5, len(classes)))

        idx, val = top.indices.tolist(), top.values.tolist()
        info = info_kelas(classes[idx[0]])
        skor = val[0]
        warna = "#2e7d32" if info["sehat"] else "#e65100"

        kiri, kanan = st.columns([1, 1.2], gap="large")
        with kiri:
            st.image(img, caption="Foto yang dianalisis", width="stretch")
        with kanan:
            st.markdown(f"""
            <div class="result-card" style="border-left: 8px solid {warna};">
              <div class="kecil">Hasil prediksi</div>
              <div class="besar" style="color:{warna};">{info['nama']}</div>
              <div class="yakin">Tingkat keyakinan: <b>{skor:.1%}</b></div>
            </div>""", unsafe_allow_html=True)

            if skor < 0.70:
                st.warning("Keyakinan model di bawah 70%, jadi hasil ini belum pasti. "
                           "Coba foto ulang dengan cahaya lebih baik, atau konsultasikan ke ahli.")

            st.markdown("**Lima kemungkinan teratas**")
            baris = ""
            for i, p in zip(idx, val):
                baris += (f'<div class="bar-label"><span>{info_kelas(classes[i])["nama"]}</span>'
                          f'<span>{p:.1%}</span></div>'
                          f'<div class="bar-bg"><div class="bar-fill" style="width:{p * 100:.1f}%"></div></div>')
            st.markdown(baris, unsafe_allow_html=True)

        st.markdown("### Penjelasan & saran penanganan")
        c1, c2 = st.columns(2, gap="large")
        c1.markdown(f"**Ciri-ciri**\n\n{info['ciri']}")
        c2.markdown(f"**Saran penanganan awal**\n\n{info['tindakan']}")

# ============================ TAB 2: PERFORMA ============================
with tab2:
    st.markdown("#### Hasil pada data uji (100 gambar)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", "96,0%")
    m2.metric("Precision (macro)", "0,9460")
    m3.metric("Recall (macro)", "0,9604")
    m4.metric("F1-Score (macro)", "0,9466")

    st.markdown("#### Hasil per kelas")
    st.dataframe(HASIL_TEST, hide_index=True, width="stretch")
    st.caption("Kelas late_blight hanya memiliki 4 sampel pada data uji, sehingga nilainya sangat sensitif "
               "terhadap satu kesalahan prediksi.")

    st.markdown("#### Detail pelatihan")
    st.markdown("- Model: EfficientNet-B0 (transfer learning dari ImageNet)\n"
                "- Pelatihan: 100 epoch, optimizer AdamW, input 224×224\n"
                "- Data: 701 latih, 198 validasi, 100 uji (10 kelas)")

    for berkas_gambar, judul in [("cm_test.png", "Confusion Matrix (data uji)"),
                                 ("training_curve.png", "Kurva pelatihan")]:
        if os.path.exists(berkas_gambar):
            st.image(berkas_gambar, caption=judul, width="stretch")

# ============================ TAB 3: PANDUAN ============================
with tab3:
    st.markdown("Ringkasan ciri dan penanganan awal tiap kondisi. Ini panduan umum, bukan pengganti diagnosis ahli.")
    for k in classes:
        d = info_kelas(k)
        with st.expander(("✅ " if d["sehat"] else "🦠 ") + d["nama"]):
            st.markdown(f"**Ciri-ciri:** {d['ciri']}")
            st.markdown(f"**Penanganan awal:** {d['tindakan']}")

st.markdown('<div class="catatan">Aplikasi untuk keperluan pembelajaran. Hasil prediksi bukan pengganti '
            'diagnosis penyuluh atau ahli pertanian.</div>', unsafe_allow_html=True)
