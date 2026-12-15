import base64
import glob
import hashlib
import io
import os
from datetime import datetime

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T

st.set_page_config(page_title="Klasifikasi Penyakit Daun Tomat", page_icon="🍅", layout="wide")

# ============================ DATA KONDISI DAUN ============================
# kat: kategori penyebab, bahaya: tingkat kewaspadaan umum (panduan kasar, bukan diagnosis)
INFO = {
    "healthy": {"nama": "Daun Sehat", "kat": "Sehat", "bahaya": "Aman",
        "ciri": "Warna hijau merata, tanpa bercak, bintik, atau perubahan bentuk daun.",
        "langkah": ["Lanjutkan penyiraman yang cukup.", "Beri pemupukan seimbang.",
                    "Pantau kondisi daun secara berkala."]},
    "bacterial_spot": {"nama": "Bercak Bakteri", "kat": "Bakteri", "bahaya": "Sedang",
        "ciri": "Bercak kecil gelap dan berair pada daun, sering dikelilingi warna kuning; bisa menyerang buah.",
        "langkah": ["Buang daun yang terinfeksi.", "Hindari penyiraman dari atas.",
                    "Lakukan rotasi tanaman.", "Gunakan benih sehat."]},
    "early_blight": {"nama": "Hawar Daun Awal", "kat": "Jamur", "bahaya": "Sedang",
        "ciri": "Bercak cokelat dengan cincin konsentris seperti sasaran, biasanya mulai dari daun bagian bawah.",
        "langkah": ["Buang daun bawah yang terinfeksi.", "Jaga jarak tanam agar sirkulasi udara baik.",
                    "Pertimbangkan penggunaan fungisida."]},
    "late_blight": {"nama": "Hawar Daun Akhir", "kat": "Jamur", "bahaya": "Tinggi",
        "ciri": "Bercak basah abu-kehijauan yang cepat menjadi cokelat; saat lembap tampak lapisan putih di bawah daun.",
        "langkah": ["Musnahkan tanaman terinfeksi, karena penyakit ini menyebar cepat.",
                    "Kurangi kelembapan di sekitar tanaman.",
                    "Segera konsultasikan ke penyuluh pertanian."]},
    "leaf_mold": {"nama": "Jamur Daun", "kat": "Jamur", "bahaya": "Sedang",
        "ciri": "Bercak kuning di sisi atas daun dan lapisan beludru zaitun di sisi bawah; muncul pada kelembapan tinggi.",
        "langkah": ["Perbaiki ventilasi.", "Turunkan kelembapan.", "Buang daun yang terinfeksi."]},
    "septoria_spot": {"nama": "Bercak Septoria", "kat": "Jamur", "bahaya": "Sedang",
        "ciri": "Bercak bulat kecil dengan pusat keabu-abuan dan tepi gelap, umumnya pada daun bawah.",
        "langkah": ["Buang daun yang terinfeksi.", "Hindari percikan air ke daun.",
                    "Lakukan rotasi tanaman."]},
    "spotted_spider_mites": {"nama": "Tungau Laba-laba", "kat": "Hama", "bahaya": "Sedang",
        "ciri": "Bintik-bintik kuning halus pada daun, jaring tipis, daun mengering. Ini serangan hama, bukan jamur.",
        "langkah": ["Semprot air pada bagian bawah daun.", "Jaga kelembapan.",
                    "Gunakan sabun insektisida atau akarisida bila perlu."]},
    "target_spot": {"nama": "Bercak Target", "kat": "Jamur", "bahaya": "Sedang",
        "ciri": "Bercak cokelat berbentuk cincin konsentris pada daun, kadang juga pada batang dan buah.",
        "langkah": ["Buang bagian yang terinfeksi.", "Perbaiki sirkulasi udara.",
                    "Pertimbangkan fungisida sesuai anjuran."]},
    "mosaic_virus": {"nama": "Virus Mosaik", "kat": "Virus", "bahaya": "Tinggi",
        "ciri": "Pola mosaik hijau muda dan tua, daun keriput atau berubah bentuk.",
        "langkah": ["Cabut tanaman terinfeksi, karena tidak ada obatnya.",
                    "Cuci tangan dan alat setelah menyentuh tanaman sakit.",
                    "Gunakan benih bebas virus."]},
    "yellow_leaf_curl": {"nama": "Virus Keriting Kuning", "kat": "Virus", "bahaya": "Tinggi",
        "ciri": "Daun menguning dan menggulung ke atas, tanaman kerdil; ditularkan oleh kutu kebul.",
        "langkah": ["Kendalikan kutu kebul.", "Cabut tanaman terinfeksi.", "Gunakan varietas tahan."]},
}

KAT = {  # warna & ikon per kategori
    "Sehat": ("#2e7d46", "🌿"), "Jamur": ("#a8691c", "🍄"), "Bakteri": ("#c2412d", "🦠"),
    "Virus": ("#7448a8", "🧬"), "Hama": ("#16768a", "🐛"),
}
BAHAYA_WARNA = {"Aman": "#2e7d46", "Sedang": "#b7791f", "Tinggi": "#c2412d"}

# Hasil evaluasi pada data uji (100 gambar), dari Step 5 notebook
HASIL_TEST = pd.DataFrame([
    ["bacterial_spot", 0.8889, 0.8000, 0.8421, 10], ["early_blight", 1.0000, 0.9286, 0.9630, 14],
    ["healthy", 1.0000, 1.0000, 1.0000, 13], ["late_blight", 0.5714, 1.0000, 0.7273, 4],
    ["leaf_mold", 1.0000, 1.0000, 1.0000, 12], ["mosaic_virus", 1.0000, 1.0000, 1.0000, 9],
    ["septoria_spot", 1.0000, 0.8750, 0.9333, 8], ["spotted_spider_mites", 1.0000, 1.0000, 1.0000, 10],
    ["target_spot", 1.0000, 1.0000, 1.0000, 9], ["yellow_leaf_curl", 1.0000, 1.0000, 1.0000, 11],
], columns=["Kelas", "Precision", "Recall", "F1-Score", "Jumlah data"])


def info_kelas(k):
    return INFO.get(k, {"nama": k.replace("_", " ").title(), "kat": "Jamur", "bahaya": "Sedang",
                        "ciri": "-", "langkah": ["-"]})


HASIL_TEST.insert(0, "Kondisi", HASIL_TEST["Kelas"].map(lambda k: info_kelas(k)["nama"]))

# ============================ LOGO ============================
_LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">'
    '<circle cx="48" cy="54" r="34" fill="#d4422f"/>'
    '<ellipse cx="36" cy="42" rx="9" ry="5" fill="#fff" opacity=".28" transform="rotate(-35 36 42)"/>'
    '<path d="M48 22 C40 14 28 16 22 22 C32 22 38 26 42 30 C30 30 24 36 24 36 C34 34 42 34 48 38 '
    'C54 34 62 34 72 36 C72 36 66 30 54 30 C58 26 64 22 74 22 C68 16 56 14 48 22Z" fill="#2e7d46"/>'
    '<path d="M48 22 C48 14 52 8 58 6" stroke="#2e7d46" stroke-width="5" fill="none" stroke-linecap="round"/>'
    '</svg>')
LOGO = "data:image/svg+xml;base64," + base64.b64encode(_LOGO_SVG.encode()).decode()

# ============================ GAYA TAMPILAN ============================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=DM+Sans:wght@400;500;700&display=swap');
@property --pct {syntax: '<number>'; initial-value: 0; inherits: false;}

:root {--daun:#14452a; --daun-2:#2e7d46; --tomat:#d4422f; --lumut:#cfe3a3; --kertas:#f7f9f3;
       --tanah:#17261b; --garis:#dde6d3; --redam:#5d6b5f;
       --kartu:#ffffff; --track:#e3eadb; --teks2:#2f3d31;}
.stApp {font-family: 'DM Sans', sans-serif;}
h1, h2, h3, h4 {font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -0.01em;}
div.block-container {padding-top: 1.4rem; max-width: 1120px;}

/* hero */
.hero {position: relative; overflow: hidden; border-radius: 22px; padding: 34px 38px; margin-bottom: 20px; color: #fff;
       background: radial-gradient(circle at 88% 12%, rgba(212,66,47,.55) 0, rgba(212,66,47,0) 32%),
                   linear-gradient(135deg, #14452a 0%, #1f6a3b 60%, #2e7d46 100%);}
.hero::after {content: ""; position: absolute; inset: 0; opacity: .10; pointer-events: none;
       background: repeating-linear-gradient(115deg, #fff 0 1px, transparent 1px 26px);}
.hero .logo {width: 58px; height: 58px; margin-bottom: 10px; position: relative; z-index: 1;}
.hero h1 {color: #fff; font-size: 2.45rem; font-weight: 800; line-height: 1.08; margin: 0 0 10px 0; padding: 0; max-width: 640px;}
.hero p {margin: 0 0 18px 0; font-size: 1.05rem; opacity: .92; max-width: 560px; line-height: 1.5;}
.chips {display: flex; flex-wrap: wrap; gap: 8px; position: relative; z-index: 1;}
.chip {background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28); padding: 6px 14px;
       border-radius: 999px; font-size: .86rem; font-weight: 500; backdrop-filter: blur(4px);}

/* kartu hasil */
.hasil {display: flex; align-items: center; gap: 22px; background: var(--kartu); border: 1px solid var(--garis);
        border-radius: 18px; padding: 20px 24px; margin-bottom: 14px; box-shadow: 0 6px 20px rgba(20,69,42,.07);}
.ring {--c: #2e7d46; flex: none; width: 112px; height: 112px; border-radius: 50%; position: relative;
       display: grid; place-items: center;
       background: conic-gradient(var(--c) calc(var(--pct) * 1%), var(--track) 0); animation: isi 1.3s cubic-bezier(.2,.7,.2,1);}
.ring::before {content: ""; position: absolute; inset: 11px; border-radius: 50%; background: var(--kartu);}
.ring-in {position: relative; text-align: center; line-height: 1.05;}
.ring-in b {font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.65rem; color: var(--tanah);}
.ring-in small {display: block; color: var(--redam); font-size: .72rem; margin-top: 2px;}
@keyframes isi {from {--pct: 0;}}
.hasil .label {color: var(--redam); font-size: .86rem; margin-bottom: 2px;}
.hasil .nama {font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.85rem; font-weight: 700; line-height: 1.1;}
.badges {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px;}
.badge {display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: .8rem; font-weight: 700;
        color: #fff;}
.ragu {background: #fff8e6; border: 1px solid #f0d9a0; color: #6b4a06; border-radius: 12px; padding: 12px 16px;
       font-size: .93rem; margin-bottom: 14px; line-height: 1.45;}

/* batang kemungkinan */
.bar-row {margin-top: 11px;}
.bar-label {display: flex; justify-content: space-between; font-size: .93rem; color: var(--tanah); margin-bottom: 4px;}
.bar-bg {background: var(--track); border-radius: 8px; height: 10px; overflow: hidden;}
.bar-fill {height: 10px; border-radius: 8px; transform-origin: left; animation: tumbuh .9s cubic-bezier(.2,.7,.2,1) both;}
@keyframes tumbuh {from {transform: scaleX(0);}}

/* kartu panduan */
.kartu {background: var(--kartu); border: 1px solid var(--garis); border-top: 5px solid var(--c, #2e7d46);
        border-radius: 14px; padding: 16px 18px; margin-bottom: 14px; height: calc(100% - 14px);}
.kartu h4 {margin: 0 0 8px 0; font-size: 1.12rem; color: var(--tanah);}
.kartu p {margin: 8px 0 4px 0; font-size: .92rem; color: var(--teks2); line-height: 1.5;}
.kartu ul {margin: 4px 0 0 0; padding-left: 1.1rem; font-size: .9rem; color: var(--teks2); line-height: 1.5;}

/* meter performa */
.meter {margin: 10px 0;}
.meter .bar-bg {height: 12px;}
.catatan {color: #7a867a; font-size: .82rem; margin-top: 28px; text-align: center;}

@media (max-width: 640px) {
  .hero {padding: 24px 20px;} .hero h1 {font-size: 1.8rem;}
  .hasil {flex-direction: column; align-items: flex-start;}
}
@media (prefers-reduced-motion: reduce) {
  .ring, .bar-fill {animation: none;}
}
</style>
""", unsafe_allow_html=True)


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


@st.cache_data(show_spinner=False, max_entries=64)
def prediksi(data: bytes):
    """Kembalikan probabilitas semua kelas untuk satu foto (di-cache agar slider tidak mengulang inferensi)."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    with torch.no_grad():
        prob = torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0]
    return prob.tolist()


# ============================ FOTO CONTOH (opsional) ============================
# Letakkan foto di folder contoh/ dengan nama sesuai kelas, misalnya contoh/late_blight.jpg
CONTOH = {}
for _k in classes:
    for _ext in ("jpg", "jpeg", "png"):
        _p = os.path.join("contoh", f"{_k}.{_ext}")
        if os.path.exists(_p):
            CONTOH[_k] = _p
            break


class BerkasContoh:
    def __init__(self, path):
        self.name = os.path.basename(path)
        with open(path, "rb") as f:
            self._data = f.read()

    def getvalue(self):
        return self._data


# ============================ STATE ============================
st.session_state.setdefault("riwayat", [])
st.session_state.setdefault("sudah_dicatat", set())


def hapus_riwayat():
    st.session_state.riwayat = []
    st.session_state.sudah_dicatat = set()


def badge(teks, warna):
    return f'<span class="badge" style="background:{warna};">{teks}</span>'


# ============================ SIDEBAR ============================
with st.sidebar:
    st.markdown(f'<img src="{LOGO}" width="44" style="margin-bottom:4px;">', unsafe_allow_html=True)
    st.markdown("## Pengaturan")
    gelap = st.toggle("🌙 Mode gelap", help="Mengubah warna halaman menjadi gelap. Tabel dan grafik tetap terang.")
    ambang = st.slider("Batas keyakinan minimum", 30, 95, 70, 5, format="%d%%",
                       help="Jika keyakinan model di bawah batas ini, hasil ditandai belum pasti.") / 100
    topk = st.slider("Jumlah kemungkinan ditampilkan", 3, len(classes), 5)
    st.divider()
    with st.expander("📸 Tips foto yang baik", expanded=True):
        st.markdown("- Daun terlihat jelas dan memenuhi sebagian besar frame\n"
                    "- Cahaya cukup, tidak terlalu gelap atau silau\n"
                    "- Fokus tajam, tidak buram\n"
                    "- Satu daun utama per foto")
    with st.expander("🌿 Kondisi yang dikenali"):
        for k in classes:
            d = info_kelas(k)
            st.markdown(f"{KAT[d['kat']][1]} {d['nama']}")
    st.caption(f"Riwayat sesi ini: {len(st.session_state.riwayat)} foto")

if gelap:
    st.markdown("""
<style>
:root {--kertas:#0f1a13; --tanah:#e6efe2; --garis:#2b3d30; --redam:#9fb2a3; --kartu:#17251c;
       --track:#2a3b2f; --teks2:#cfdccb;}
.stApp {background: #0f1a13;}
[data-testid="stSidebar"] {background: #13221a;}
[data-testid="stHeader"] {background: transparent;}
.stApp, .stApp p, .stApp label, .stApp li, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricLabel"], .stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stFileUploaderDropzoneInstructions"] {color: #e6efe2 !important;}
.stApp input, .stApp textarea, .stApp [data-baseweb="select"] > div {background: #17251c !important; color: #e6efe2 !important;}
[data-testid="stFileUploaderDropzone"] {background: #17251c !important;}
[data-testid="stExpander"] details {background: #17251c; border-color: #2b3d30;}
.stApp button[data-baseweb="tab"] {color: #9fb2a3;}
.stApp button[data-baseweb="tab"][aria-selected="true"] {color: #e6efe2;}
.ragu {background: #3a3012; border-color: #6b5a1a; color: #f3dfa0;}
</style>""", unsafe_allow_html=True)

# ============================ HEADER ============================
st.markdown(f"""
<div class="hero">
<img class="logo" src="{LOGO}">
<h1>Cek kesehatan daun tomat dari satu foto</h1>
<p>Unggah atau ambil foto daun, lalu lihat dugaan penyakitnya beserta langkah penanganan awal.</p>
<div class="chips"><span class="chip">{len(classes)} kondisi daun</span><span class="chip">Akurasi uji 96%</span>
<span class="chip">EfficientNet-B0</span></div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Klasifikasi", "🕘 Riwayat", "📊 Performa Model", "📖 Panduan Penyakit"])

# ============================ TAB 1: KLASIFIKASI ============================
with tab1:
    opsi = ["📁 Unggah file", "📷 Kamera"] + (["🖼️ Foto contoh"] if CONTOH else [])
    sumber = st.radio("Sumber foto", opsi, horizontal=True)
    if sumber.startswith("📁"):
        berkas = st.file_uploader("Seret foto daun tomat ke sini (JPG/PNG)", type=["jpg", "jpeg", "png"])
    elif sumber.startswith("📷"):
        berkas = st.camera_input("Ambil foto daun")
    else:
        pilih_contoh = st.selectbox("Pilih foto contoh", list(CONTOH), format_func=lambda k: info_kelas(k)["nama"])
        berkas = BerkasContoh(CONTOH[pilih_contoh])

    if berkas is None:
        st.info("Belum ada foto. Unggah atau ambil foto satu daun tomat untuk memulai.")
    else:
        data = berkas.getvalue()
        kunci = hashlib.md5(data).hexdigest()[:10]
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
            with st.spinner("Menganalisis gambar..."):
                prob = prediksi(data)
        except Exception:
            st.error("Foto tidak bisa dibaca. Coba unggah ulang dengan format JPG atau PNG.")
            st.stop()

        urut = sorted(range(len(prob)), key=lambda i: prob[i], reverse=True)[:topk]
        k_top = classes[urut[0]]
        info = info_kelas(k_top)
        skor = prob[urut[0]]
        warna, ikon = KAT[info["kat"]]

        if kunci not in st.session_state.sudah_dicatat:
            st.session_state.sudah_dicatat.add(kunci)
            st.session_state.riwayat.insert(0, {
                "Waktu": datetime.now().strftime("%H:%M:%S"),
                "Berkas": getattr(berkas, "name", "kamera"),
                "Hasil": info["nama"], "Kategori": info["kat"], "Keyakinan": skor})
            st.toast("Analisis selesai" + (" — daun tampak sehat" if info["kat"] == "Sehat" else ""), icon=ikon)

        kiri, kanan = st.columns([1, 1.25], gap="large")
        with kiri:
            st.image(img, caption="Foto yang dianalisis (klik ikon di pojok untuk memperbesar)", width="stretch")
        with kanan:
            st.markdown(
                f'<div class="hasil" style="border-left: 8px solid {warna};">'
                f'<div class="ring" style="--pct:{skor * 100:.1f}; --c:{warna};"><div class="ring-in">'
                f'<b>{skor * 100:.0f}%</b><small>yakin</small></div></div>'
                f'<div><div class="label">Hasil prediksi</div>'
                f'<div class="nama" style="color:{warna};">{info["nama"]}</div>'
                f'<div class="badges">{badge(ikon + " " + info["kat"], warna)}'
                f'{badge("Kewaspadaan: " + info["bahaya"], BAHAYA_WARNA[info["bahaya"]])}</div></div></div>',
                unsafe_allow_html=True)

            if skor < ambang:
                st.markdown(f'<div class="ragu"><b>Hasil belum pasti.</b> Keyakinan model {skor:.0%}, di bawah batas '
                            f'{ambang:.0%}. Coba foto ulang dengan cahaya lebih baik, atau konsultasikan ke ahli.</div>',
                            unsafe_allow_html=True)

            st.markdown(f"**{len(urut)} kemungkinan teratas**")
            baris = ""
            for n, i in enumerate(urut):
                d = info_kelas(classes[i])
                w = KAT[d["kat"]][0] if n == 0 else "#a9bba3"
                baris += (f'<div class="bar-row"><div class="bar-label"><span>{d["nama"]}</span>'
                          f'<span><b>{prob[i]:.1%}</b></span></div>'
                          f'<div class="bar-bg"><div class="bar-fill" style="width:{prob[i] * 100:.1f}%;'
                          f'background:{w}; animation-delay:{n * 0.08:.2f}s;"></div></div></div>')
            st.markdown(baris, unsafe_allow_html=True)

        # ---- penjelasan interaktif ----
        st.markdown("### Penjelasan dan penanganan")
        pilihan = {info_kelas(classes[i])["nama"]: classes[i] for i in urut}
        nama_pilih = st.selectbox("Lihat penjelasan untuk kondisi", list(pilihan), index=0, key=f"pilih_{kunci}",
                                  help="Bandingkan dengan kemungkinan lain jika hasil utama terasa kurang cocok.")
        k_pilih = pilihan[nama_pilih]
        dp = info_kelas(k_pilih)

        c1, c2 = st.columns([1, 1.2], gap="large")
        with c1:
            st.markdown("**Ciri-ciri**")
            st.write(dp["ciri"])
        with c2:
            st.markdown("**Langkah penanganan awal** (centang yang sudah dilakukan)")
            selesai = 0
            for n, langkah in enumerate(dp["langkah"]):
                if st.checkbox(langkah, key=f"cek_{kunci}_{k_pilih}_{n}"):
                    selesai += 1
            st.progress(selesai / len(dp["langkah"]), text=f"{selesai} dari {len(dp['langkah'])} langkah selesai")

        laporan = (f"Hasil klasifikasi daun tomat\nWaktu: {datetime.now():%d-%m-%Y %H:%M}\n"
                   f"Prediksi: {info['nama']} ({skor:.1%})\nKategori: {info['kat']}\n\nKemungkinan lain:\n"
                   + "\n".join(f"- {info_kelas(classes[i])['nama']}: {prob[i]:.1%}" for i in urut)
                   + f"\n\nCiri-ciri: {info['ciri']}\n\nLangkah penanganan awal:\n"
                   + "\n".join(f"- {s}" for s in info["langkah"]))
        st.download_button("⬇️ Unduh ringkasan hasil", laporan, file_name="hasil_klasifikasi_daun.txt")

# ============================ TAB 2: RIWAYAT ============================
with tab2:
    if not st.session_state.riwayat:
        st.info("Belum ada riwayat. Foto yang Anda analisis di sesi ini akan muncul di sini.")
    else:
        df = pd.DataFrame(st.session_state.riwayat)
        sehat = (df["Kategori"] == "Sehat").sum()
        a, b, c = st.columns(3)
        a.metric("Foto dianalisis", len(df))
        b.metric("Daun sehat", int(sehat))
        c.metric("Terindikasi masalah", int(len(df) - sehat))
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            "Keyakinan": st.column_config.ProgressColumn("Keyakinan", min_value=0.0, max_value=1.0, format="percent")})
        st.button("Hapus riwayat", on_click=hapus_riwayat)

# ============================ TAB 3: PERFORMA ============================
with tab3:
    st.markdown("#### Hasil pada data uji (100 gambar)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", "96,0%")
    m2.metric("Precision (macro)", "0,9460")
    m3.metric("Recall (macro)", "0,9604")
    m4.metric("F1-Score (macro)", "0,9466")

    st.markdown("#### Telusuri per kelas")
    kiri, kanan = st.columns([1, 1.4], gap="large")
    with kiri:
        nama_k = st.selectbox("Pilih kondisi", HASIL_TEST["Kondisi"].tolist())
        r = HASIL_TEST[HASIL_TEST["Kondisi"] == nama_k].iloc[0]
        meter = ""
        for lab in ["Precision", "Recall", "F1-Score"]:
            nilai = r[lab]
            w = "#2e7d46" if nilai >= 0.9 else ("#b7791f" if nilai >= 0.75 else "#c2412d")
            meter += (f'<div class="meter"><div class="bar-label"><span>{lab}</span><b>{nilai:.4f}</b></div>'
                      f'<div class="bar-bg"><div class="bar-fill" style="width:{nilai * 100:.1f}%;background:{w};"></div></div></div>')
        st.markdown(meter, unsafe_allow_html=True)
        st.caption(f"Jumlah data uji untuk kelas ini: {int(r['Jumlah data'])}")
        if int(r["Jumlah data"]) < 5:
            st.warning("Sampel uji sangat sedikit, jadi satu kesalahan prediksi mengubah nilai secara drastis.")
    with kanan:
        st.markdown("**F1-Score tiap kondisi**")
        st.bar_chart(HASIL_TEST.set_index("Kondisi")["F1-Score"], horizontal=True, color="#2e7d46", height=330)

    with st.expander("Lihat tabel lengkap"):
        st.dataframe(HASIL_TEST.drop(columns="Kelas"), hide_index=True, width="stretch", column_config={
            "Precision": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "Recall": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "F1-Score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f")})
        st.caption("Kelas late_blight hanya memiliki 4 sampel pada data uji, sehingga nilainya sangat sensitif "
                   "terhadap satu kesalahan prediksi.")

    st.markdown("#### Detail pelatihan")
    st.markdown("- Model: EfficientNet-B0 (transfer learning dari ImageNet)\n"
                "- Pelatihan: 100 epoch, optimizer AdamW, input 224×224\n"
                "- Data: 701 latih, 198 validasi, 100 uji (10 kelas)")

    gambar = [("cm_test.png", "Confusion matrix (data uji)"), ("training_curve.png", "Kurva pelatihan")]
    ada = [(f, j) for f, j in gambar if os.path.exists(f)]
    if ada:
        for tab, (f, j) in zip(st.tabs([j for _, j in ada]), ada):
            with tab:
                st.image(f, caption=j, width="stretch")

# ============================ TAB 4: PANDUAN ============================
with tab4:
    st.markdown("Ringkasan ciri dan penanganan awal tiap kondisi. Ini panduan umum, bukan pengganti diagnosis ahli.")
    f1, f2 = st.columns([1.2, 1], gap="large")
    cari = f1.text_input("Cari kondisi atau gejala", placeholder="Contoh: bercak, kuning, keriput")
    kategori = f2.radio("Kategori", ["Semua"] + list(KAT), horizontal=True)

    hasil = []
    for k in classes:
        d = info_kelas(k)
        teks = (d["nama"] + " " + d["ciri"] + " " + " ".join(d["langkah"])).lower()
        if (kategori == "Semua" or d["kat"] == kategori) and cari.lower() in teks:
            hasil.append((k, d))

    if not hasil:
        st.info("Tidak ada kondisi yang cocok. Ubah kata kunci atau pilih kategori lain.")
    for baris in range(0, len(hasil), 2):
        kolom = st.columns(2, gap="medium")
        for kol, (k, d) in zip(kolom, hasil[baris:baris + 2]):
            if k in CONTOH:
                kol.image(CONTOH[k], width="stretch")
            w, ik = KAT[d["kat"]]
            langkah = "".join(f"<li>{s}</li>" for s in d["langkah"])
            kol.markdown(
                f'<div class="kartu" style="--c:{w};"><h4>{d["nama"]}</h4>'
                f'<div class="badges">{badge(ik + " " + d["kat"], w)}'
                f'{badge("Kewaspadaan: " + d["bahaya"], BAHAYA_WARNA[d["bahaya"]])}</div>'
                f'<p><b>Ciri-ciri:</b> {d["ciri"]}</p><p><b>Penanganan awal:</b></p><ul>{langkah}</ul></div>',
                unsafe_allow_html=True)

st.markdown('<div class="catatan">Aplikasi untuk keperluan pembelajaran. Hasil prediksi bukan pengganti '
            'diagnosis penyuluh atau ahli pertanian.</div>', unsafe_allow_html=True)
