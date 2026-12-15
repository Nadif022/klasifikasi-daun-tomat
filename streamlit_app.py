import streamlit as st
import torch, torch.nn as nn
from torchvision import models, transforms as T
from PIL import Image

st.set_page_config(page_title="Klasifikasi Penyakit Daun Tomat", page_icon="🍅")


@st.cache_resource
def load_model():
    ckpt = torch.load("best_efficientnet_b0.pth", map_location="cpu")
    classes = ckpt["classes"]
    model = models.efficientnet_b0()
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, len(classes)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tf = T.Compose([
        T.Resize((ckpt["img_size"], ckpt["img_size"])),
        T.ToTensor(),
        T.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return model, classes, tf


model, classes, tf = load_model()

st.title("🍅 Klasifikasi Penyakit Daun Tomat")
st.write("Model EfficientNet-B0 (10 kelas). Unggah foto daun tomat untuk melihat prediksi penyakitnya.")

file = st.file_uploader("Unggah foto daun tomat", type=["jpg", "jpeg", "png"])

if file is not None:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Foto yang diunggah", use_container_width=True)

    with torch.no_grad():
        prob = torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0]

    top = torch.topk(prob, k=min(5, len(classes)))
    nama = classes[top.indices[0].item()]
    skor = top.values[0].item()

    st.subheader(f"Prediksi: {nama.replace('_', ' ')} ({skor:.0%})")
    if skor < 0.70:
        st.warning("Keyakinan model di bawah 70%. Hasil ini belum pasti, sebaiknya diverifikasi oleh ahli.")

    st.write("Lima kemungkinan teratas:")
    for i, p in zip(top.indices.tolist(), top.values.tolist()):
        st.progress(float(p), text=f"{classes[i].replace('_', ' ')}: {p:.1%}")

st.caption("Hasil pada data uji (100 gambar): akurasi 96,0%, F1 macro 0,9466. "
           "Aplikasi ini untuk keperluan pembelajaran, bukan pengganti diagnosis ahli.")
