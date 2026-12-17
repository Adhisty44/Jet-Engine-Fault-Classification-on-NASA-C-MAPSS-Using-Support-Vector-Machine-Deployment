"""
Pemantau kesehatan mesin jet (C-MAPSS FD001) - Streamlit.

Jalankan:  streamlit run app.py
File yang dibutuhkan di folder datasets/ (di sebelah app.py):
  train_FD001.txt   (wajib)
  test_FD001.txt, RUL_FD001.txt   (opsional, untuk evaluasi dan melihat unit test)
engine.html (tampilan 3D) harus berada di folder yang sama dengan app.py.
"""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from preprocessing import COLS, NAMA_KELAS, OPSI_MODEL, ambil_bytes, siapkan_data
from training import latih_dan_evaluasi

st.set_page_config(page_title="Pemantau Kesehatan Mesin Jet", layout="wide")

st.markdown("""
<style>
/* ==========================================================================
   PALET WARNA HANGAT & KREATIF
   - Latar Utama : Krem (#FFF7ED)
   - Teks Utama   : Cokelat Tua / Abu Gelap (#292524)
   - Aksen Utama  : Oranye (#EA580C)
   ========================================================================== */

/* Latar belakang utama */
.stApp {
    background-color: #FFF7ED !important;
    background-image: none !important;
    color: #292524 !important;
}

/* Pastikan seluruh teks umum berwarna cokelat tua agar kontras dan jelas */
.stApp p, .stApp span, .stApp label, .stApp div, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stCaptionContainer"] p,
[data-testid="stMarkdownContainer"] p {
    color: #292524 !important;
}

/* Header transparan */
[data-testid="stHeader"] {
    background: transparent !important;
}

/* Sidebar bernuansa krem hangat dengan batas halus */
[data-testid="stSidebar"] {
    background: #F5EBE0 !important;
    border-right: 1px solid #E7D8C9 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] small {
    color: #292524 !important;
}

/* Input teks & Selectbox di Sidebar */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #FFF7ED !important;
    color: #292524 !important;
    border: 1px solid #D6C5B3 !important;
    border-radius: 8px !important;
}

/* Kotak File Uploader di Sidebar */
[data-testid="stFileUploaderDropzone"] {
    background-color: #FFF7ED !important;
    border: 1.5px dashed #EA580C !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploaderDropzone"] div,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small {
    color: #292524 !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background-color: #EA580C !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 6px !important;
}
[data-testid="stFileUploaderDropzone"] button span {
    color: #FFFFFF !important;
}

/* Hero Banner bergaya editorial hangat */
.hero {
    background-color: #FFFFFF;
    border: 1px solid #E7D8C9;
    border-left: 6px solid #EA580C;
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 18px;
    box-shadow: 0 4px 14px rgba(41, 37, 36, 0.05);
}
.hero .t {
    font-size: 30px;
    font-weight: 800;
    line-height: 1.2;
    color: #292524 !important;
}
.hero .t span {
    color: #EA580C !important;
}
.hero .s {
    font-size: 15px;
    color: #57534E !important;
    margin-top: 6px;
}

/* Kartu Metrik (4 kolom) dengan kontras tinggi */
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E7D8C9 !important;
    border-top: 4px solid #EA580C !important;
    border-radius: 12px !important;
    padding: 14px 18px !important;
    box-shadow: 0 2px 8px rgba(41, 37, 36, 0.04) !important;
}
[data-testid="stMetricLabel"] p {
    color: #57534E !important;
    font-weight: 600 !important;
    font-size: 14px !important;
}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #292524 !important;
    font-weight: 800 !important;
}
div[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] {
    border-top-color: #D97706 !important;
}
div[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] {
    border-top-color: #EA580C !important;
}
div[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] {
    border-top-color: #292524 !important;
}

/* Expander Evaluasi Model */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E7D8C9 !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary p {
    color: #292524 !important;
    font-weight: 700 !important;
}
[data-testid="stExpander"] pre,
[data-testid="stExpander"] code {
    background-color: #FFF7ED !important;
    color: #292524 !important;
}

/* Alert / Info Box */
[data-testid="stAlert"] {
    background-color: #FFEDD5 !important;
    border: 1px solid #FDBA74 !important;
    color: #292524 !important;
}
</style>
<div class="hero">
    <div class="t">Pemantau Kesehatan <span>Mesin Jet</span></div>
    <div class="s">Kondisi turbofan dari data sensor C-MAPSS FD001: Normal, Waspada, atau Kritis</div>
</div>
""", unsafe_allow_html=True)

HERE = Path(__file__).parent
DEFAULT_DATA_DIR = HERE / "datasets"


@st.cache_data(show_spinner="Menyiapkan data dan melatih model...")
def bangun(train_b, test_b, rul_b, nama_model):
    data = siapkan_data(train_b, test_b, rul_b)
    return latih_dan_evaluasi(data, nama_model)


# ---------------------------------------------------------------- tampilan
with st.sidebar:
    st.header("Data")
    folder = st.text_input("Folder data", value=os.environ.get("DATA_DIR", str(DEFAULT_DATA_DIR)))
    up_train = st.file_uploader("train_FD001.txt", type=["txt"])
    up_test = st.file_uploader("test_FD001.txt (opsional)", type=["txt"])
    up_rul = st.file_uploader("RUL_FD001.txt (opsional)", type=["txt"])
    st.header("Model")
    nama_model = st.selectbox("Pilih model", OPSI_MODEL)

train_b = ambil_bytes(up_train, "train_FD001.txt", folder)
test_b = ambil_bytes(up_test, "test_FD001.txt", folder)
rul_b = ambil_bytes(up_rul, "RUL_FD001.txt", folder)
if train_b is None:
    st.info(f"train_FD001.txt belum ditemukan di folder: {folder}. Unggah lewat sidebar atau letakkan di folder data.")
    st.stop()

H = bangun(train_b, test_b, rul_b, nama_model)

with st.sidebar:
    st.header("Unit")
    opsi_set = ["Train (run-to-failure)"] + (["Test (data terpotong)"] if H["test"] is not None else [])
    pilih_set = st.radio("Kumpulan data", opsi_set)
    df = H["train"] if pilih_set.startswith("Train") else H["test"]
    u = st.selectbox("Pilih unit", sorted(df["unit"].unique()))

if pilih_set.startswith("Train"):
    peran = "latih" if u in H["u_latih"] else "validasi"
    st.caption(f"Unit {u} termasuk data {peran} (pembagian 80/20 berdasarkan unit, seed 42).")
else:
    st.caption("Unit test berhenti sebelum rusak. Warna bagian dihitung terhadap cycle terakhir yang "
               "teramati, jadi tingkat degradasinya bisa tampak lebih tinggi dari kenyataan.")

d = df[df["unit"] == u].sort_values("cycle")
nama_pendek = dict(zip(OPSI_MODEL, ["SVM dual form", "SVM sklearn", "Random Forest"]))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Model", nama_pendek[nama_model])
m2.metric("Akurasi validasi", f"{H['acc_val']:.4f}")
m3.metric("Akurasi test", "-" if H["acc_test"] is None else f"{H['acc_test']:.4f}")
m4.metric("Cycle unit ini", len(d))

payload = {
    "name": f"{pilih_set.split(' ')[0]}, unit {u}, model: {nama_model}",
    "A": d[COLS].to_numpy().tolist(),
    "rul": d["RUL"].astype(int).tolist(),
    "pred": d["pred"].astype(int).tolist(),
}
html = ((HERE / "engine.html").read_text(encoding="utf-8")
        .replace("/*DATA*/null", json.dumps(payload))
        .replace('<html lang="id">', '<html lang="id" data-theme="light">'))
if hasattr(st, "iframe"):  # Streamlit versi baru
    st.iframe(html, height=2100)
else:  # Streamlit versi lama
    components.html(html, height=2100, scrolling=False)

with st.expander("Evaluasi model pada data test"):
    if H["cm"] is None:
        st.write("Unggah test_FD001.txt dan RUL_FD001.txt atau letakkan di folder data untuk melihat evaluasi.")
    else:
        st.write("Confusion matrix (baris = aktual, kolom = prediksi)")
        st.dataframe(pd.DataFrame(H["cm"], index=NAMA_KELAS, columns=NAMA_KELAS))
        st.text(H["laporan"])
