"""Jalankan dari root project: streamlit run app.py"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
from preprocessing import format_input  # noqa: E402

st.set_page_config(page_title="Estimasi Harga Rumah", page_icon="🏠")


@st.cache_resource
def muat_model():
    return joblib.load(ROOT / "models/model.pkl")


def rupiah(x):
    if x >= 1e9:
        return f"Rp {x / 1e9:,.2f} miliar".replace(".", ",")
    return f"Rp {x / 1e6:,.0f} juta".replace(",", ".")


st.title("Estimasi harga rumah")
st.caption("Berdasarkan harga iklan rumah dijual di 99.co, bukan harga transaksi.")

if not (ROOT / "models/model.pkl").exists():
    st.error("Model belum ada. Jalankan `python src/train.py` dulu.")
    st.stop()
m = muat_model()

kiri, kanan = st.columns(2)
kota = kiri.selectbox("Kota", sorted(m["lokasi"]), format_func=str.title)
kecamatan = kanan.selectbox(
    "Kecamatan", ["?"] + m["lokasi"][kota],
    format_func=lambda k: "Tidak tahu" if k == "?" else k.title())
tanah = kiri.number_input("Luas tanah (m²)", 20, 2000, 120)
bangunan = kanan.number_input("Luas bangunan (m²)", 20, 2000, 100)
tidur = kiri.number_input("Kamar tidur", 1, 15, 3)
mandi = kanan.number_input("Kamar mandi", 1, 15, 2)
listrik = kiri.selectbox("Daya listrik (watt)", [None, 900, 1300, 2200, 3500, 4400, 5500, 6600, 11000],
                         format_func=lambda v: "Tidak tahu" if v is None else str(v))
lantai = kanan.selectbox("Jumlah lantai", [None, 1, 2, 3, 4, 5],
                         format_func=lambda v: "Tidak tahu" if v is None else str(v))

shm = st.checkbox("Sertifikat SHM")
baru = st.checkbox("Rumah baru")
cluster = st.checkbox("Di dalam cluster")
kolam = st.checkbox("Ada kolam renang")
hitung_tanah = st.checkbox("Dijual hitung tanah")

if st.button("Hitung estimasi", type="primary"):
    data = pd.DataFrame([{
        "kota": kota, "kecamatan": None if kecamatan == "?" else kecamatan,
        "luas_tanah_m2": tanah, "luas_bangunan_m2": bangunan,
        "kamar_tidur": tidur, "kamar_mandi": mandi,
        "listrik": np.nan if listrik is None else listrik,
        "lantai": np.nan if lantai is None else lantai,
        "shm": int(shm), "baru": int(baru), "cluster": int(cluster),
        "kolam": int(kolam), "hitung_tanah": int(hitung_tanah),
    }])
    X = format_input(data)[m["fitur"]]
    harga, bawah, atas = (m[k].predict(X)[0] for k in ("model", "bawah", "atas"))

    st.metric("Estimasi harga", rupiah(harga))
    st.write(f"Kisaran: **{rupiah(min(bawah, harga))}** sampai **{rupiah(max(atas, harga))}**")
    st.caption(
        f"Pada data uji, separuh prediksi meleset kurang dari {m['metrik']['mdape']:.0%}, "
        f"dan kisaran mencakup harga asli pada {m['metrik']['cakupan']:.0%} kasus.")
