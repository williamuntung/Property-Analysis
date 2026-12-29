"""Cleaning dan feature engineering untuk data rumah dari 99.co."""
import re

import numpy as np
import pandas as pd

NUM = ["luas_tanah_m2", "luas_bangunan_m2", "kamar_tidur", "kamar_mandi",
       "listrik", "lantai", "shm", "kolam", "baru", "cluster",
       "hitung_tanah", "rasio_bangunan"]
CAT = ["kota", "kecamatan"]
FITUR = NUM + CAT

KATA_KUNCI = {"kolam": r"kolam renang|swimming", "baru": r"rumah baru|brand new",
              "cluster": r"cluster|one gate", "hitung_tanah": r"hitung tanah"}


def bersihkan(raw: pd.DataFrame) -> pd.DataFrame:
    """Dari data mentah hasil scraping menjadi data rumah dijual yang bersih."""
    df = raw[raw["url"].str.contains("/properti/rumah-dijual-")].copy()
    for c in ["nama_listing", "deskripsi", "provinsi", "kota", "kecamatan"]:
        df[c] = df[c].str.strip().str.lower()
    df = df[df["harga"].between(1e8, 1e11)
            & df["luas_tanah_m2"].between(20, 2000)
            & df["luas_bangunan_m2"].between(20, 2000)].copy()
    for c in ["kamar_tidur", "kamar_mandi"]:
        df[c] = df[c].where(df[c].between(1, 15))
    return df.dropna(subset=["kota"]).drop(columns=["url", "sku", "mata_uang"])


def deduplikasi(df: pd.DataFrame) -> pd.DataFrame:
    kunci = ["kota", "harga", "luas_tanah_m2", "luas_bangunan_m2"]
    return df.drop_duplicates(kunci).reset_index(drop=True)


def _angka(teks: pd.Series, pola: str, lo: float, hi: float) -> pd.Series:
    x = pd.to_numeric(teks.str.extract(pola)[0], errors="coerce")
    return x.where(x.between(lo, hi))


def _isi_kecamatan(df: pd.DataFrame) -> pd.Series:
    """Isi kecamatan kosong dari judul, hanya nama yang dikenal di kota yang sama."""
    kenal = df.dropna(subset=["kecamatan"]).groupby("kota")["kecamatan"].unique()
    kenal = {k: sorted(v, key=len, reverse=True) for k, v in kenal.items()}
    hasil = df["kecamatan"].copy()
    judul = df["nama_listing"].fillna("").str.lower()
    for i in df.index[hasil.isna()]:
        for nama in kenal.get(df.at[i, "kota"], []):
            if re.search(rf"\b{re.escape(nama)}\b", judul[i]):
                hasil[i] = nama
                break
    return hasil


def format_input(df: pd.DataFrame) -> pd.DataFrame:
    """Langkah yang dipakai saat training maupun di app."""
    df = df.copy()
    df["rasio_bangunan"] = df["luas_bangunan_m2"] / df["luas_tanah_m2"]
    df["kecamatan"] = df["kota"] + "|" + df["kecamatan"].fillna("?")
    return df


def tambah_fitur(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    teks = (df["nama_listing"].fillna("") + " " + df["deskripsi"].fillna("")).str.lower()
    df["listrik"] = _angka(teks, r"(\d{3,5})\s*(?:watt|va\b)", 450, 33000)
    df["lantai"] = _angka(teks, r"\b([1-5])\s*lantai", 1, 5)
    df["shm"] = teks.str.contains(r"\bshm\b|hak milik").astype(int)
    for nama, pola in KATA_KUNCI.items():
        df[nama] = teks.str.contains(pola).astype(int)
    df["kecamatan"] = _isi_kecamatan(df)
    return format_input(df)
