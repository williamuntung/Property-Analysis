"""Latih, evaluasi, dan simpan model harga rumah.

python src/train.py                          # pakai data/processed/data_clean.csv
python src/train.py --raw data/raw/file.json # bersihkan data mentah dulu
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from preprocessing import CAT, FITUR, NUM, bersihkan, deduplikasi, tambah_fitur

ROOT = Path(__file__).resolve().parents[1]
PARAMS = dict(learning_rate=0.03, max_iter=900, max_leaf_nodes=31,
              min_samples_leaf=5, l2_regularization=0, random_state=42)


def buat_model(**params):
    prep = ColumnTransformer([
        ("cat", TargetEncoder(target_type="continuous"), CAT),
        ("num", "passthrough", NUM),
    ])
    pipe = Pipeline([("prep", prep),
                     ("model", HistGradientBoostingRegressor(**{**PARAMS, **params}))])
    return TransformedTargetRegressor(pipe, func=np.log, inverse_func=np.exp)


def latih(X, y):
    return {
        "model": buat_model(loss="absolute_error").fit(X, y),
        "bawah": buat_model(loss="quantile", quantile=0.1, max_iter=300).fit(X, y),
        "atas": buat_model(loss="quantile", quantile=0.9, max_iter=300).fit(X, y),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", help="file JSON hasil scraping")
    args = ap.parse_args()

    if args.raw:
        df = bersihkan(pd.read_json(args.raw))
    else:
        df = pd.read_csv(ROOT / "data/processed/data_clean.csv")
    df = tambah_fitur(deduplikasi(df))
    X, y = df[FITUR], df["harga"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    m = latih(X_tr, y_tr)
    pred = m["model"].predict(X_te)
    cakupan = ((y_te >= m["bawah"].predict(X_te)) & (y_te <= m["atas"].predict(X_te))).mean()
    metrik = {"mdape": float(np.median(np.abs(pred - y_te) / y_te)),
              "mae": float(mean_absolute_error(y_te, pred)),
              "r2": float(r2_score(y_te, pred)),
              "cakupan": float(cakupan)}
    print(f"baris: {len(df)}", metrik)

    # model final dilatih ulang dengan seluruh data
    hasil = latih(X, y)
    lokasi = df.loc[df["kecamatan"].str.split("|").str[1] != "?", CAT].drop_duplicates()
    lokasi = {k: sorted(v.str.split("|").str[1]) for k, v in lokasi.groupby("kota")["kecamatan"]}
    for kota in df["kota"].unique():
        lokasi.setdefault(kota, [])
    hasil.update(fitur=FITUR, metrik=metrik, lokasi=lokasi)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(hasil, ROOT / "models/model.pkl", compress=3)
    print("tersimpan: models/model.pkl")


if __name__ == "__main__":
    main()
