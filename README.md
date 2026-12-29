# Prediksi Harga Rumah

Proyek end-to-end untuk mengestimasi harga rumah dijual, dari scraping data iklan 99.co sampai aplikasi web.

**Demo:** https://property-analysis-23.streamlit.app/

## Fitur aplikasi
- Estimasi harga dari lokasi, luas, jumlah kamar, dan fasilitas
- Kisaran harga bawah dan atas

## Data
Iklan publik rumah dijual dari [99.co](https://www.99.co/). Harga yang dipakai adalah harga iklan, bukan harga transaksi. Data mentah tidak disertakan di repo.

## Alur
1. Scraping
2. Cleaning dan deduplikasi
3. Fitur dari teks iklan (listrik, lantai, SHM, dan lainnya)
4. Perbandingan model dan tuning
5. Deploy dengan Streamlit

## Hasil
Model: HistGradientBoosting (target dalam skala log).

| Metrik (data uji) | Nilai |
|---|---|
| Median persentase error | 22,1% |
| R² | 0,73 |
| MAE | Rp1,93 miliar |
| Cakupan kisaran harga (target 80%) | 75% |

Temuan utama:
- Luas bangunan dan luas tanah paling menentukan harga, disusul lokasi.
- Rumah ≤1 miliar cenderung diprediksi terlalu mahal, rumah >10 miliar terlalu murah.

## Struktur
```
├── app.py                  # aplikasi Streamlit
├── src/                    # preprocessing dan training
├── notebook/               # cleaning dan eksperimen
├── scrapper/               # script scraping
├── models/model.pkl
└── requirements.txt
```

## Menjalankan
```bash
git clone https://github.com/williamuntung/property-analysis
cd property-analysis
pip install -r requirements.txt
streamlit run app.py
```
Disarankan Python 3.11 atau 3.12.

Untuk melatih ulang, siapkan `data/processed/data_clean.csv`, lalu jalankan `python src/train.py`.

## Keterbatasan dan rencana
- Banyak data kecamatan kosong.
- Rencana: melengkapi data lokasi, deteksi listing under/overpriced, dan rekomendasi sesuai budget.

## Catatan
Proyek untuk edukasi dan portofolio, bukan untuk tujuan komersial atau redistribusi data.