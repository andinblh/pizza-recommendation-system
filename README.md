# 🍕 Sistem Rekomendasi Pizza & Prediksi Penjualan
## Gambaran Proyek

Proyek ini merupakan aplikasi data science end-to-end yang menganalisis data penjualan pizza untuk menyediakan:
1. Sistem Rekomendasi Pizza berbasis konten
2. Prediksi Total Penjualan Pizza Harian menggunakan Machine Learning
3. Aplikasi Web Interaktif menggunakan Streamlit

Proyek ini mencakup seluruh alur kerja EDA, feature engineering, pemodelan, hingga deployment.

## Tujuan Bisnis
1. Membantu pelanggan menemukan pizza yang mirip dengan preferensi mereka
2. Mendukung pengambilan keputusan bisnis melalui prediksi permintaan harian
3. Memberikan insight untuk:
    - perencanaan stok
    - penjadwalan karyawan
    - strategi promosi

## Dataset
Dataset berisi data historis penjualan pizza dengan fitur utama:
- order_date, order_time
- pizza_name, pizza_category, pizza_size
- pizza_ingredients
- quantity, unit_price, total_price

Data mentah (raw) digunakan untuk EDA
Data hasil preprocessing digunakan untuk modeling dan aplikasi

## Exploratory Data Analysis (EDA)
EDA dilakukan untuk memahami pola penjualan dan insight bisnis, antara lain:
- Pizza dan kategori terlaris
- Pola penjualan berdasarkan waktu (weekday vs weekend)
- Distribusi ukuran pizza
- Kontribusi pendapatan per kategori

Insight utama:
- Beberapa pizza berperan sebagai anchor product
- Penjualan akhir pekan cenderung lebih tinggi
- Ukuran Medium (M) dan Large (L) paling dominan

## Sistem Rekomendasi Pizza
### Metode
- Content-Based Filtering
- TF-IDF Vectorization pada pizza_ingredients
- Cosine Similarity untuk mengukur kemiripan pizza

### Input
- Nama pizza yang dipilih pengguna

### Output
- Daftar rekomendasi pizza dengan bahan yang mirip

📌 Sistem ini tidak memerlukan rating pengguna.

## Prediksi Penjualan Harian
### Formulasi Masalah
Awalnya prediksi dilakukan per pizza per hari, namun menghasilkan noise tinggi.
Masalah kemudian diformulasikan ulang menjadi:
    Prediksi total penjualan pizza per hari

### Model
- Random Forest Regressor

### Fitur yang Digunakan
- day_of_week
- is_weekend
- month

### Interpretasi Output
Contoh output:
```text
Prediksi Total Penjualan Pizza
147 pizza
📌 Weekday: Pola permintaan normal
```

### Artinya:
- Model memperkirakan total seluruh pizza yang akan terjual pada tanggal tertentu
- Bukan prediksi per jenis pizza atau per transaksi

### Output ini berguna untuk:
- estimasi bahan baku
- perencanaan operasional
- pengambilan keputusan bisnis


## Struktur Proyek
```text
pizza-recommendation-system/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_recommendation.ipynb
│   └── 03_sales_prediction.ipynb
│
├── src/
│   ├── recommender.py
│   └── predictor.py
│
├── model/
│   └── rf_daily_sales_model.pkl
│
├── app.py
├── requirements.txt
└── README.md
```

## Cara Menjalankan Aplikasi

### Install dependensi:

pip install -r requirements.txt

### Jalankan aplikasi:

streamlit run app.py

## Teknologi yang Digunakan
1. Python
2. Pandas & NumPy
3. Scikit-learn
4. Streamlit
5. TF-IDF & Cosine Similarity
6. Random Forest Regression