import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

st.title("Prediksi Tingkat Pengangguran per Kabupaten/Kota Menggunakan KNN")

uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    if "nama_kabupaten_kota" not in df.columns:
        st.error("CSV harus memiliki kolom 'nama_kabupaten_kota'")
        st.stop()

    st.subheader("Data Asli")
    st.dataframe(df.head())

    kabupaten_list = sorted(df["nama_kabupaten_kota"].unique())
    selected_kab = st.selectbox("Pilih Kabupaten/Kota", kabupaten_list)

    kab_data = df[df["nama_kabupaten_kota"] == selected_kab].copy()
    kab_data = kab_data.sort_values('tahun')

    st.write(f"### Data untuk: **{selected_kab}**")
    st.dataframe(kab_data)

    # ===========================
    # Input Tahun
    # ===========================
    st.subheader("Pengaturan Tahun Prediksi")

    tahun_terakhir_data = int(kab_data["tahun"].max())

    tahun_awal = st.number_input(
        "Prediksi dari tahun:",
        min_value=tahun_terakhir_data + 1,
        value=tahun_terakhir_data + 1
    )

    tahun_akhir = st.number_input(
        "Prediksi sampai tahun:",
        min_value=tahun_awal,
        value=tahun_awal + 5
    )

    # Hitung jumlah iterasi prediksi
    jumlah_prediksi = tahun_akhir - tahun_awal + 1

    # ===========================
    # PREPROCESSING
    # ===========================
    data = kab_data[['tahun', 'tingkat_pengangguran_terbuka']].copy()

    for lag in range(1, 4):
        data[f"lag_{lag}"] = data['tingkat_pengangguran_terbuka'].shift(lag)

    data = data.dropna()
    data = data.sort_values("tahun")

    X = data[['lag_1', 'lag_2', 'lag_3']]
    y = data['tingkat_pengangguran_terbuka']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Train
    model = KNeighborsRegressor(n_neighbors=3)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    st.subheader("Evaluasi Model")
    st.write(f"**MAE:** {mae:.4f}")
    st.write(f"**RMSE:** {rmse:.4f}")

    # ===========================
    # Prediksi Start–End Year
    # ===========================
    st.subheader(f"Prediksi Tahun {tahun_awal} – {tahun_akhir}")

    last_lag1 = data['tingkat_pengangguran_terbuka'].iloc[-1]
    last_lag2 = data['tingkat_pengangguran_terbuka'].iloc[-2]
    last_lag3 = data['tingkat_pengangguran_terbuka'].iloc[-3]

    future_years = list(range(tahun_awal, tahun_akhir + 1))
    future_predictions = []

    lag_1, lag_2, lag_3 = last_lag1, last_lag2, last_lag3

    for year in future_years:
        pred = model.predict([[lag_1, lag_2, lag_3]])[0]
        future_predictions.append([year, pred])

        lag_3 = lag_2
        lag_2 = lag_1
        lag_1 = pred

    pred_df = pd.DataFrame(future_predictions, columns=["Tahun", "Prediksi TPT (%)"])
    st.dataframe(pred_df)

    # ===========================
    # Grafik
    # ===========================
    st.subheader("Grafik Prediksi")

    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(pred_df["Tahun"], pred_df["Prediksi TPT (%)"], marker='o')
    ax.set_title(f"Prediksi TPT {selected_kab} Tahun {tahun_awal}-{tahun_akhir}")
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Prediksi TPT (%)")
    ax.grid(True)

    st.pyplot(fig)
