import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.naive_bayes import CategoricalNB

st.set_page_config(
    page_title="Klasifikasi Naive Bayes",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Aplikasi Klasifikasi Naive Bayes")
st.write(
    "Prediksi status kedatangan mahasiswa berdasarkan cuaca, jarak, "
    "waktu bangun, dan transportasi."
)

# Dataset praktikum
data = {
    "Cuaca": [
        "Cerah", "Hujan", "Cerah", "Hujan", "Hujan", "Cerah",
        "Hujan", "Cerah", "Hujan", "Cerah", "Cerah", "Hujan"
    ],
    "Jarak": [
        "Dekat", "Dekat", "Jauh", "Jauh", "Dekat", "Dekat",
        "Jauh", "Jauh", "Dekat", "Dekat", "Jauh", "Jauh"
    ],
    "Bangun": [
        "Pagi", "Pagi", "Pagi", "Siang", "Siang", "Pagi",
        "Pagi", "Siang", "Pagi", "Siang", "Pagi", "Siang"
    ],
    "Transport": [
        "Jalan Kaki", "Motor", "Motor", "Angkot", "Motor", "Motor",
        "Angkot", "Motor", "Angkot", "Jalan Kaki", "Angkot", "Jalan Kaki"
    ],
    "Status": [
        "Tepat Waktu", "Tepat Waktu", "Tepat Waktu", "Telat",
        "Telat", "Tepat Waktu", "Tepat Waktu", "Telat",
        "Tepat Waktu", "Tepat Waktu", "Telat", "Telat"
    ]
}

df = pd.DataFrame(data)
fitur_cols = ["Cuaca", "Jarak", "Bangun", "Transport"]
target_col = "Status"

# Encoding fitur dan target
encoder_X = OrdinalEncoder()
X_encoded = encoder_X.fit_transform(df[fitur_cols]).astype(int)

encoder_y = LabelEncoder()
y_encoded = encoder_y.fit_transform(df[target_col])

# Model Naive Bayes kategorik
model = CategoricalNB(alpha=1.0)
model.fit(X_encoded, y_encoded)

# Ringkasan dataset
st.subheader("1. Dataset praktikum")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah observasi", len(df))
c2.metric("Jumlah fitur", len(fitur_cols))
c3.metric("Jumlah kelas", df[target_col].nunique())

with st.expander("Lihat seluruh data", expanded=False):
    st.dataframe(df, use_container_width=True, hide_index=True)

# Distribusi target
st.subheader("2. Distribusi status")
status_count = (
    df[target_col]
    .value_counts()
    .reindex(["Tepat Waktu", "Telat"], fill_value=0)
    .rename_axis("Status")
    .reset_index(name="Frekuensi")
)
left, right = st.columns([1, 2])
with left:
    st.dataframe(status_count, use_container_width=True, hide_index=True)
with right:
    st.bar_chart(status_count.set_index("Status"))

# Tabel frekuensi fitur-kategori menurut status
st.subheader("3. Tabel frekuensi fitur dan kategori")
rows = []
for fitur in fitur_cols:
    for kategori in df[fitur].drop_duplicates():
        rows.append({
            "Fitur": fitur,
            "Kategori": kategori,
            "Tepat_Waktu": int(
                ((df[fitur] == kategori) & (df[target_col] == "Tepat Waktu")).sum()
            ),
            "Terlambat": int(
                ((df[fitur] == kategori) & (df[target_col] == "Telat")).sum()
            )
        })

tabel_frekuensi = pd.DataFrame(rows)
st.dataframe(tabel_frekuensi, use_container_width=True, hide_index=True)

# Prediksi
st.subheader("4. Prediksi status mahasiswa")
st.write("Pilih karakteristik mahasiswa pada panel berikut.")

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)

    with col1:
        cuaca = st.selectbox("Cuaca", options=sorted(df["Cuaca"].unique()))
        jarak = st.selectbox("Jarak", options=sorted(df["Jarak"].unique()))

    with col2:
        bangun = st.selectbox("Waktu bangun", options=sorted(df["Bangun"].unique()))
        transport = st.selectbox("Transportasi", options=sorted(df["Transport"].unique()))

    submitted = st.form_submit_button("Prediksi status", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([{
        "Cuaca": cuaca,
        "Jarak": jarak,
        "Bangun": bangun,
        "Transport": transport
    }])

    input_encoded = encoder_X.transform(input_df[fitur_cols]).astype(int)
    pred_encoded = model.predict(input_encoded)
    pred_status = encoder_y.inverse_transform(pred_encoded)[0]
    probabilities = model.predict_proba(input_encoded)[0]

    st.markdown("### Hasil prediksi")
    if pred_status == "Tepat Waktu":
        st.success(f"Prediksi status: **{pred_status}**")
    else:
        st.warning(f"Prediksi status: **{pred_status}**")

    prob_df = pd.DataFrame({
        "Status": encoder_y.classes_,
        "Probabilitas": probabilities,
        "Persentase": probabilities * 100
    }).sort_values("Probabilitas", ascending=False)

    p1, p2 = st.columns(2)
    for col, (_, row) in zip([p1, p2], prob_df.iterrows()):
        col.metric(str(row["Status"]), f'{row["Persentase"]:.2f}%')

    st.caption("Probabilitas dihitung menggunakan model Categorical Naive Bayes dengan Laplace smoothing (alpha = 1).")

# Penjelasan dan catatan
with st.expander("Tentang metode dan catatan penggunaan"):
    st.markdown(
        """
        **Naive Bayes** mengklasifikasikan data berdasarkan probabilitas kelas
        dengan Teorema Bayes. Aplikasi ini menggunakan **Categorical Naive Bayes**
        karena seluruh fitur berupa kategori.

        - Variabel fitur (X): Cuaca, Jarak, Bangun, dan Transport.
        - Variabel target (Y): Status.
        - Kelas target: Tepat Waktu dan Telat.
        - Smoothing: Laplace smoothing dengan `alpha = 1`.

        **Catatan:** Dataset hanya berisi 12 observasi dan digunakan sebagai
        contoh praktikum. Model dilatih menggunakan seluruh data contoh, sehingga
        hasil prediksi pada aplikasi ini merupakan demonstrasi, bukan ukuran
        akurasi pada data baru. Untuk evaluasi performa, diperlukan data yang
        lebih banyak dan pengujian pada data yang tidak digunakan saat pelatihan.
        """
    )

st.divider()
st.caption("Aplikasi pembelajaran — Klasifikasi Naive Bayes")
