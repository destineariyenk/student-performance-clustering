import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Lokasi file
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset" / "StudentsPerformance.csv"
MODEL_PATH = BASE_DIR / "model_kmeans.pkl"

FITUR = [
    "math score",
    "reading score",
    "writing score"
]


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def tampilkan():

    # MEMUAT DATA DAN MODEL
    df = load_data()
    model = load_model()

    X = df[FITUR]

    # HASIL K-MEANS
    label_kmeans = model.predict(X)

    # STANDARDISASI
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # MODEL PEMBANDING AGGLOMERATIVE
    model_agg = AgglomerativeClustering(n_clusters=2)
    label_agg = model_agg.fit_predict(X_scaled)

    # EVALUASI MODEL
    score_kmeans = silhouette_score(
        X_scaled, label_kmeans
    )

    score_agg = silhouette_score(
        X_scaled, label_agg
    )

    # PROFIL CLUSTER K-MEANS
    df_hasil = df.copy()
    df_hasil["Cluster"] = label_kmeans

    profil = (
        df_hasil.groupby("Cluster")[FITUR]
        .mean()
        .round(2)
    )

    rata_cluster = profil.mean(axis=1)

    cluster_rendah = int(rata_cluster.idxmin())
    cluster_tinggi = int(rata_cluster.idxmax())

    # JUDUL HALAMAN
    st.title("Clustering")

    st.write(
        """
        Halaman ini menampilkan proses pengelompokan performa
        akademik siswa berdasarkan nilai matematika, membaca,
        dan menulis. K-Means digunakan sebagai model utama,
        sedangkan Agglomerative Clustering digunakan sebagai
        metode pembanding.
        """
    )

    st.info(
        """
        **Keterangan Metode:**

        - **K-Means:** model utama untuk mengelompokkan siswa.
        - **Agglomerative Clustering:** model pembanding.
        - **Silhouette Score:** mengukur kualitas pemisahan cluster.
        - **PCA:** membantu menampilkan hasil clustering dalam
          visualisasi dua dimensi.

        Model final yang digunakan untuk prediksi adalah K-Means.
        """
    )

    st.divider()

    # 1. PREDIKSI SISWA BARU
    st.header("1. Prediksi Cluster Siswa Baru")

    st.write(
        """
        Masukkan nilai matematika, membaca, dan menulis seorang
        siswa untuk mengetahui kelompok performa akademik yang
        paling mirip berdasarkan model K-Means yang telah dilatih.
        """
    )

    st.caption(
        "Masukkan setiap nilai dalam rentang 0 sampai 100."
    )

    with st.form("form_prediksi"):

        col1, col2, col3 = st.columns(3)

        with col1:
            math = st.number_input(
                "Math Score",
                value=70,
                step=1
            )

        with col2:
            reading = st.number_input(
                "Reading Score",
                value=75,
                step=1
            )

        with col3:
            writing = st.number_input(
                "Writing Score",
                value=72,
                step=1
            )

        submit = st.form_submit_button(
            "🔍 Prediksi Cluster",
            type="primary",
            use_container_width=True
        )

    if submit:

        nilai = [math, reading, writing]

        # VALIDASI INPUT
        if any(v < 0 or v > 100 for v in nilai):

            st.warning(
                """
                Input tidak valid! Semua nilai harus berada
                dalam rentang 0 sampai 100.
                Silakan periksa kembali nilai yang dimasukkan.
                """
            )

        else:

            data_baru = pd.DataFrame({
                "math score": [math],
                "reading score": [reading],
                "writing score": [writing]
            })

            hasil = int(model.predict(data_baru)[0])

            st.subheader("Hasil Prediksi")

            st.metric(
                "Cluster Siswa",
                f"Cluster {hasil}"
            )

            if hasil == cluster_tinggi:

                st.success(
                    f"Siswa masuk Cluster {hasil}, yaitu kelompok "
                    "dengan rata-rata performa akademik relatif "
                    "lebih tinggi."
                )

            elif hasil == cluster_rendah:

                st.warning(
                    f"Siswa masuk Cluster {hasil}, yaitu kelompok "
                    "dengan rata-rata performa akademik relatif "
                    "lebih rendah."
                )

            st.write("Data yang diproses oleh model:")

            st.dataframe(
                data_baru,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Hasil clustering menunjukkan kelompok siswa "
                "yang memiliki karakteristik nilai akademik serupa "
                "berdasarkan data yang telah digunakan untuk "
                "melatih model K-Means."
            )

    st.divider()

    # 2. EVALUASI PEMILIHAN MODEL
    st.header("2. Evaluasi Pemilihan Model")

    st.write(
        """
        Evaluasi dilakukan menggunakan Silhouette Score untuk
        mengetahui kualitas pemisahan antarcluster. Semakin
        tinggi nilainya, semakin baik pemisahan cluster yang
        dihasilkan.
        """
    )

    perbandingan = pd.DataFrame({
        "Model": [
            "K-Means",
            "Agglomerative Clustering"
        ],
        "Jumlah Cluster": [2, 2],
        "Silhouette Score": [
            score_kmeans,
            score_agg
        ]
    })

    st.dataframe(
        perbandingan.round(6),
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    col1.metric("K-Means", f"{score_kmeans:.6f}")
    col2.metric("Agglomerative", f"{score_agg:.6f}")

    if score_kmeans > score_agg:

        st.success(
            """
            K-Means memperoleh Silhouette Score lebih tinggi
            dibandingkan Agglomerative Clustering sehingga
            dipilih sebagai model final.
            """
        )

    elif score_kmeans < score_agg:

        st.warning(
            """
            Agglomerative Clustering memperoleh Silhouette
            Score lebih tinggi pada pengujian ini. K-Means
            tetap digunakan sebagai model final sesuai
            rancangan proyek, tetapi bukan model dengan
            skor evaluasi tertinggi.
            """
        )

    else:

        st.info(
            "Kedua model memperoleh Silhouette Score yang sama."
        )

    st.divider()

    # 3. HASIL CLUSTERING K-MEANS
    st.header("3. Hasil Clustering K-Means")

    st.write(
        """
        K-Means mengelompokkan siswa ke dalam dua cluster
        berdasarkan kemiripan nilai matematika, membaca,
        dan menulis.
        """
    )

    jumlah_cluster = (
        df_hasil["Cluster"]
        .value_counts()
        .sort_index()
    )

    col1, col2 = st.columns(2)

    for i, (cluster, jumlah) in enumerate(jumlah_cluster.items()):
        if i == 0:
            col1.metric(f"Cluster {cluster}", int(jumlah))
        else:
            col2.metric(f"Cluster {cluster}", int(jumlah))

    st.subheader("Sampel Hasil Pengelompokan")

    st.dataframe(
        df_hasil.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        """
        Nomor cluster merupakan identitas kelompok,
        bukan urutan peringkat siswa.
        """
    )

    st.divider()

    # 4. KARAKTERISTIK SETIAP CLUSTER
    st.header("4. Karakteristik Setiap Cluster")

    st.write(
        """
        Tabel berikut menunjukkan rata-rata nilai setiap mata
        pelajaran pada masing-masing cluster. Nilai tersebut
        digunakan untuk memahami karakteristik kelompok siswa.
        """
    )

    st.dataframe(
        profil,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    col1.info(
        f"Cluster {cluster_rendah}: memiliki rata-rata "
        "nilai akademik relatif lebih rendah."
    )

    col2.success(
        f"Cluster {cluster_tinggi}: memiliki rata-rata "
        "nilai akademik relatif lebih tinggi."
    )

    st.caption(
        """
        Kategori tersebut merupakan interpretasi berdasarkan
        rata-rata tiga nilai, bukan penilaian kelulusan siswa.
        """
    )

    st.divider()

    # 5. VISUALISASI HASIL CLUSTERING
    st.header("5. Visualisasi Hasil Clustering")

    st.write(
        """
        PCA (Principal Component Analysis) digunakan untuk
        menyederhanakan tiga fitur nilai menjadi dua komponen
        agar hasil pengelompokan dapat divisualisasikan dalam
        bentuk grafik dua dimensi.
        """
    )

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    hasil_pca = pd.DataFrame({
        "Komponen 1": X_pca[:, 0],
        "Komponen 2": X_pca[:, 1],
        "Cluster": label_kmeans
    })

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=hasil_pca,
        x="Komponen 1",
        y="Komponen 2",
        hue="Cluster",
        palette="viridis",
        ax=ax
    )

    ax.set_title("Visualisasi Clustering K-Means")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        f"Total variansi yang dijelaskan PCA: "
        f"{pca.explained_variance_ratio_.sum():.2%}"
    )
