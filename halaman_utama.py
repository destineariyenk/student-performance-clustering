import streamlit as st
import pandas as pd
from pathlib import Path


def tampilkan():

    # MEMUAT DATASET
    BASE_DIR = Path(__file__).parent
    DATA_PATH = BASE_DIR / "dataset" / "StudentsPerformance.csv"

    df = pd.read_csv(DATA_PATH)

    jumlah_data = len(df)
    jumlah_atribut = len(df.columns)

    # HEADER
    st.title("🎓 Student Performance Clustering")

    st.subheader(
        "Analisis Pengelompokan Performa Akademik Siswa"
    )

    st.write(
        """
        Aplikasi ini bertujuan untuk mengelompokkan siswa
        berdasarkan kemiripan performa akademik pada mata
        pelajaran matematika, membaca, dan menulis.

        Pengelompokan dilakukan menggunakan algoritma
        **K-Means Clustering** untuk mengidentifikasi kelompok
        siswa dengan karakteristik nilai akademik yang serupa.
        """
    )

    st.divider()

    # TENTANG PROYEK
    st.header("Tentang Proyek")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Tujuan")

        st.write(
            """
            Mengidentifikasi kelompok siswa berdasarkan
            kemiripan nilai akademik sehingga dapat diketahui
            karakteristik performa masing-masing kelompok.
            """
        )

    with col2:
        st.subheader("Metode dan Evaluasi")

        st.write(
            """
            - **K-Means Clustering:** metode utama untuk
              mengelompokkan siswa.
            - **Agglomerative Clustering:** metode pembanding
              untuk mengevaluasi hasil pengelompokan.
            - **Silhouette Score:** mengukur kualitas
              pemisahan antarcluster.
            - **PCA:** membantu memvisualisasikan hasil
              clustering dalam dua dimensi.
            """
        )

    st.divider()

    # INFORMASI DATASET
    st.header("Informasi Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Data Siswa",
        f"{jumlah_data:,}"
    )

    col2.metric(
        "Jumlah Atribut Dataset",
        jumlah_atribut
    )

    col3.metric(
        "Fitur Clustering",
        "3"
    )

    st.write(
        """
        Dataset yang digunakan adalah **Students Performance**,
        yang berisi informasi karakteristik siswa serta nilai
        akademik pada tiga mata pelajaran.
        """
    )

    st.subheader("Fitur yang Digunakan")

    fitur = pd.DataFrame({
        "Fitur": [
            "Math Score",
            "Reading Score",
            "Writing Score"
        ],
        "Keterangan": [
            "Nilai mata pelajaran matematika",
            "Nilai mata pelajaran membaca",
            "Nilai mata pelajaran menulis"
        ]
    })

    st.dataframe(
        fitur,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        """
        **Catatan:** Meskipun dataset memiliki 8 atribut,
        proses clustering hanya menggunakan 3 fitur numerik,
        yaitu Math Score, Reading Score, dan Writing Score.
        Atribut lainnya tidak digunakan sebagai input model K-Means.
        """
    )

    st.divider()

    # MODEL FINAL
    st.header("Model yang Digunakan")

    st.write(
        """
        Berdasarkan hasil perbandingan menggunakan Silhouette
        Score, K-Means memperoleh nilai 0.474108, sedangkan
        Agglomerative Clustering memperoleh nilai 0.457312.

        Dengan demikian, K-Means dipilih sebagai model final
        karena menghasilkan nilai Silhouette Score lebih tinggi
        pada pengujian ini.
        """
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Silhouette Score K-Means",
        "0.474108"
    )

    col2.metric(
        "Silhouette Score Agglomerative",
        "0.457312"
    )

    st.success(
        "Model final: K-Means Clustering"
    )

    st.caption(
        "UAS Data Mining | Student Performance Clustering | DAK 100"
    )
