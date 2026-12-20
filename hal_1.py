import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset" / "StudentsPerformance.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

def tampilkan():

    st.title("Exploratory Data Analysis")
    st.write(
        "Eksplorasi dataset Students Performance "
        "sebelum proses clustering."
    )

    df = load_data()

    fitur = [
        "math score",
        "reading score",
        "writing score"
    ]

    st.divider()

    # Informasi dataset
    st.header("Informasi Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Data", len(df))
    col2.metric("Jumlah Atribut", len(df.columns))
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Sampel Data")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Informasi Tipe Data")
    info = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str).values,
        "Non-Null": df.notnull().sum().values
    })
    st.dataframe(info, use_container_width=True)

    st.divider()

    # Statistik deskriptif
    st.header("Statistik Deskriptif")
    st.dataframe(
        df[fitur].describe().round(2),
        use_container_width=True
    )

    st.divider()

    # Distribusi nilai
    st.header("1. Distribusi Nilai Siswa")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for i, kolom in enumerate(fitur):
        sns.histplot(
            df[kolom],
            kde=True,
            bins=15,
            ax=axes[i]
        )
        axes[i].set_title(kolom.title())
        axes[i].set_xlabel("Nilai")
        axes[i].set_ylabel("Frekuensi")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Boxplot
    st.header("2. Distribusi Nilai Berdasarkan Mata Pelajaran")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df[fitur], ax=ax)
    ax.set_ylabel("Nilai")
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Korelasi
    st.header("3. Korelasi Antarvariabel")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.heatmap(
        df[fitur].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Analisis korelasi digunakan untuk melihat "
        "hubungan antarvariabel nilai akademik. "
        "Korelasi tidak menunjukkan hubungan sebab-akibat."
    )
