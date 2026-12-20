import streamlit as st
import halaman_utama
import hal_1
import hal_2

st.set_page_config(
    page_title="Student Performance Clustering",
    page_icon="🎓",
    layout="wide"
)

st.sidebar.title("🎓 Student Performance")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigasi",
    [
        "🏠 Halaman Utama",
        "🔍 EDA",
        "📊 Clustering"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("UAS Data Mining")
st.sidebar.markdown("**DAK 100**")

if menu == "🏠 Halaman Utama":
    halaman_utama.tampilkan()

elif menu == "🔍 EDA":
    hal_1.tampilkan()

elif menu == "📊 Clustering":
    hal_2.tampilkan()
