import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

st.set_page_config(page_title="Dashboard Analisis Perceraian PN Bitung", layout="wide")

st.title("📊 Dashboard Analisis Klaster Perkara Perceraian")
st.write("Analisis menggunakan Algoritma K-Means (K=3) untuk mengelompokkan perkara cepat, sedang, dan kompleks.")

# Load Data
@st.cache_data
def load_data():
    return pd.read_csv("hasilcluster.csv")

df = load_data()

# Sidebar Navigation
st.sidebar.header("Navigasi Dashboard")
menu = st.sidebar.radio(
    "Pilih Menu:",
    ["Ringkasan Data", "Visualisasi", "Heatmap Korelasi", "Radar Chart", "3D Scatter", "Insight Otomatis"],
)

# Tentukan Rata-Rata per Cluster
cluster_mean = df.groupby("Cluster")[["Lama Proses", "Jumlah Sidang"]].mean()

# Mengurutkan cluster berdasarkan tingkat kesulitan (Lama Proses)
cluster_order = cluster_mean.sort_values("Lama Proses")
cluster_mapping = {}

cluster_mapping[cluster_order.index[0]] = "Perkara Cepat"
if len(cluster_order) == 3:
    cluster_mapping[cluster_order.index[1]] = "Perkara Sedang"
cluster_mapping[cluster_order.index[-1]] = "Perkara Kompleks"

# =============================
# MENU 1: RINGKASAN DATA
# =============================
if menu == "Ringkasan Data":
    st.subheader("📌 Ringkasan Dataset")
    st.dataframe(df.head())

    st.write("### Jumlah Perkara per Cluster")
    st.bar_chart(df["Cluster"].value_counts())

    st.write("### Rata-rata Variabel per Cluster")
    st.dataframe(cluster_mean)

    st.write("### Kategori Cluster:")
    for c, label in cluster_mapping.items():
        st.write(f"- Cluster {c} → **{label}**")

# =============================
# MENU 2: VISUALISASI
# =============================
elif menu == "Visualisasi":
    st.subheader("Scatter Plot: Lama Proses vs Jumlah Sidang")
    fig = plt.figure(figsize=(10, 5))
    sns.scatterplot(data=df, x="Lama Proses", y="Jumlah Sidang", hue="Cluster", palette="viridis")
    st.pyplot(fig)

    st.subheader("Distribusi Lama Proses per Cluster")
    fig2 = plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x="Cluster", y="Lama Proses", palette="Set2")
    st.pyplot(fig2)

# =============================
# MENU 3: HEATMAP
# =============================
elif menu == "Heatmap Korelasi":
    st.subheader("🔍 Heatmap Korelasi Variabel")
    fig3 = plt.figure(figsize=(8, 6))
    sns.heatmap(df[["Lama Proses", "Jumlah Sidang", "Status Putusan Encoded", "Cluster"]].corr(), annot=True, cmap="coolwarm")
    st.pyplot(fig3)

# =============================
# MENU 4: RADAR CHART
# =============================
elif menu == "Radar Chart":
    st.subheader("📡 Radar Chart Perbandingan Cluster")

    categories = ["Lama Proses", "Jumlah Sidang", "Status Putusan Encoded"]
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig4 = plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)

    for cluster in cluster_mean.index:
        values = cluster_mean.loc[cluster].tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=f"Cluster {cluster} ({cluster_mapping.get(cluster,'')})")
        ax.fill(angles, values, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    st.pyplot(fig4)

# =============================
# MENU 5: 3D SCATTER
# =============================
elif menu == "3D Scatter":
    st.subheader("📍 3D Scatter Plot")

    fig5 = px.scatter_3d(
        df,
        x="Lama Proses",
        y="Jumlah Sidang",
        z="Status Putusan Encoded",
        color="Cluster",
        title="3D Scatter Plot Cluster Perkara",
        height=600
    )
    st.plotly_chart(fig5, use_container_width=True)

# =============================
# MENU 6: INSIGHT OTOMATIS
# =============================
elif menu == "Insight Otomatis":
    st.subheader("🤖 Insight Otomatis Berdasarkan Hasil Clustering")

    st.write("### ✅ Kategori Cluster Berdasarkan Lama Proses")
    for c, label in cluster_mapping.items():
        st.write(f"- Cluster {c} → **{label}**")

    st.write("---")

    # Cluster Cepat
    fastest = cluster_order.index[0]
    st.write(f"### 🚀 Cluster Paling Cepat (Cluster {fastest})")
    st.dataframe(cluster_mean.loc[[fastest]])

    # Cluster Sedang
    if len(cluster_order) == 3:
        middle = cluster_order.index[1]
        st.write(f"### ⚖️ Cluster Sedang (Cluster {middle})")
        st.dataframe(cluster_mean.loc[[middle]])

    # Cluster Kompleks
    slowest = cluster_order.index[-1]
    st.write(f"### 🧱 Cluster Paling Kompleks (Cluster {slowest})")
    st.dataframe(cluster_mean.loc[[slowest]])

    st.write("---")
    st.write("Insight ini dihitung berdasarkan rata-rata *Lama Proses* dan *Jumlah Sidang* dari hasil clustering K-Means.")
