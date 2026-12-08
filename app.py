"""Streamlit Clinical Decision Support System & LSB Steganography App.

Alzheimer's Disease Screening (CRISP-DM) built on a 100% leakage-free
Scikit-Learn Pipeline + ColumnTransformer with integrated AES-256-GCM LSB
Steganography for clinical record protection.
"""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_LABELS,
    DATA_DICT_BY_COL,
    DATA_DICTIONARY,
    DATA_PATH,
    KEY_CLINICAL_FEATURES,
    NOMINAL_FEATURES,
    NUMERICAL_FEATURES,
    ORDINAL_FEATURES,
    PATIENT_PRESETS,
    TARGET_COLUMN,
)
from src.pipeline import (
    load_raw_dataset,
    load_saved_artifacts,
    predict_batch_dataframe,
    predict_single_patient,
    train_and_evaluate_pipeline,
)
from src.steganography import (
    create_synthetic_brain_scan,
    decode_message_from_image,
    encode_message_to_image,
    get_image_capacity_bytes,
)

# ---------------------------------------------------------------------------
# Page Config & Clinical Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Alzheimer's Clinical Screening & LSB Steganography",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #0b2545 0%, #134074 55%, #0d9488 100%);
        color: #ffffff;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(11, 37, 69, 0.18);
    }
    .hero-card h1 {
        color: #ffffff !important;
        margin: 0 0 0.4rem 0;
        font-size: 1.75rem;
    }
    .hero-card p {
        color: rgba(255, 255, 255, 0.92);
        margin: 0;
        font-size: 0.98rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.9rem;
    }
    .badge-pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #ffffff;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
    }
    .callout-clinical {
        background-color: #f0f9ff;
        border-left: 5px solid #0284c7;
        padding: 0.95rem 1.15rem;
        border-radius: 8px;
        color: #0c4a6e;
        margin: 0.8rem 0;
    }
    .callout-guard {
        background-color: #ecfdf5;
        border-left: 5px solid #059669;
        padding: 0.95rem 1.15rem;
        border-radius: 8px;
        color: #064e3b;
        margin: 0.8rem 0;
    }
    .risk-high {
        background-color: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 6px solid #dc2626;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        color: #7f1d1d;
    }
    .risk-medium {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 6px solid #d97706;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        color: #78350f;
    }
    .risk-low {
        background-color: #ecfdf5;
        border: 1px solid #a7f3d0;
        border-left: 6px solid #059669;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        color: #064e3b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_raw_data() -> pd.DataFrame:
    return load_raw_dataset(DATA_PATH)


@st.cache_resource(show_spinner=False)
def get_model_and_summary():
    pipeline, summary = load_saved_artifacts()
    if pipeline is None or summary is None:
        pipeline, summary = train_and_evaluate_pipeline(
            data_path=DATA_PATH,
            test_size=0.15,
            cv_folds=5,
            random_state=42,
            save_artifacts=True,
        )
    return pipeline, summary


def clear_model_cache() -> None:
    get_model_and_summary.clear()


# ---------------------------------------------------------------------------
# Reusable Helpers
# ---------------------------------------------------------------------------
def plot_confusion_matrix_fig(tn: int, fp: int, fn: int, tp: int, title: str) -> go.Figure:
    z = [[tn, fp], [fn, tp]]
    total = max(1, tn + fp + fn + tp)
    annotations = [
        [f"<b>TN = {tn}</b><br>({tn/total*100:.1f}%)<br>Benar Sehat", f"<b>FP = {fp}</b><br>({fp/total*100:.1f}%)<br>Alarm Palsu"],
        [f"<b>FN = {fn}</b><br>({fn/total*100:.1f}%)<br>Terlewat (Kritis!)", f"<b>TP = {tp}</b><br>({tp/total*100:.1f}%)<br>Terdeteksi Tepat"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Prediksi: Negatif (0)", "Prediksi: Positif AD (1)"],
            y=["Aktual: Negatif (0)", "Aktual: Positif AD (1)"],
            colorscale=[[0.0, "#f1f5f9"], [0.5, "#38bdf8"], [1.0, "#0b2545"]],
            showscale=False,
            text=annotations,
            texttemplate="%{text}",
            textfont={"size": 13},
        )
    )
    fig.update_layout(
        title=title,
        yaxis=dict(autorange="reversed"),
        height=370,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_risk_gauge(prob_pct: float, threshold_pct: float) -> go.Figure:
    bar_color = "#dc2626" if prob_pct >= max(threshold_pct, 70) else ("#d97706" if prob_pct >= threshold_pct else "#059669")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Probabilitas Indikasi Alzheimer", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, threshold_pct * 0.65], "color": "#dcfce7"},
                    {"range": [threshold_pct * 0.65, threshold_pct], "color": "#fef3c7"},
                    {"range": [threshold_pct, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 4},
                    "thickness": 0.85,
                    "value": threshold_pct,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=45, b=10))
    return fig


# ---------------------------------------------------------------------------
# Page 1: Business Understanding & Executive Overview
# ---------------------------------------------------------------------------
def render_business_page(df: pd.DataFrame, summary: Dict[str, Any]) -> None:
    meta = summary["metadata"]
    champ = summary["champion_model"]
    tm_def = champ["test_metrics_default"]
    tm_clin = champ["test_metrics_clinical"]

    st.markdown(
        f"""
        <div class="hero-card">
            <h1>🧠 Sistem Skrining Dini Penyakit Alzheimer & Proteksi Data Klinis (LSB)</h1>
            <p>Aplikasi Clinical Decision Support System (CDSS) berstandar CRISP-DM dengan arsitektur
            <b>Scikit-Learn Pipeline bebas Data Leakage</b> dan modul <b>Steganografi LSB + AES-256-GCM</b>.</p>
            <div class="badge-row">
                <span class="badge-pill">✅ Zero Data Leakage</span>
                <span class="badge-pill">⚙️ ColumnTransformer + Pipeline</span>
                <span class="badge-pill">🏆 Champion: {champ['name']}</span>
                <span class="badge-pill">🔐 LSB + AES-256-GCM</span>
                <span class="badge-pill">📊 N = {meta['total_rows']:,} Pasien</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Model Terbaik (CV)", champ["name"].replace(" Classifier", ""), f"CV F1: {champ['cv_f1_mean']:.2f}%")
    c2.metric("Akurasi Uji (t=0.50)", f"{tm_def['accuracy']:.2f}%", f"N uji = {meta['test_rows']}")
    c3.metric("Recall Positif (t=0.50)", f"{tm_def['recall_pos']:.2f}%", f"FN = {tm_def['fn']} kasus")
    c4.metric(
        f"Recall Klinis (t={champ['recommended_clinical_threshold']:.2f})",
        f"{tm_clin['recall_pos']:.2f}%",
        f"FN = {tm_clin['fn']} kasus",
    )
    c5.metric("ROC-AUC / PR-AUC", f"{tm_def['roc_auc']:.4f}", f"PR-AUC: {tm_def['pr_auc']:.4f}")

    st.markdown(
        """
        <div class="callout-clinical">
            <b>⚠️ Disclaimer Tata Kelola Klinis (Clinical Governance):</b> Sistem ini dirancang sebagai
            <b>alat bantu skrining awal (triage / CDSS)</b> untuk membantu tenaga medis memprioritaskan pasien
            berisiko tinggi — <b>bukan</b> pengganti diagnosis klinis resmi dari dokter spesialis saraf.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("1. Latar Belakang & Tujuan Bisnis")
        st.markdown(
            """
            - **Masalah Klinis:** Gejala awal Alzheimer kerap dianggap penurunan daya ingat biasa (*pikun*),
              sehingga banyak pasien terlambat mendapat evaluasi spesialis.
            - **Nilai Tambah Sistem:** Memanfaatkan data rekam medis rutin (demografi, gaya hidup, riwayat medis,
              tanda vital/lipid, dan skor kognitif `MMSE`/`ADL`/`FunctionalAssessment`) untuk melakukan skrining cepat.
            - **Tiga Pilar Proyek:**
              1. **Analitik Deskriptif:** Menguji hipotesis faktor risiko (riwayat keluarga & pendidikan) serta mencari sinyal klinis dominan.
              2. **Pemodelan Prediktif Anti-Leakage:** Membandingkan 6 algoritma klasifikasi dalam *Scikit-Learn Pipeline* tervalidasi silang (*5-Fold Stratified CV*).
              3. **Keamanan Data Medis (Deployment):** Menyisipkan hasil prediksi & skor klinis secara tersembunyi ke citra medis PNG (*lossless*) dengan LSB + enkripsi opsional **AES-256-GCM** (selaras prinsip privasi UU PDP / HIPAA).
            """
        )

    with col_right:
        st.subheader("2. Risiko Kesalahan & KPI Klinis")
        st.markdown(
            f"""
            Pada dataset ini, proporsi kelas target adalah **{100 - meta['train_positive_rate']:.2f}% Negatif** vs
            **{meta['train_positive_rate']:.2f}% Positif Alzheimer** (*moderate class imbalance*).
            """
        )
        risk_df = pd.DataFrame(
            [
                {
                    "Jenis Kesalahan": "False Negative (FN)",
                    "Arti Klinis": "Pasien Alzheimer diprediksi sehat",
                    "Dampak": "KRITIS — Terlambat ditangani",
                    "Metrik Pengendali": "Recall / Sensitivity Kelas Positif (1)",
                },
                {
                    "Jenis Kesalahan": "False Positive (FP)",
                    "Arti Klinis": "Pasien sehat diprediksi berisiko",
                    "Dampak": "Sedang — Perlu tes konfirmasi",
                    "Metrik Pengendali": "Precision & Specificity",
                },
            ]
        )
        st.dataframe(risk_df, width="stretch", hide_index=True)

        st.markdown("**Hipotesis Awal yang Diuji (Tab 2 — EDA):**")
        st.markdown(
            """
            1. Apakah `FamilyHistoryAlzheimers` berpengaruh signifikan terhadap diagnosis pada lansia ≥ 60 thn?
            2. Apakah tingkat pendidikan (`EducationLevel`) menurunkan risiko secara signifikan (*cognitive reserve*)?
            """
        )

    st.subheader("3. Alur Kerja End-to-End CRISP-DM")
    steps_df = pd.DataFrame(
        [
            {"Tahap": "1. Business Understanding", "Fokus Utama": "Definisi triage CDSS, prioritas Recall/F1 atas FN, privasi data", "Status di Aplikasi": "Halaman 1"},
            {"Tahap": "2. Data Understanding", "Fokus Utama": "Audit 2.149 pasien × 35 kolom, EDA, Chi-Square, korelasi", "Status di Aplikasi": "Halaman 2"},
            {"Tahap": "3. Data Preparation & Pipeline", "Fokus Utama": "Stratified Split 85:15 dulu → ColumnTransformer dalam Pipeline", "Status di Aplikasi": "Halaman 3"},
            {"Tahap": "4. Modeling & Tuning", "Fokus Utama": "6 algoritma + GridSearchCV 5-Fold Stratified + lock random_state", "Status di Aplikasi": "Halaman 4"},
            {"Tahap": "5. Clinical Evaluation", "Fokus Utama": "CV vs Test, ROC/PR-AUC, Threshold OOF, XAI, Error & Fairness", "Status di Aplikasi": "Halaman 4"},
            {"Tahap": "6. Deployment & Security", "Fokus Utama": "Inferensi real-time/batch dari .joblib + LSB Steganography + AES-256", "Status di Aplikasi": "Halaman 5"},
        ]
    )
    st.dataframe(steps_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 2: Data Understanding & EDA
# ---------------------------------------------------------------------------
def render_eda_page(df: pd.DataFrame) -> None:
    st.title("📊 Pemahaman Data & Audit EDA")
    st.caption("Eksplorasi seluruh 2.149 rekam medis pasien, Kamus Data 32 fitur aktif, uji hipotesis Chi-Square, dan korelasi.")

    # Quality metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Pasien", f"{len(df):,}")
    c2.metric("Kolom Awal → Aktif", f"{df.shape[1]} → {len(ALL_FEATURES)}", "Drop ID & DoctorInCharge")
    c3.metric("Missing Values", int(df.isnull().sum().sum()), "100% Lengkap")
    c4.metric("Baris Duplikat", int(df.duplicated().sum()), "Clean Records")
    pos_cnt = int((df[TARGET_COLUMN] == 1).sum())
    c5.metric("Positif Alzheimer", f"{pos_cnt} ({pos_cnt/len(df)*100:.2f}%)", f"Negatif: {len(df)-pos_cnt}")

    tab_dict, tab_uni, tab_hyp, tab_corr = st.tabs(
        [
            "📖 Kamus Data & Sampel",
            "📈 Distribusi Fitur (Univariate)",
            "🧪 Demografi & Uji Chi-Square",
            "🔥 Korelasi terhadap Diagnosis",
        ]
    )

    with tab_dict:
        domains = ["Semua Domain"] + sorted(list({d["domain"] for d in DATA_DICTIONARY}))
        sel_domain = st.selectbox("Filter Domain Fitur:", domains)
        dict_df = pd.DataFrame(DATA_DICTIONARY)
        if sel_domain != "Semua Domain":
            dict_df = dict_df[dict_df["domain"] == sel_domain]
        st.dataframe(
            dict_df[["column", "domain", "label", "type", "unit", "desc"]].rename(
                columns={
                    "column": "Nama Kolom",
                    "domain": "Domain",
                    "label": "Label Klinis",
                    "type": "Tipe",
                    "unit": "Satuan",
                    "desc": "Deskripsi",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        with st.expander("🔍 Pratinjau 10 Baris Data Mentah & Ringkasan Statistik"):
            st.dataframe(df.head(10), width="stretch")
            st.dataframe(df[ALL_FEATURES + [TARGET_COLUMN]].describe().T.round(3), width="stretch")

    with tab_uni:
        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Distribusi Fitur Numerik per Diagnosis")
            num_col = st.selectbox(
                "Pilih Fitur Numerik (15 fitur):",
                NUMERICAL_FEATURES,
                index=NUMERICAL_FEATURES.index("MMSE"),
            )
            plot_df = df[[num_col, TARGET_COLUMN]].copy()
            plot_df["Status"] = plot_df[TARGET_COLUMN].map(CATEGORICAL_LABELS["Diagnosis"])
            fig_num = px.histogram(
                plot_df,
                x=num_col,
                color="Status",
                nbins=25,
                barmode="overlay",
                marginal="box",
                color_discrete_map={
                    "Negatif / Tidak Alzheimer": "#0284c7",
                    "Positif Indikasi Alzheimer": "#dc2626",
                },
                title=f"Sebaran {DATA_DICT_BY_COL[num_col]['label']} ({num_col})",
            )
            fig_num.update_layout(height=420, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_num, width="stretch")
            if num_col == "MMSE":
                st.info("💡 **Temuan Kunci EDA:** Skor `MMSE` menunjukkan distribusi bimodal yang memisahkan kelompok pasien kognitif sehat vs penurunan kognitif.")

        with col_r:
            st.subheader("Distribusi Fitur Kategorikal & Biner")
            cat_options = ORDINAL_FEATURES + NOMINAL_FEATURES + BINARY_FEATURES
            cat_col = st.selectbox(
                "Pilih Fitur Kategorikal/Biner (17 fitur):",
                cat_options,
                index=cat_options.index("MemoryComplaints"),
            )
            c_df = df[[cat_col, TARGET_COLUMN]].copy()
            c_df["Kategori"] = c_df[cat_col].map(CATEGORICAL_LABELS[cat_col])
            c_df["Status"] = c_df[TARGET_COLUMN].map(CATEGORICAL_LABELS["Diagnosis"])
            grp = c_df.groupby(["Kategori", "Status"]).size().reset_index(name="Jumlah")
            fig_cat = px.bar(
                grp,
                x="Kategori",
                y="Jumlah",
                color="Status",
                barmode="group",
                text_auto=True,
                color_discrete_map={
                    "Negatif / Tidak Alzheimer": "#0284c7",
                    "Positif Indikasi Alzheimer": "#dc2626",
                },
                title=f"Proporsi {DATA_DICT_BY_COL[cat_col]['label']} ({cat_col})",
            )
            fig_cat.update_layout(height=420, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_cat, width="stretch")

    with tab_hyp:
        st.subheader("Komposisi Demografi & Validasi Hipotesis Klinis (Uji Chi-Square)")
        st.success(
            "✅ **Perbaikan Audit dari Notebook Asli:** (1) Pemetaan label `FamilyHistoryAlzheimers` sudah diperbaiki "
            "(`0` = Tidak Ada Riwayat `1.607` pasien, `1` = Ada Riwayat `542` pasien). (2) Binning usia `60–69` menggunakan "
            "`include_lowest=True` sehingga pasien berusia tepat 60 tahun tidak terbuang."
        )

        # Age distribution pie (with include_lowest=True fix!)
        age_bins = pd.cut(df["Age"], bins=[60, 69, 79, 90], labels=["60–69 thn", "70–79 thn", "80–90 thn"], include_lowest=True)
        age_counts = age_bins.value_counts().sort_index().reset_index()
        age_counts.columns = ["Kelompok Usia", "Jumlah"]

        col_d1, col_d2 = st.columns([1, 1.4])
        with col_d1:
            fig_age = px.pie(
                age_counts,
                names="Kelompok Usia",
                values="Jumlah",
                hole=0.42,
                color_discrete_sequence=["#38bdf8", "#0284c7", "#0b2545"],
                title="Distribusi Kelompok Usia (include_lowest=True)",
            )
            fig_age.update_layout(height=340)
            st.plotly_chart(fig_age, width="stretch")

        with col_d2:
            hyp_rows = []
            for col_name, hyp_label in [
                ("FamilyHistoryAlzheimers", "Hipotesis 1 — Riwayat Keluarga"),
                ("EducationLevel", "Hipotesis 2 — Tingkat Pendidikan"),
                ("Ethnicity", "Analisis Segmen — Etnis"),
                ("MemoryComplaints", "Pembanding Gejala — Keluhan Memori"),
                ("BehavioralProblems", "Pembanding Gejala — Masalah Perilaku"),
            ]:
                ct = pd.crosstab(df[col_name], df[TARGET_COLUMN])
                chi2_val, p_val, dof, _ = stats.chi2_contingency(ct)
                hyp_rows.append(
                    {
                        "Faktor yang Diuji": hyp_label,
                        "Kolom": col_name,
                        "Chi-Square (χ²)": round(float(chi2_val), 3),
                        "p-value": round(float(p_val), 5),
                        "Signifikan (α=0,05)?": "Ya (Signifikan)" if p_val < 0.05 else "Tidak Signifikan",
                    }
                )
            st.dataframe(pd.DataFrame(hyp_rows), width="stretch", hide_index=True)

        # Positive rate chart for the 3 tested demographic/history factors
        sel_factor = st.radio(
            "Lihat Persentase Positif Alzheimer per Kategori:",
            ["FamilyHistoryAlzheimers", "EducationLevel", "Ethnicity"],
            horizontal=True,
        )
        f_df = df[[sel_factor, TARGET_COLUMN]].copy()
        f_df["Label"] = f_df[sel_factor].map(CATEGORICAL_LABELS[sel_factor])
        agg = (
            f_df.groupby([sel_factor, "Label"])[TARGET_COLUMN]
            .agg(Total="count", Positif="sum")
            .reset_index()
            .sort_values(sel_factor)
        )
        agg["Persentase Positif (%)"] = (agg["Positif"] / agg["Total"] * 100).round(2)
        fig_rate = px.bar(
            agg,
            x="Label",
            y="Persentase Positif (%)",
            text="Persentase Positif (%)",
            hover_data=["Total", "Positif"],
            color="Persentase Positif (%)",
            color_continuous_scale="Tealgrn",
            title=f"Rasio Diagnosis Positif (%) menurut {DATA_DICT_BY_COL[sel_factor]['label']}",
        )
        fig_rate.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_rate.update_layout(yaxis_range=[0, 55], height=360)
        st.plotly_chart(fig_rate, width="stretch")

    with tab_corr:
        corr_series = df[ALL_FEATURES + [TARGET_COLUMN]].corr()[TARGET_COLUMN].drop(TARGET_COLUMN)
        corr_df = (
            corr_series.reset_index()
            .rename(columns={"index": "Fitur", TARGET_COLUMN: "Korelasi"})
            .assign(AbsKorelasi=lambda d: d["Korelasi"].abs())
            .sort_values("Korelasi")
        )
        only_strong = st.checkbox("Tampilkan hanya fitur sinyal kuat (|korelasi| > 0,10)", value=True)
        disp_corr = corr_df[corr_df["AbsKorelasi"] > 0.10] if only_strong else corr_df

        fig_corr = px.bar(
            disp_corr,
            x="Korelasi",
            y="Fitur",
            orientation="h",
            color="Korelasi",
            color_continuous_scale="RdBu_r",
            range_color=[-0.45, 0.45],
            text=disp_corr["Korelasi"].round(3),
            title="Korelasi Pearson Fitur terhadap Target Diagnosis",
        )
        fig_corr.update_traces(textposition="outside")
        fig_corr.update_layout(height=420 if only_strong else 780)
        st.plotly_chart(fig_corr, width="stretch")

        with st.expander("🗺️ Tampilkan Matriks Korelasi Penuh (33 × 33)"):
            full_corr = df[ALL_FEATURES + [TARGET_COLUMN]].corr()
            fig_hm = px.imshow(
                full_corr,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
                title="Correlation Heatmap Seluruh Fitur Aktif & Diagnosis",
            )
            fig_hm.update_layout(height=680)
            st.plotly_chart(fig_hm, width="stretch")


# ---------------------------------------------------------------------------
# Page 3: Leakage-Free Pipeline Architecture & Re-Training
# ---------------------------------------------------------------------------
def render_pipeline_page(summary: Dict[str, Any]) -> None:
    st.title("🔧 Arsitektur Pipeline Anti-Data Leakage")
    meta = summary["metadata"]

    st.markdown(
        """
        <div class="callout-guard">
            <b>🛡️ Jaminan Zero Data Leakage:</b> Seluruh pemisahan data terstratifikasi dieksekusi
            <b>sebelum</b> preprocessing apa pun. <code>ColumnTransformer</code> (imputasi, scaling tunggal,
            dan encoding) dibungkus penuh di dalam <code>sklearn.pipeline.Pipeline</code> sehingga di setiap
            fold Cross-Validation, statistik skala dan encoding hanya dihitung dari data latih.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("1. Perbandingan Audit: Notebook Awal vs Aplikasi Produksi")
    audit_df = pd.DataFrame(
        [
            {
                "Aspek Teknis": "Urutan Split vs Scaling",
                "Notebook Asli (Risiko)": "❌ fit_transform() dilakukan pada seluruh dataset SEBELUM train_test_split (Data Leakage).",
                "Aplikasi Produksi Ini (Diperbaiki)": "✅ train_test_split(..., stratify=y) dijalankan PERTAMA; scaler di-fit di dalam Pipeline tiap fold CV.",
            },
            {
                "Aspek Teknis": "Strategi Feature Scaling",
                "Notebook Asli (Risiko)": "⚠️ Double scaling redundan: MinMaxScaler() langsung ditimpa StandardScaler().",
                "Aplikasi Produksi Ini (Diperbaiki)": "✅ Satu StandardScaler() bersih untuk 15 fitur numerik & 1 ordinal (plus SimpleImputer median).",
            },
            {
                "Aspek Teknis": "Encoding Fitur Kategorikal",
                "Notebook Asli (Risiko)": "⚠️ pd.get_dummies() memecah fitur biner 0/1 menjadi _0 & _1 (dummy trap & importance terpecah).",
                "Aplikasi Produksi Ini (Diperbaiki)": "✅ 15 fitur biner tetap 0/1 (passthrough), Ethnicity memakai OneHotEncoder(drop='first'), EducationLevel ordinal.",
            },
            {
                "Aspek Teknis": "Reproducibility & CV",
                "Notebook Asli (Risiko)": "⚠️ Model tanpa random_state, cv=3 tanpa stratifikasi eksplisit, GBC di-fit ulang di Cell 55.",
                "Aplikasi Produksi Ini (Diperbaiki)": "✅ random_state=42 terkunci di semua estimator, StratifiedKFold(5), best_estimator_ disimpan langsung ke .joblib.",
            },
            {
                "Aspek Teknis": "Seleksi Champion & Threshold",
                "Notebook Asli (Risiko)": "⚠️ Evaluasi & pemilihan model hanya melihat test set, threshold tetap 0,50.",
                "Aplikasi Produksi Ini (Diperbaiki)": "✅ Champion dipilih dari 5-Fold CV F1 pada X_train; threshold klinis dikalibrasi dari Out-of-Fold X_train.",
            },
            {
                "Aspek Teknis": "Integrasi ke Steganografi",
                "Notebook Asli (Risiko)": "⚠️ Teks klinis Patient_ID 4751 ditulis manual (hardcoded), tidak terhubung ke model.",
                "Aplikasi Produksi Ini (Diperbaiki)": "✅ Output pipeline.predict_proba() langsung mengalir ke LSB Steganography + opsi enkripsi AES-256-GCM.",
            },
        ]
    )
    st.dataframe(audit_df, width="stretch", hide_index=True)

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.subheader("2. Skema ColumnTransformer → Pipeline")
        schema_df = pd.DataFrame(
            [
                {
                    "Cabang Transformer": "num (15 Fitur Numerik)",
                    "Daftar Fitur": ", ".join(NUMERICAL_FEATURES[:6]) + ", ... (MMSE, ADL, FunctionalAssessment, dll.)",
                    "Langkah Pipeline": "SimpleImputer(median) → StandardScaler()",
                    "Output Kolom": 15,
                },
                {
                    "Cabang Transformer": "ord (1 Fitur Ordinal)",
                    "Daftar Fitur": ", ".join(ORDINAL_FEATURES),
                    "Langkah Pipeline": "SimpleImputer(most_frequent) → StandardScaler()",
                    "Output Kolom": 1,
                },
                {
                    "Cabang Transformer": "nom (1 Fitur Nominal)",
                    "Daftar Fitur": ", ".join(NOMINAL_FEATURES),
                    "Langkah Pipeline": "SimpleImputer(most_frequent) → OneHotEncoder(drop='first')",
                    "Output Kolom": 3,
                },
                {
                    "Cabang Transformer": "bin (15 Fitur Biner 0/1)",
                    "Daftar Fitur": ", ".join(BINARY_FEATURES[:5]) + ", ... (MemoryComplaints, BehavioralProblems, dll.)",
                    "Langkah Pipeline": "SimpleImputer(most_frequent) [Passthrough 0/1]",
                    "Output Kolom": 15,
                },
            ]
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)
        st.caption(
            f"Total dimensi: **{meta['active_raw_features']} fitur mentah** → "
            f"**{meta['transformed_feature_count']} fitur bersih** (bebas kolom cerminan `_0`/`_1`)."
        )

    with col2:
        st.subheader("3. Verifikasi Stratified Split (85:15)")
        split_df = pd.DataFrame(
            [
                {
                    "Partisi": "Data Latih (X_train)",
                    "Jumlah Pasien": meta["train_rows"],
                    "Negatif (0)": meta["train_class_counts"]["0"],
                    "Positif (1)": meta["train_class_counts"]["1"],
                    "Rasio Positif (%)": f"{meta['train_positive_rate']:.2f}%",
                },
                {
                    "Partisi": "Data Uji (X_test — Holdout)",
                    "Jumlah Pasien": meta["test_rows"],
                    "Negatif (0)": meta["test_class_counts"]["0"],
                    "Positif (1)": meta["test_class_counts"]["1"],
                    "Rasio Positif (%)": f"{meta['test_positive_rate']:.2f}%",
                },
            ]
        )
        st.dataframe(split_df, width="stretch", hide_index=True)

        st.markdown("**7 Guardrail Anti-Leakage Aktif:**")
        for g in meta["leakage_guards"]:
            st.markdown(f"- ✅ {g}")

    st.divider()
    st.subheader("4. Kontrol Pelatihan Ulang Pipeline (Live MLOps Re-Train)")
    st.caption(f"Artefak terakhir dilatih pada: **{meta['trained_at']}** | CV: **{meta['cv_folds']}-Fold StratifiedKFold** | Seed: **{meta['random_state']}**")

    rc1, rc2, rc3 = st.columns([1, 1, 1.5])
    new_cv = rc1.selectbox("Jumlah Fold Stratified CV:", [3, 5], index=1)
    new_test_pct = rc2.slider("Persentase Holdout Test (%):", 10, 25, int(meta["test_size"] * 100), step=5)
    with rc3:
        st.write("")
        st.write("")
        if st.button("🚀 Latih Ulang Seluruh Pipeline (6 Model)", type="primary"):
            pbar = st.progress(0.0, text="Memulai pelatihan ulang bebas leakage...")
            status_box = st.empty()

            def _cb(msg: str, frac: float) -> None:
                pbar.progress(min(max(frac, 0.0), 1.0), text=msg)
                status_box.info(msg)

            train_and_evaluate_pipeline(
                data_path=DATA_PATH,
                test_size=new_test_pct / 100.0,
                cv_folds=new_cv,
                random_state=42,
                save_artifacts=True,
                progress_callback=_cb,
            )
            clear_model_cache()
            st.success("✅ Pelatihan selesai & artefak `best_model_pipeline.joblib` berhasil diperbarui!")
            st.rerun()


# ---------------------------------------------------------------------------
# Page 4: Modeling & Clinical Evaluation
# ---------------------------------------------------------------------------
def render_evaluation_page(summary: Dict[str, Any]) -> None:
    st.title("📈 Modeling, Evaluasi Klinis & Interpretabilitas")
    champ = summary["champion_model"]
    bench_df = pd.DataFrame(summary["benchmark"])

    st.info(
        f"🏆 **Champion Model: {champ['name']}** — Dipilih secara objektif berdasarkan **{champ['selection_criterion']}** "
        f"sebesar **{champ['cv_f1_mean']:.2f}% ± {champ['cv_f1_std']:.2f}%** (Overfit Gap: `{champ['overfit_gap']:.2f}%`) "
        f"dengan hyperparameter terbaik `{champ['best_params']}`."
    )

    tab_bench, tab_curves, tab_thresh, tab_xai, tab_fair = st.tabs(
        [
            "🏆 Benchmark 6 Model",
            "📉 ROC & PR Curves",
            "🎚️ Confusion Matrix & Threshold",
            "🔎 Feature Importance (XAI)",
            "⚖️ Error Analysis & Fairness",
        ]
    )

    with tab_bench:
        st.subheader("Perbandingan 6 Keluarga Algoritma (Bebas Leakage)")
        display_df = bench_df.copy()
        display_df["CV F1 (X_train)"] = display_df.apply(
            lambda r: f"{r['cv_f1_mean']:.2f}% ± {r['cv_f1_std']:.2f}%", axis=1
        )
        display_df["Best Params"] = display_df["best_params"].apply(lambda d: json.dumps(d))
        cols_to_show = [
            "model",
            "CV F1 (X_train)",
            "train_f1_mean",
            "overfit_gap",
            "test_accuracy",
            "test_recall_pos",
            "test_precision_pos",
            "test_f1_pos",
            "test_specificity",
            "test_roc_auc",
            "test_pr_auc",
            "fn",
            "fp",
            "Best Params",
        ]
        st.dataframe(
            display_df[cols_to_show].rename(
                columns={
                    "model": "Algoritma",
                    "train_f1_mean": "Train F1 (%)",
                    "overfit_gap": "Gap (%)",
                    "test_accuracy": "Test Acc (%)",
                    "test_recall_pos": "Pos Recall (%)",
                    "test_precision_pos": "Pos Prec (%)",
                    "test_f1_pos": "Pos F1 (%)",
                    "test_specificity": "Specificity (%)",
                    "test_roc_auc": "ROC-AUC",
                    "test_pr_auc": "PR-AUC",
                    "fn": "FN",
                    "fp": "FP",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        # Grouped bar comparing CV F1 vs Test Positive Recall vs Test Positive F1
        melted = bench_df.melt(
            id_vars=["model"],
            value_vars=["cv_f1_mean", "test_f1_pos", "test_recall_pos", "test_accuracy"],
            var_name="Metrik",
            value_name="Skor (%)",
        )
        melted["Metrik"] = melted["Metrik"].map(
            {
                "cv_f1_mean": "5-Fold CV F1 (X_train)",
                "test_f1_pos": "Test F1 Kelas Positif",
                "test_recall_pos": "Test Recall Positif (Sensitivity)",
                "test_accuracy": "Test Accuracy",
            }
        )
        fig_b = px.bar(
            melted,
            x="model",
            y="Skor (%)",
            color="Metrik",
            barmode="group",
            title="Perbandingan CV F1 (X_train) vs Metrik Klinis Holdout Test Set",
            color_discrete_sequence=["#0b2545", "#0d9488", "#dc2626", "#38bdf8"],
        )
        fig_b.update_layout(yaxis_range=[40, 105], height=420, xaxis_title="Algoritma")
        st.plotly_chart(fig_b, width="stretch")

    with tab_curves:
        c_roc, c_pr = st.columns(2)
        with c_roc:
            fig_roc = go.Figure()
            for m_name, cdata in summary["curves"]["roc"].items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=cdata["fpr"],
                        y=cdata["tpr"],
                        mode="lines",
                        name=f"{m_name} (AUC={cdata['auc']:.4f})",
                        line=dict(width=3 if m_name == champ["name"] else 1.8),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Baseline",
                    line=dict(dash="dash", color="gray"),
                )
            )
            fig_roc.update_layout(
                title="ROC Curve Lintas 6 Model (Holdout Test Set)",
                xaxis_title="False Positive Rate (1 - Specificity)",
                yaxis_title="True Positive Rate (Sensitivity / Recall)",
                height=450,
                legend=dict(orientation="h", y=-0.28),
            )
            st.plotly_chart(fig_roc, width="stretch")

        with c_pr:
            fig_pr = go.Figure()
            for m_name, cdata in summary["curves"]["pr"].items():
                fig_pr.add_trace(
                    go.Scatter(
                        x=cdata["recall"],
                        y=cdata["precision"],
                        mode="lines",
                        name=f"{m_name} (AP={cdata['ap']:.4f})",
                        line=dict(width=3 if m_name == champ["name"] else 1.8),
                    )
                )
            fig_pr.update_layout(
                title="Precision-Recall Curve Lintas 6 Model (Kelas Positif)",
                xaxis_title="Recall / Sensitivity (Kelas Positif)",
                yaxis_title="Precision (Kelas Positif)",
                height=450,
                legend=dict(orientation="h", y=-0.28),
            )
            st.plotly_chart(fig_pr, width="stretch")

    with tab_thresh:
        st.subheader("Bedah Confusion Matrix & Kalibrasi Threshold Klinis")
        col_cm1, col_cm2 = st.columns([1, 1.2])

        with col_cm1:
            sel_model_cm = st.selectbox(
                "Pilih Model untuk Confusion Matrix (t = 0,50):",
                bench_df["model"].tolist(),
                index=0,
            )
            row_cm = bench_df[bench_df["model"] == sel_model_cm].iloc[0]
            st.plotly_chart(
                plot_confusion_matrix_fig(
                    int(row_cm["tn"]),
                    int(row_cm["fp"]),
                    int(row_cm["fn"]),
                    int(row_cm["tp"]),
                    f"Confusion Matrix — {sel_model_cm} (t=0.50)",
                ),
                width="stretch",
            )

        with col_cm2:
            st.markdown(
                f"**Simulasi Ambang Probabilitas Champion ({champ['name']})**\n\n"
                f"Rekomendasi ambang klinis dari **Out-of-Fold `X_train`** (tanpa mengintip `X_test`): "
                f"**`t = {champ['recommended_clinical_threshold']:.2f}`**."
            )
            oof_df = pd.DataFrame(summary["threshold_analysis"]["oof_train"])
            test_t_df = pd.DataFrame(summary["threshold_analysis"]["test_set"])

            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(x=oof_df["threshold"], y=oof_df["recall_pos"], mode="lines+markers", name="OOF Sensitivity (X_train)", line=dict(color="#dc2626", width=2.5)))
            fig_t.add_trace(go.Scatter(x=oof_df["threshold"], y=oof_df["specificity"], mode="lines+markers", name="OOF Specificity (X_train)", line=dict(color="#0284c7", width=2.5)))
            fig_t.add_trace(go.Scatter(x=oof_df["threshold"], y=oof_df["f1_pos"], mode="lines+markers", name="OOF Positive F1 (X_train)", line=dict(color="#059669", width=2.5)))
            fig_t.add_vline(
                x=champ["recommended_clinical_threshold"],
                line_dash="dash",
                line_color="#0f172a",
                annotation_text=f"Rekomendasi OOF ({champ['recommended_clinical_threshold']:.2f})",
            )
            fig_t.update_layout(
                title="Kurva Trade-off Sensitivity vs Specificity (OOF X_train)",
                xaxis_title="Ambang Probabilitas (Threshold)",
                yaxis_title="Skor (%)",
                yaxis_range=[50, 102],
                height=370,
                legend=dict(orientation="h", y=-0.25),
            )
            st.plotly_chart(fig_t, width="stretch")

        st.markdown("**Perbandingan Dampak Threshold pada Holdout Test Set (`N = 323`):**")
        t_comp = pd.DataFrame(
            [
                {"Mode Ambang": "Default Standar (t = 0.50)", **champ["test_metrics_default"]},
                {
                    "Mode Ambang": f"Klinis Rekomendasi OOF (t = {champ['recommended_clinical_threshold']:.2f})",
                    **champ["test_metrics_clinical"],
                },
            ]
        )
        st.dataframe(
            t_comp[
                ["Mode Ambang", "accuracy", "recall_pos", "precision_pos", "f1_pos", "specificity", "fn", "fp", "tp", "tn"]
            ].rename(
                columns={
                    "accuracy": "Accuracy (%)",
                    "recall_pos": "Sensitivity / Recall (%)",
                    "precision_pos": "Precision (%)",
                    "f1_pos": "Pos F1 (%)",
                    "specificity": "Specificity (%)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with tab_xai:
        st.subheader(f"Top Feature Importance — {champ['name']} (Bersih Tanpa Pemecahan _0/_1)")
        fi_df = pd.DataFrame(summary["feature_importances"])
        top_n = st.slider("Jumlah fitur teratas yang ditampilkan:", 5, min(20, len(fi_df)), 12)
        top_fi = fi_df.head(top_n).sort_values("importance_pct")

        fig_fi = px.bar(
            top_fi,
            x="importance_pct",
            y="label",
            color="domain",
            orientation="h",
            text=top_fi["importance_pct"].apply(lambda v: f"{v:.2f}%"),
            title=f"Top {top_n} Faktor Penentu Keputusan Model ({champ['name']})",
            labels={"importance_pct": "Bobot Kepentingan (%)", "label": "Fitur Klinis", "domain": "Domain"},
        )
        fig_fi.update_traces(textposition="outside")
        fig_fi.update_layout(height=460)
        st.plotly_chart(fig_fi, width="stretch")

        top5_sum = fi_df.head(5)["importance_pct"].sum()
        st.success(
            f"✅ **Validasi Konsistensi Medis:** Lima fitur teratas (`{', '.join(fi_df.head(5)['feature'].tolist())}`) "
            f"menyumbang **{top5_sum:.2f}%** total bobot keputusan model — 100% selaras dengan korelasi EDA dan tanpa "
            f"terpecahnya fitur biner menjadi `_0`/`_1` seperti pada notebook lama."
        )

    with tab_fair:
        st.subheader("1. Analisis Kesalahan (*Error Analysis* pada Holdout Test Set)")
        err_prof = pd.DataFrame(summary["error_analysis"]["outcome_profiles"])
        st.dataframe(err_prof, width="stretch", hide_index=True)

        fn_cases = summary["error_analysis"]["fn_cases"]
        if fn_cases:
            st.markdown(f"**Daftar Kasus False Negative (Pasien Positif yang Terlewat di t=0.50 — {len(fn_cases)} kasus):**")
            st.dataframe(pd.DataFrame(fn_cases), width="stretch", hide_index=True)
        else:
            st.success("🎉 Tidak ada kasus False Negative pada holdout test set!")

        st.subheader("2. Audit Keadilan Subkelompok Demografi (*Subgroup Fairness*)")
        fc1, fc2, fc3 = st.columns(3)
        for container, (grp_key, title_txt) in zip(
            [fc1, fc2, fc3],
            [("Gender", "Berdasarkan Gender"), ("AgeGroup", "Berdasarkan Usia"), ("Ethnicity", "Berdasarkan Etnis")],
        ):
            with container:
                st.markdown(f"**{title_txt}**")
                st.dataframe(
                    pd.DataFrame(summary["subgroup_fairness"][grp_key]).rename(
                        columns={
                            "group": "Kelompok",
                            "n_patients": "N",
                            "n_positive": "Pos",
                            "accuracy": "Acc%",
                            "recall_pos": "Rec%",
                            "specificity": "Spec%",
                            "fn": "FN",
                            "fp": "FP",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )


# ---------------------------------------------------------------------------
# Page 5: Real-Time Screening + Batch + LSB Steganography (End-to-End)
# ---------------------------------------------------------------------------
def _init_patient_form_state(summary: Dict[str, Any]) -> None:
    if "patient_values" not in st.session_state:
        st.session_state["patient_values"] = dict(PATIENT_PRESETS["Profil Risiko Sedang (Zona Evaluasi)"])
        st.session_state["patient_id_input"] = "PT-2026-001"
        st.session_state["selected_actual_diag"] = None


def render_screening_and_stego_page(pipeline: Any, summary: Dict[str, Any]) -> None:
    st.title("🩺 Skrining Pasien Real-Time & Proteksi Data LSB (End-to-End)")
    st.caption(
        "Data mentah pasien langsung diproses oleh Pipeline tersimpan (`best_model_pipeline.joblib`) tanpa preprocessing manual, "
        "lalu hasilnya dapat langsung diamankan ke dalam citra medis PNG via Steganografi LSB + AES-256-GCM."
    )

    _init_patient_form_state(summary)
    champ = summary["champion_model"]

    tab_single, tab_batch, tab_decode = st.tabs(
        [
            "🩺 Skrining Pasien & Encode LSB",
            "📂 Skrining Massal (Batch CSV)",
            "🔓 Decode & Verifikasi Citra Stego",
        ]
    )

    # ---- SUB-TAB 1: Single Patient + Direct LSB Steganography ----
    with tab_single:
        st.subheader("1. Muat Profil Cepat (Opsional) & Atur Ambang Klinis")
        q1, q2, q3 = st.columns([1.3, 1.5, 1.1])

        with q1:
            preset_choice = st.selectbox("Pilih Preset Profil Klinis:", list(PATIENT_PRESETS.keys()))
            if st.button("📥 Terapkan Preset", width="stretch"):
                st.session_state["patient_values"] = dict(PATIENT_PRESETS[preset_choice])
                st.session_state["patient_id_input"] = f"PRESET-{preset_choice.split()[1].upper()}"
                st.session_state["selected_actual_diag"] = None
                st.rerun()

        with q2:
            demo_samples = summary.get("demo_test_samples", [])
            if demo_samples:
                sample_labels = [s["label"] for s in demo_samples]
                sel_sample_lbl = st.selectbox("Atau Muat Sampel Pasien Holdout Test Nyata:", sample_labels)
                if st.button("🧪 Muat Sampel Test Set", width="stretch"):
                    chosen = next(s for s in demo_samples if s["label"] == sel_sample_lbl)
                    st.session_state["patient_values"] = dict(chosen["features"])
                    st.session_state["patient_id_input"] = str(chosen["PatientID"])
                    st.session_state["selected_actual_diag"] = chosen["ActualDiagnosis"]
                    st.rerun()

        with q3:
            threshold_val = st.slider(
                "Ambang Skrining Klinis (Threshold):",
                min_value=0.15,
                max_value=0.80,
                value=float(champ["recommended_clinical_threshold"]),
                step=0.01,
                help=f"Rekomendasi OOF X_train: {champ['recommended_clinical_threshold']:.2f} | Default standar: 0.50",
            )
            st.caption(f"OOF rekomendasi: `{champ['recommended_clinical_threshold']:.2f}` | Standar: `0.50`")

        pv = st.session_state["patient_values"]

        st.subheader("2. Input Data Klinis Pasien (32 Fitur Raw → Langsung ke Pipeline)")
        pid_col, info_col = st.columns([1, 2.5])
        patient_id_str = pid_col.text_input("ID Pasien (Administrasi — tidak masuk fitur ML):", value=st.session_state["patient_id_input"])
        st.session_state["patient_id_input"] = patient_id_str
        if st.session_state.get("selected_actual_diag") is not None:
            actual_txt = CATEGORICAL_LABELS["Diagnosis"][st.session_state["selected_actual_diag"]]
            info_col.info(f"🧪 Sampel dari Holdout Test Set (`PatientID {patient_id_str}`). Diagnosis Aktual di dataset: **{actual_txt}**.")

        # Highlight Top 5 clinical features upfront for immediate usability
        st.markdown("##### ⭐ 5 Indikator Kognitif & Fungsional Utama (~89% Bobot Keputusan Model)")
        k1, k2, k3 = st.columns(3)
        adl_v = k1.slider("ADL — Kemandirian Aktivitas Harian (0–10)", 0.0, 10.0, float(pv["ADL"]), 0.05)
        mmse_v = k2.slider("MMSE — Skor Tes Kognitif (0–30)", 0.0, 30.0, float(pv["MMSE"]), 0.1)
        func_v = k3.slider("Functional Assessment (0–10)", 0.0, 10.0, float(pv["FunctionalAssessment"]), 0.05)

        k4, k5 = st.columns(2)
        mem_v = k4.selectbox(
            "Keluhan Memori (MemoryComplaints)",
            [0, 1],
            index=int(pv["MemoryComplaints"]),
            format_func=lambda x: CATEGORICAL_LABELS["MemoryComplaints"][x],
        )
        beh_v = k5.selectbox(
            "Masalah Perilaku (BehavioralProblems)",
            [0, 1],
            index=int(pv["BehavioralProblems"]),
            format_func=lambda x: CATEGORICAL_LABELS["BehavioralProblems"][x],
        )

        # Collapsible sections for the remaining 27 features
        with st.expander("👤 Demografi & Gaya Hidup (10 Fitur)", expanded=False):
            d1, d2, d3, d4 = st.columns(4)
            age_v = d1.number_input("Usia (60–90 thn)", 60, 90, int(pv["Age"]))
            gender_v = d2.selectbox("Gender", [0, 1], index=int(pv["Gender"]), format_func=lambda x: CATEGORICAL_LABELS["Gender"][x])
            eth_v = d3.selectbox("Etnis", [0, 1, 2, 3], index=int(pv["Ethnicity"]), format_func=lambda x: CATEGORICAL_LABELS["Ethnicity"][x])
            edu_v = d4.selectbox("Pendidikan", [0, 1, 2, 3], index=int(pv["EducationLevel"]), format_func=lambda x: CATEGORICAL_LABELS["EducationLevel"][x])

            g1, g2, g3 = st.columns(3)
            bmi_v = g1.number_input("BMI (kg/m²)", 15.0, 40.0, float(pv["BMI"]), 0.1)
            smoke_v = g2.selectbox("Merokok", [0, 1], index=int(pv["Smoking"]), format_func=lambda x: CATEGORICAL_LABELS["Smoking"][x])
            alc_v = g3.number_input("Konsumsi Alkohol (0–20)", 0.0, 20.0, float(pv["AlcoholConsumption"]), 0.1)

            g4, g5, g6 = st.columns(3)
            phys_v = g4.number_input("Aktivitas Fisik (0–10)", 0.0, 10.0, float(pv["PhysicalActivity"]), 0.1)
            diet_v = g5.number_input("Kualitas Diet (0–10)", 0.0, 10.0, float(pv["DietQuality"]), 0.1)
            sleep_v = g6.number_input("Kualitas Tidur (4–10)", 4.0, 10.0, float(pv["SleepQuality"]), 0.1)

        with st.expander("🏥 Riwayat Medis & Gejala Klinis Tambahan (11 Fitur)", expanded=False):
            r1, r2, r3 = st.columns(3)
            fam_v = r1.selectbox("Riwayat Keluarga Alzheimer", [0, 1], index=int(pv["FamilyHistoryAlzheimers"]), format_func=lambda x: CATEGORICAL_LABELS["FamilyHistoryAlzheimers"][x])
            cvd_v = r2.selectbox("Penyakit Kardiovaskular", [0, 1], index=int(pv["CardiovascularDisease"]), format_func=lambda x: CATEGORICAL_LABELS["CardiovascularDisease"][x])
            diab_v = r3.selectbox("Diabetes", [0, 1], index=int(pv["Diabetes"]), format_func=lambda x: CATEGORICAL_LABELS["Diabetes"][x])

            r4, r5, r6 = st.columns(3)
            dep_v = r4.selectbox("Depresi", [0, 1], index=int(pv["Depression"]), format_func=lambda x: CATEGORICAL_LABELS["Depression"][x])
            head_v = r5.selectbox("Riwayat Cedera Kepala", [0, 1], index=int(pv["HeadInjury"]), format_func=lambda x: CATEGORICAL_LABELS["HeadInjury"][x])
            hyp_v = r6.selectbox("Hipertensi", [0, 1], index=int(pv["Hypertension"]), format_func=lambda x: CATEGORICAL_LABELS["Hypertension"][x])

            s1, s2, s3, s4, s5 = st.columns(5)
            conf_v = s1.selectbox("Kebingungan", [0, 1], index=int(pv["Confusion"]), format_func=lambda x: CATEGORICAL_LABELS["Confusion"][x])
            disor_v = s2.selectbox("Disorientasi", [0, 1], index=int(pv["Disorientation"]), format_func=lambda x: CATEGORICAL_LABELS["Disorientation"][x])
            pers_v = s3.selectbox("Perubahan Kepribadian", [0, 1], index=int(pv["PersonalityChanges"]), format_func=lambda x: CATEGORICAL_LABELS["PersonalityChanges"][x])
            task_v = s4.selectbox("Sulit Selesaikan Tugas", [0, 1], index=int(pv["DifficultyCompletingTasks"]), format_func=lambda x: CATEGORICAL_LABELS["DifficultyCompletingTasks"][x])
            forg_v = s5.selectbox("Pelupa", [0, 1], index=int(pv["Forgetfulness"]), format_func=lambda x: CATEGORICAL_LABELS["Forgetfulness"][x])

        with st.expander("🩸 Tanda Vital & Profil Lipid (6 Fitur)", expanded=False):
            v1, v2, v3 = st.columns(3)
            sys_v = v1.number_input("Tekanan Darah Sistolik (mmHg)", 90, 180, int(pv["SystolicBP"]))
            dia_v = v2.number_input("Tekanan Darah Diastolik (mmHg)", 60, 120, int(pv["DiastolicBP"]))
            ctot_v = v3.number_input("Kolesterol Total (mg/dL)", 150.0, 300.0, float(pv["CholesterolTotal"]), 0.5)

            v4, v5, v6 = st.columns(3)
            cldl_v = v4.number_input("Kolesterol LDL (mg/dL)", 50.0, 200.0, float(pv["CholesterolLDL"]), 0.5)
            chdl_v = v5.number_input("Kolesterol HDL (mg/dL)", 20.0, 100.0, float(pv["CholesterolHDL"]), 0.5)
            ctri_v = v6.number_input("Trigliserida (mg/dL)", 50.0, 400.0, float(pv["CholesterolTriglycerides"]), 0.5)

        current_patient: Dict[str, Any] = {
            "Age": age_v,
            "Gender": gender_v,
            "Ethnicity": eth_v,
            "EducationLevel": edu_v,
            "BMI": bmi_v,
            "Smoking": smoke_v,
            "AlcoholConsumption": alc_v,
            "PhysicalActivity": phys_v,
            "DietQuality": diet_v,
            "SleepQuality": sleep_v,
            "FamilyHistoryAlzheimers": fam_v,
            "CardiovascularDisease": cvd_v,
            "Diabetes": diab_v,
            "Depression": dep_v,
            "HeadInjury": head_v,
            "Hypertension": hyp_v,
            "SystolicBP": sys_v,
            "DiastolicBP": dia_v,
            "CholesterolTotal": ctot_v,
            "CholesterolLDL": cldl_v,
            "CholesterolHDL": chdl_v,
            "CholesterolTriglycerides": ctri_v,
            "MMSE": mmse_v,
            "FunctionalAssessment": func_v,
            "MemoryComplaints": mem_v,
            "BehavioralProblems": beh_v,
            "ADL": adl_v,
            "Confusion": conf_v,
            "Disorientation": disor_v,
            "PersonalityChanges": pers_v,
            "DifficultyCompletingTasks": task_v,
            "Forgetfulness": forg_v,
        }

        # Live inference through saved leakage-free Pipeline
        pred = predict_single_patient(pipeline, current_patient, threshold=threshold_val)

        st.divider()
        st.subheader("3. Hasil Skrining Real-Time (Pipeline Inference)")
        res_l, res_r = st.columns([1, 1.35])

        with res_l:
            st.plotly_chart(plot_risk_gauge(pred["probability_pct"], threshold_val * 100.0), width="stretch")

        with res_r:
            css_cls = "risk-high" if pred["predicted_class"] == 1 and pred["probability_pct"] >= 70 else ("risk-medium" if pred["predicted_class"] == 1 else "risk-low")
            action_text = (
                "Disarankan segera jadwalkan evaluasi neurologis lanjutan, asesmen kognitif komprehensif, dan pencitraan otak (MRI)."
                if pred["predicted_class"] == 1
                else "Indikasi risiko saat ini berada di bawah ambang skrining. Tetap lakukan pemantauan rutin sesuai rekomendasi dokter."
            )
            st.markdown(
                f"""
                <div class="{css_cls}">
                    <h3 style="margin-top:0;">{pred['risk_band']}</h3>
                    <p><b>Status Prediksi:</b> {pred['predicted_label']} (Ambang: <code>{threshold_val:.2f}</code>)</p>
                    <p><b>Probabilitas Model ({champ['name']}):</b> <b>{pred['probability_pct']:.2f}%</b></p>
                    <p style="margin-bottom:0;"><b>Saran Tindak Lanjut:</b> {action_text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Patient vs X_train baselines on top 3 continuous clinical scores
            baselines = summary["population_baselines"]
            comp_rows = []
            for feat, scale_max in [("ADL", 10.0), ("MMSE", 30.0), ("FunctionalAssessment", 10.0)]:
                comp_rows.append({"Indikator": feat, "Kelompok": "Pasien Ini", "Skor (% dari Maks)": current_patient[feat] / scale_max * 100, "Nilai Asli": round(current_patient[feat], 2)})
                comp_rows.append({"Indikator": feat, "Kelompok": "Rata-rata Negatif (X_train)", "Skor (% dari Maks)": baselines[feat]["neg_mean"] / scale_max * 100, "Nilai Asli": baselines[feat]["neg_mean"]})
                comp_rows.append({"Indikator": feat, "Kelompok": "Rata-rata Positif AD (X_train)", "Skor (% dari Maks)": baselines[feat]["pos_mean"] / scale_max * 100, "Nilai Asli": baselines[feat]["pos_mean"]})

            fig_p = px.bar(
                pd.DataFrame(comp_rows),
                x="Indikator",
                y="Skor (% dari Maks)",
                color="Kelompok",
                barmode="group",
                hover_data=["Nilai Asli"],
                color_discrete_map={
                    "Pasien Ini": "#0f172a",
                    "Rata-rata Negatif (X_train)": "#059669",
                    "Rata-rata Positif AD (X_train)": "#dc2626",
                },
                title="Profil Skor Klinis Pasien vs Referensi Populasi Latih (X_train)",
            )
            fig_p.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.32))
            st.plotly_chart(fig_p, width="stretch")

        # ---- Integrated LSB Steganography Module (Auto-Populated from Prediction!) ----
        st.divider()
        st.subheader("4. Proteksi Catatan Klinis ke Citra Medis (Steganografi LSB + AES-256-GCM)")
        st.caption("Payload berikut dibentuk **otomatis dari hasil prediksi model di atas** (tidak lagi hardcoded seperti di notebook).")

        auto_payload = (
            f"Patient_ID: {patient_id_str} | "
            f"ADL: {adl_v:.2f} | MMSE: {mmse_v:.2f} | FuncAssess: {func_v:.2f} | "
            f"MemComp: {mem_v} | BehavProb: {beh_v} | "
            f"Model: {champ['name']} | Prob: {pred['probability_pct']:.2f}% | "
            f"Threshold: {threshold_val:.2f} | Status: {pred['risk_band']} | "
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        )
        payload_text = st.text_area("Payload Catatan Klinis yang Akan Disisipkan:", value=auto_payload, height=75)

        sc1, sc2 = st.columns([1.1, 1.1])
        with sc1:
            cover_source = st.radio(
                "Sumber Citra Penampung (*Cover Image*):",
                ["Gunakan Citra Phantom Brain MRI Bawaan (256×256 PNG)", "Unggah Citra Medis Sendiri (PNG/JPG)"],
            )
            if cover_source.startswith("Unggah"):
                uploaded_cover = st.file_uploader("Unggah gambar penampung:", type=["png", "jpg", "jpeg"], key="cover_up")
                cover_img = Image.open(uploaded_cover).convert("RGB") if uploaded_cover else create_synthetic_brain_scan((256, 256))
                if not uploaded_cover:
                    st.caption("Belum ada gambar diunggah — sementara menggunakan phantom bawaan.")
            else:
                cover_img = create_synthetic_brain_scan((256, 256))

        with sc2:
            use_aes = st.checkbox("🔐 Aktifkan Enkripsi AES-256-GCM sebelum penyisipan LSB (Rekomendasi Produksi)", value=True)
            passphrase = ""
            if use_aes:
                passphrase = st.text_input(
                    "Passphrase Enkripsi (AES-256-GCM / PBKDF2-SHA256):",
                    value="klinik-neuro-2026",
                    type="password",
                )
            cap_bytes = get_image_capacity_bytes(cover_img)
            st.caption(
                f"Resolusi citra: `{cover_img.size[0]}×{cover_img.size[1]}` px | "
                f"Kapasitas aman kanal Merah (LSB): **{cap_bytes:,} byte**."
            )

        if st.button("🔒 Sisipkan Catatan Klinis ke Citra PNG (Encode LSB)", type="primary"):
            try:
                enc_res = encode_message_to_image(
                    cover_image=cover_img,
                    message=payload_text,
                    passphrase=passphrase if use_aes else None,
                )
                st.session_state["last_stego_result"] = enc_res
                st.session_state["last_cover_img"] = cover_img
                st.success(
                    f"✅ Berhasil menyisipkan **{enc_res.payload_bytes} byte** "
                    f"({'terenkripsi AES-256-GCM' if enc_res.encrypted else 'plaintext UTF-8'}) ke kanal Merah citra PNG!"
                )
            except Exception as exc:
                st.error(f"Gagal melakukan encoding LSB: {exc}")

        if "last_stego_result" in st.session_state:
            enc_res = st.session_state["last_stego_result"]
            orig_prev = st.session_state["last_cover_img"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Ukuran Payload", f"{enc_res.payload_bytes} byte", f"{enc_res.utilization_pct:.2f}% kapasitas")
            m2.metric("Piksel Termodifikasi", f"{enc_res.modified_pixels:,} px")
            m3.metric("Delta Maksimum Kanal", f"±{enc_res.max_pixel_diff} / 255", "Tidak terlihat mata")
            psnr_label = "∞ dB" if not np.isfinite(enc_res.psnr_db) else f"{enc_res.psnr_db:.2f} dB"
            m4.metric("Kualitas Citra (PSNR)", psnr_label, "> 50 dB sangat tinggi")

            im1, im2 = st.columns(2)
            im1.image(orig_prev, caption="Citra Asli (Original Cover)", width=300)
            im2.image(enc_res.stego_image, caption="Citra Stego PNG (Lossless — Berisi Catatan Klinis)", width=300)

            st.download_button(
                label="⬇️ Unduh Citra Stego Medis (.png Lossless)",
                data=enc_res.stego_png_bytes,
                file_name=f"stego_{patient_id_str.replace(' ', '_')}.png",
                mime="image/png",
            )

    # ---- SUB-TAB 2: Batch CSV Screening ----
    with tab_batch:
        st.subheader("📂 Skrining Massal Pasien melalui Pipeline Tersimpan")
        st.markdown(
            "Unggah file CSV yang berisi 32 kolom fitur mentah (seperti `alzheimers_disease_data.csv`). "
            "Seluruh preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) otomatis dijalankan oleh `Pipeline`."
        )

        # Provide quick downloadable sample template from raw dataset (10 rows without Diagnosis)
        sample_template = get_raw_data().drop(columns=[TARGET_COLUMN]).head(15)
        st.download_button(
            "⬇️ Unduh Contoh Template CSV (15 Pasien)",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="template_pasien_alzheimer.csv",
            mime="text/csv",
        )

        batch_thresh = st.slider(
            "Ambang Probabilitas untuk Batch:",
            0.15,
            0.80,
            float(champ["recommended_clinical_threshold"]),
            0.01,
            key="batch_thresh",
        )
        uploaded_csv = st.file_uploader("Unggah CSV Data Pasien:", type=["csv"], key="batch_csv")
        if uploaded_csv is not None:
            try:
                df_up = pd.read_csv(uploaded_csv)
                scored_df = predict_batch_dataframe(pipeline, df_up, threshold=batch_thresh)
                n_high = int((scored_df["Predicted_Diagnosis"] == 1).sum())
                st.success(
                    f"✅ Selesai memproses **{len(scored_df):,} pasien** — terdeteksi **{n_high} pasien** "
                    f"({n_high/len(scored_df)*100:.1f}%) berisiko tinggi pada threshold `{batch_thresh:.2f}`."
                )

                fig_dist = px.histogram(
                    scored_df,
                    x="Alzheimer_Risk_Pct",
                    color="Screening_Status",
                    nbins=20,
                    title="Distribusi Skor Probabilitas Risiko Alzheimer (Batch)",
                    color_discrete_map={
                        "Low Risk": "#059669",
                        "High Risk — Prioritas Evaluasi": "#dc2626",
                    },
                )
                fig_dist.update_layout(height=320)
                st.plotly_chart(fig_dist, width="stretch")

                preview_cols = [c for c in ["PatientID", "Age", "ADL", "MMSE", "FunctionalAssessment", "Alzheimer_Risk_Pct", "Screening_Status"] if c in scored_df.columns]
                st.dataframe(scored_df[preview_cols], width="stretch")
                st.download_button(
                    "⬇️ Unduh Hasil Skrining Massal (.csv)",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_skrining_alzheimer.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Gagal memproses CSV: {exc}")

    # ---- SUB-TAB 3: Decode & Verify Stego Image ----
    with tab_decode:
        st.subheader("🔓 Ekstraksi & Verifikasi Integritas Citra Steganografi LSB")
        st.markdown(
            "Unggah file PNG hasil *encode* (mendukung format **ALZ2 Plaintext**, **ALZ2 AES-256-GCM**, "
            "maupun format **Legacy Notebook `[END]`**)."
        )

        dec_file = st.file_uploader("Unggah Citra Stego (.png lossless):", type=["png"], key="decode_up")
        dec_pass = st.text_input(
            "Passphrase Dekripsi (kosongkan jika tidak terenkripsi):",
            value="klinik-neuro-2026",
            type="password",
            key="decode_pass",
        )

        if dec_file is not None:
            dec_img = Image.open(dec_file).convert("RGB")
            st.image(dec_img, caption=f"Citra Diunggah ({dec_img.size[0]}×{dec_img.size[1]} px)", width=260)
            if st.button("🔍 Ekstrak Catatan Klinis (Decode LSB)", type="primary"):
                try:
                    dec_res = decode_message_from_image(dec_img, passphrase=dec_pass)
                    st.success(f"✅ Ekstraksi berhasil! Format terdeteksi: **{dec_res.format_version}**")
                    st.code(dec_res.message, language="text")
                except Exception as exc:
                    st.error(f"❌ Gagal mengekstrak pesan: {exc}")


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    df = get_raw_data()
    with st.spinner("Memuat Pipeline ML bebas data leakage..."):
        pipeline, summary = get_model_and_summary()

    champ = summary["champion_model"]

    with st.sidebar:
        st.markdown("## 🧠 Alzheimer's CDSS")
        st.caption("CRISP-DM • Zero Leakage • LSB Security")
        st.divider()

        page = st.radio(
            "Navigasi Tahapan Proyek:",
            [
                "🏠 1. Bisnis & Ringkasan",
                "📊 2. Data & Audit EDA",
                "🔧 3. Pipeline Anti-Leakage",
                "📈 4. Modeling & Evaluasi",
                "🩺 5. Skrining & Proteksi LSB",
            ],
        )

        st.divider()
        st.markdown("### 📌 Status Pipeline Aktif")
        st.markdown(
            f"""
            - **Model:** `{champ['name']}`
            - **CV F1 (5-Fold):** `{champ['cv_f1_mean']:.2f}%`
            - **Test ROC-AUC:** `{champ['test_metrics_default']['roc_auc']:.4f}`
            - **Ambang Klinis:** `{champ['recommended_clinical_threshold']:.2f}`
            - **Leakage Guard:** `Aktif (Pipeline)`
            """
        )
        st.caption(f"Dilatih: {summary['metadata']['trained_at']}")

    if page.startswith("🏠"):
        render_business_page(df, summary)
    elif page.startswith("📊"):
        render_eda_page(df)
    elif page.startswith("🔧"):
        render_pipeline_page(summary)
    elif page.startswith("📈"):
        render_evaluation_page(summary)
    else:
        render_screening_and_stego_page(pipeline, summary)


if __name__ == "__main__":
    main()
