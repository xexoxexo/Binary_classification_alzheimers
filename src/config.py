"""Configuration, feature schema, Data Dictionary, and presets for Alzheimer's CDSS."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "alzheimers_disease_data.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PIPELINE_PATH = ARTIFACTS_DIR / "best_model_pipeline.joblib"
EVAL_SUMMARY_PATH = ARTIFACTS_DIR / "evaluation_summary.json"

ADMIN_COLUMNS: List[str] = ["PatientID", "DoctorInCharge"]
TARGET_COLUMN: str = "Diagnosis"

# 15 continuous / wide-range numerical features
NUMERICAL_FEATURES: List[str] = [
    "Age",
    "BMI",
    "AlcoholConsumption",
    "PhysicalActivity",
    "DietQuality",
    "SleepQuality",
    "SystolicBP",
    "DiastolicBP",
    "CholesterolTotal",
    "CholesterolLDL",
    "CholesterolHDL",
    "CholesterolTriglycerides",
    "MMSE",
    "FunctionalAssessment",
    "ADL",
]

# 1 ordinal feature (preserves natural order: 0 < 1 < 2 < 3)
ORDINAL_FEATURES: List[str] = ["EducationLevel"]

# 1 multi-class nominal feature (requires One-Hot Encoding with drop='first')
NOMINAL_FEATURES: List[str] = ["Ethnicity"]

# 15 already-binary (0/1) features (passed through without redundant mirror dummy columns)
BINARY_FEATURES: List[str] = [
    "Gender",
    "Smoking",
    "FamilyHistoryAlzheimers",
    "CardiovascularDisease",
    "Diabetes",
    "Depression",
    "HeadInjury",
    "Hypertension",
    "MemoryComplaints",
    "BehavioralProblems",
    "Confusion",
    "Disorientation",
    "PersonalityChanges",
    "DifficultyCompletingTasks",
    "Forgetfulness",
]

# Ordered 32 active features matching dataset order
ALL_FEATURES: List[str] = [
    "Age",
    "Gender",
    "Ethnicity",
    "EducationLevel",
    "BMI",
    "Smoking",
    "AlcoholConsumption",
    "PhysicalActivity",
    "DietQuality",
    "SleepQuality",
    "FamilyHistoryAlzheimers",
    "CardiovascularDisease",
    "Diabetes",
    "Depression",
    "HeadInjury",
    "Hypertension",
    "SystolicBP",
    "DiastolicBP",
    "CholesterolTotal",
    "CholesterolLDL",
    "CholesterolHDL",
    "CholesterolTriglycerides",
    "MMSE",
    "FunctionalAssessment",
    "MemoryComplaints",
    "BehavioralProblems",
    "ADL",
    "Confusion",
    "Disorientation",
    "PersonalityChanges",
    "DifficultyCompletingTasks",
    "Forgetfulness",
]

KEY_CLINICAL_FEATURES: List[str] = [
    "ADL",
    "MMSE",
    "FunctionalAssessment",
    "MemoryComplaints",
    "BehavioralProblems",
]

CATEGORICAL_LABELS: Dict[str, Dict[int, str]] = {
    "Gender": {0: "Laki-laki (Male)", 1: "Perempuan (Female)"},
    "Ethnicity": {
        0: "Caucasian",
        1: "African American",
        2: "Asian",
        3: "Other",
    },
    "EducationLevel": {
        0: "Tidak Sekolah (None)",
        1: "SMA (High School)",
        2: "Sarjana (Bachelor's)",
        3: "Pascasarjana (Higher)",
    },
    "Smoking": {0: "Tidak", 1: "Ya"},
    "FamilyHistoryAlzheimers": {0: "Tidak Ada Riwayat", 1: "Ada Riwayat Keluarga"},
    "CardiovascularDisease": {0: "Tidak", 1: "Ya"},
    "Diabetes": {0: "Tidak", 1: "Ya"},
    "Depression": {0: "Tidak", 1: "Ya"},
    "HeadInjury": {0: "Tidak", 1: "Ya"},
    "Hypertension": {0: "Tidak", 1: "Ya"},
    "MemoryComplaints": {0: "Tidak Ada Keluhan", 1: "Ada Keluhan Memori"},
    "BehavioralProblems": {0: "Tidak Ada Masalah", 1: "Ada Masalah Perilaku"},
    "Confusion": {0: "Tidak", 1: "Ya"},
    "Disorientation": {0: "Tidak", 1: "Ya"},
    "PersonalityChanges": {0: "Tidak", 1: "Ya"},
    "DifficultyCompletingTasks": {0: "Tidak", 1: "Ya"},
    "Forgetfulness": {0: "Tidak", 1: "Ya"},
    "Diagnosis": {0: "Negatif / Tidak Alzheimer", 1: "Positif Indikasi Alzheimer"},
}

DATA_DICTIONARY: List[Dict[str, Any]] = [
    # Demografi
    {"column": "Age", "domain": "Demografi", "label": "Usia (Tahun)", "type": "Numerik", "min": 60.0, "max": 90.0, "step": 1.0, "default": 75.0, "unit": "tahun", "desc": "Usia pasien dalam tahun (rentang 60–90 tahun)."},
    {"column": "Gender", "domain": "Demografi", "label": "Jenis Kelamin", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Jenis kelamin pasien (0 = Laki-laki, 1 = Perempuan)."},
    {"column": "Ethnicity", "domain": "Demografi", "label": "Etnis", "type": "Nominal", "min": 0, "max": 3, "step": 1, "default": 0, "unit": "-", "desc": "Kelompok etnis (0: Caucasian, 1: African American, 2: Asian, 3: Other)."},
    {"column": "EducationLevel", "domain": "Demografi", "label": "Tingkat Pendidikan", "type": "Ordinal", "min": 0, "max": 3, "step": 1, "default": 1, "unit": "-", "desc": "Tingkat pendidikan tertinggi (0: None, 1: High School, 2: Bachelor's, 3: Higher)."},
    # Gaya Hidup & Fisik
    {"column": "BMI", "domain": "Gaya Hidup & Fisik", "label": "Indeks Massa Tubuh (BMI)", "type": "Numerik", "min": 15.0, "max": 40.0, "step": 0.1, "default": 27.5, "unit": "kg/m²", "desc": "Body Mass Index pasien."},
    {"column": "Smoking", "domain": "Gaya Hidup & Fisik", "label": "Status Merokok", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Kebiasaan merokok aktif (0 = Tidak, 1 = Ya)."},
    {"column": "AlcoholConsumption", "domain": "Gaya Hidup & Fisik", "label": "Konsumsi Alkohol", "type": "Numerik", "min": 0.0, "max": 20.0, "step": 0.1, "default": 10.0, "unit": "unit/minggu", "desc": "Tingkat konsumsi alkohol mingguan (0–20)."},
    {"column": "PhysicalActivity", "domain": "Gaya Hidup & Fisik", "label": "Aktivitas Fisik", "type": "Numerik", "min": 0.0, "max": 10.0, "step": 0.1, "default": 5.0, "unit": "jam/minggu", "desc": "Skor/durasi aktivitas fisik mingguan (0–10)."},
    {"column": "DietQuality", "domain": "Gaya Hidup & Fisik", "label": "Kualitas Diet", "type": "Numerik", "min": 0.0, "max": 10.0, "step": 0.1, "default": 5.0, "unit": "skor 0–10", "desc": "Skor kualitas pola makan harian (0–10)."},
    {"column": "SleepQuality", "domain": "Gaya Hidup & Fisik", "label": "Kualitas Tidur", "type": "Numerik", "min": 4.0, "max": 10.0, "step": 0.1, "default": 7.0, "unit": "skor 4–10", "desc": "Skor kualitas tidur pasien (4–10)."},
    # Riwayat Medis
    {"column": "FamilyHistoryAlzheimers", "domain": "Riwayat Medis", "label": "Riwayat Alzheimer Keluarga", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Riwayat penyakit Alzheimer di keluarga kandung."},
    {"column": "CardiovascularDisease", "domain": "Riwayat Medis", "label": "Penyakit Kardiovaskular", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Riwayat penyakit jantung atau pembuluh darah."},
    {"column": "Diabetes", "domain": "Riwayat Medis", "label": "Diabetes", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Riwayat diabetes melitus."},
    {"column": "Depression", "domain": "Riwayat Medis", "label": "Depresi", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Riwayat gangguan depresi."},
    {"column": "HeadInjury", "domain": "Riwayat Medis", "label": "Riwayat Cedera Kepala", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Riwayat trauma/cedera kepala sebelumnya."},
    {"column": "Hypertension", "domain": "Riwayat Medis", "label": "Hipertensi", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Riwayat tekanan darah tinggi kronis."},
    # Tanda Vital & Profil Lipid
    {"column": "SystolicBP", "domain": "Tanda Vital & Lipid", "label": "Tekanan Darah Sistolik", "type": "Numerik", "min": 90.0, "max": 180.0, "step": 1.0, "default": 134.0, "unit": "mmHg", "desc": "Tekanan darah sistolik (90–180 mmHg)."},
    {"column": "DiastolicBP", "domain": "Tanda Vital & Lipid", "label": "Tekanan Darah Diastolik", "type": "Numerik", "min": 60.0, "max": 120.0, "step": 1.0, "default": 90.0, "unit": "mmHg", "desc": "Tekanan darah diastolik (60–120 mmHg)."},
    {"column": "CholesterolTotal", "domain": "Tanda Vital & Lipid", "label": "Kolesterol Total", "type": "Numerik", "min": 150.0, "max": 300.0, "step": 0.5, "default": 225.0, "unit": "mg/dL", "desc": "Kadar kolesterol total darah."},
    {"column": "CholesterolLDL", "domain": "Tanda Vital & Lipid", "label": "Kolesterol LDL", "type": "Numerik", "min": 50.0, "max": 200.0, "step": 0.5, "default": 124.0, "unit": "mg/dL", "desc": "Kadar kolesterol Low-Density Lipoprotein."},
    {"column": "CholesterolHDL", "domain": "Tanda Vital & Lipid", "label": "Kolesterol HDL", "type": "Numerik", "min": 20.0, "max": 100.0, "step": 0.5, "default": 59.0, "unit": "mg/dL", "desc": "Kadar kolesterol High-Density Lipoprotein."},
    {"column": "CholesterolTriglycerides", "domain": "Tanda Vital & Lipid", "label": "Trigliserida", "type": "Numerik", "min": 50.0, "max": 400.0, "step": 0.5, "default": 228.0, "unit": "mg/dL", "desc": "Kadar trigliserida darah."},
    # Asesmen Kognitif, Fungsional & Gejala
    {"column": "MMSE", "domain": "Kognitif & Gejala Klinis", "label": "Skor MMSE (Kognitif)", "type": "Numerik", "min": 0.0, "max": 30.0, "step": 0.1, "default": 15.0, "unit": "skor 0–30", "desc": "Mini-Mental State Examination; skor rendah mengindikasikan gangguan kognitif lebih berat."},
    {"column": "FunctionalAssessment", "domain": "Kognitif & Gejala Klinis", "label": "Functional Assessment", "type": "Numerik", "min": 0.0, "max": 10.0, "step": 0.1, "default": 5.0, "unit": "skor 0–10", "desc": "Penilaian kemampuan fungsional umum (skor rendah = gangguan lebih besar)."},
    {"column": "ADL", "domain": "Kognitif & Gejala Klinis", "label": "Skor ADL (Kemandirian)", "type": "Numerik", "min": 0.0, "max": 10.0, "step": 0.1, "default": 5.0, "unit": "skor 0–10", "desc": "Activities of Daily Living; skor rendah menandakan ketergantungan aktivitas harian."},
    {"column": "MemoryComplaints", "domain": "Kognitif & Gejala Klinis", "label": "Keluhan Memori", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Adanya keluhan gangguan daya ingat (0 = Tidak, 1 = Ya)."},
    {"column": "BehavioralProblems", "domain": "Kognitif & Gejala Klinis", "label": "Masalah Perilaku", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Adanya gangguan/masalah perilaku (0 = Tidak, 1 = Ya)."},
    {"column": "Confusion", "domain": "Kognitif & Gejala Klinis", "label": "Kebingungan (Confusion)", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Gejala kebingungan yang sering terjadi."},
    {"column": "Disorientation", "domain": "Kognitif & Gejala Klinis", "label": "Disorientasi", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Kesulitan mengenali waktu, tempat, atau lokasi."},
    {"column": "PersonalityChanges", "domain": "Kognitif & Gejala Klinis", "label": "Perubahan Kepribadian", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Perubahan sifat atau emosi yang signifikan."},
    {"column": "DifficultyCompletingTasks", "domain": "Kognitif & Gejala Klinis", "label": "Kesulitan Menyelesaikan Tugas", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Kesulitan menuntaskan aktivitas rutin atau pekerjaan sederhana."},
    {"column": "Forgetfulness", "domain": "Kognitif & Gejala Klinis", "label": "Sifat Pelupa (Forgetfulness)", "type": "Biner", "min": 0, "max": 1, "step": 1, "default": 0, "unit": "-", "desc": "Kecenderungan sering lupa hal-hal baru."},
]

DATA_DICT_BY_COL: Dict[str, Dict[str, Any]] = {item["column"]: item for item in DATA_DICTIONARY}

PATIENT_PRESETS: Dict[str, Dict[str, Any]] = {
    "Profil Risiko Rendah (Kognitif Baik)": {
        "Age": 68, "Gender": 0, "Ethnicity": 0, "EducationLevel": 2,
        "BMI": 24.5, "Smoking": 0, "AlcoholConsumption": 4.2, "PhysicalActivity": 7.5,
        "DietQuality": 7.8, "SleepQuality": 8.1,
        "FamilyHistoryAlzheimers": 0, "CardiovascularDisease": 0, "Diabetes": 0,
        "Depression": 0, "HeadInjury": 0, "Hypertension": 0,
        "SystolicBP": 122, "DiastolicBP": 78, "CholesterolTotal": 195.0,
        "CholesterolLDL": 105.0, "CholesterolHDL": 68.0, "CholesterolTriglycerides": 135.0,
        "MMSE": 26.4, "FunctionalAssessment": 8.5, "ADL": 8.7,
        "MemoryComplaints": 0, "BehavioralProblems": 0, "Confusion": 0,
        "Disorientation": 0, "PersonalityChanges": 0, "DifficultyCompletingTasks": 0,
        "Forgetfulness": 0,
    },
    "Profil Risiko Sedang (Zona Evaluasi)": {
        "Age": 76, "Gender": 1, "Ethnicity": 0, "EducationLevel": 1,
        "BMI": 28.4, "Smoking": 0, "AlcoholConsumption": 8.5, "PhysicalActivity": 4.5,
        "DietQuality": 5.2, "SleepQuality": 6.4,
        "FamilyHistoryAlzheimers": 1, "CardiovascularDisease": 0, "Diabetes": 1,
        "Depression": 1, "HeadInjury": 0, "Hypertension": 1,
        "SystolicBP": 142, "DiastolicBP": 88, "CholesterolTotal": 235.0,
        "CholesterolLDL": 138.0, "CholesterolHDL": 52.0, "CholesterolTriglycerides": 215.0,
        "MMSE": 15.0, "FunctionalAssessment": 6.0, "ADL": 4.5,
        "MemoryComplaints": 0, "BehavioralProblems": 1, "Confusion": 1,
        "Disorientation": 0, "PersonalityChanges": 0, "DifficultyCompletingTasks": 1,
        "Forgetfulness": 1,
    },
    "Profil Risiko Tinggi (Indikasi Kuat Alzheimer)": {
        "Age": 82, "Gender": 1, "Ethnicity": 0, "EducationLevel": 0,
        "BMI": 29.8, "Smoking": 1, "AlcoholConsumption": 12.4, "PhysicalActivity": 2.1,
        "DietQuality": 3.4, "SleepQuality": 5.2,
        "FamilyHistoryAlzheimers": 1, "CardiovascularDisease": 1, "Diabetes": 1,
        "Depression": 1, "HeadInjury": 0, "Hypertension": 1,
        "SystolicBP": 158, "DiastolicBP": 96, "CholesterolTotal": 262.0,
        "CholesterolLDL": 164.0, "CholesterolHDL": 38.0, "CholesterolTriglycerides": 295.0,
        "MMSE": 8.4, "FunctionalAssessment": 1.9, "ADL": 1.7,
        "MemoryComplaints": 1, "BehavioralProblems": 1, "Confusion": 1,
        "Disorientation": 1, "PersonalityChanges": 1, "DifficultyCompletingTasks": 1,
        "Forgetfulness": 1,
    },
}
