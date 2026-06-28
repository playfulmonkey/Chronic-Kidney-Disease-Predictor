# app.py
# Purpose: Streamlit web application for CKD prediction

import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ─────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────
st.set_page_config(
    page_title="CKD Predictor",
    page_icon="assets/favicon.ico",
    layout="wide"
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
    <style>
    .main { padding: 2rem; }
    .app-title {
        text-align: center;
        color: #ffffff;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        letter-spacing: -0.5px;
    }
    .app-subtitle {
        text-align: center;
        color: #6c757d;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }
    .section-header {
        background-color: #1a1a2e;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.95rem;
        margin: 1.2rem 0 1rem 0;
        letter-spacing: 0.3px;
    }
    .stButton > button {
        width: 100%;
        background-color: #1a1a2e;
        color: white;
        border: none;
        padding: 0.75rem;
        font-size: 1rem;
        font-weight: 600;
        border-radius: 6px;
        cursor: pointer;
        letter-spacing: 0.5px;
    }
    .stButton > button:hover {
        background-color: #16213e;
    }
    </style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()
# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown('<p class="app-title">Chronic Kidney Disease Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="app-subtitle">Enter patient clinical parameters below to assess CKD risk using a trained Random Forest classifier.</p>', unsafe_allow_html=True)
st.divider()

# ─────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Patient Clinical Parameters</div>', unsafe_allow_html=True)

# Row 1 — Basic vitals
col1, col2, col3, col4 = st.columns(4)
with col1:
    age = st.number_input("Age (years)", min_value=1, max_value=100, value=50)
with col2:
    bp = st.number_input("Blood Pressure (mm/Hg)", min_value=50, max_value=180, value=80)
with col3:
    sg = st.selectbox("Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025], index=2)
with col4:
    al = st.selectbox("Albumin", [0, 1, 2, 3, 4, 5], index=0)

# Row 2 — Blood markers
col1, col2, col3, col4 = st.columns(4)
with col1:
    su = st.selectbox("Sugar", [0, 1, 2, 3, 4, 5], index=0)
with col2:
    bgr = st.number_input("Blood Glucose (mgs/dl)", min_value=50, max_value=500, value=120)
with col3:
    bu = st.number_input("Blood Urea (mgs/dl)", min_value=1, max_value=200, value=40)
with col4:
    sc = st.number_input("Serum Creatinine (mgs/dl)", min_value=0.1, max_value=20.0, value=1.2, step=0.1)

# Row 3 — Electrolytes and blood counts
col1, col2, col3, col4 = st.columns(4)
with col1:
    sod = st.number_input("Sodium (mEq/L)", min_value=100, max_value=170, value=135)
with col2:
    pot = st.number_input("Potassium (mEq/L)", min_value=2.0, max_value=10.0, value=4.5, step=0.1)
with col3:
    hemo = st.number_input("Haemoglobin (gms)", min_value=3.0, max_value=18.0, value=12.5, step=0.1)
with col4:
    pcv = st.number_input("Packed Cell Volume", min_value=10, max_value=55, value=38)

# Row 4 — Cell counts
col1, col2, col3, col4 = st.columns(4)
with col1:
    wbcc = st.number_input("WBC Count (cells/cumm)", min_value=2000, max_value=30000, value=8000)
with col2:
    rbcc = st.number_input("RBC Count (millions/cmm)", min_value=2.0, max_value=8.0, value=4.8, step=0.1)
with col3:
    rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"], index=0)
with col4:
    pc = st.selectbox("Pus Cell", ["normal", "abnormal"], index=0)

# Row 5 — Presence indicators
col1, col2, col3, col4 = st.columns(4)
with col1:
    pcc = st.selectbox("Pus Cell Clumps", ["notpresent", "present"], index=0)
with col2:
    ba = st.selectbox("Bacteria", ["notpresent", "present"], index=0)
with col3:
    htn = st.selectbox("Hypertension", ["yes", "no"], index=1)
with col4:
    dm = st.selectbox("Diabetes Mellitus", ["yes", "no"], index=1)

# Row 6 — Comorbidities
col1, col2, col3, col4 = st.columns(4)
with col1:
    cad = st.selectbox("Coronary Artery Disease", ["yes", "no"], index=1)
with col2:
    appet = st.selectbox("Appetite", ["good", "poor"], index=0)
with col3:
    pe = st.selectbox("Pedal Edema", ["yes", "no"], index=1)
with col4:
    ane = st.selectbox("Anaemia", ["yes", "no"], index=1)

st.divider()

# ─────────────────────────────────────────
# ENCODE INPUTS
# ─────────────────────────────────────────
def encode_inputs():
    rbc_enc   = 1 if rbc == "normal" else 0
    pc_enc    = 1 if pc == "normal" else 0
    pcc_enc   = 1 if pcc == "present" else 0
    ba_enc    = 1 if ba == "present" else 0
    htn_enc   = 1 if htn == "yes" else 0
    dm_enc    = 1 if dm == "yes" else 0
    cad_enc   = 1 if cad == "yes" else 0
    appet_enc = 1 if appet == "good" else 0
    pe_enc    = 1 if pe == "yes" else 0
    ane_enc   = 1 if ane == "yes" else 0

    return np.array([[
        age, bp, sg, al, su,
        rbc_enc, pc_enc, pcc_enc, ba_enc,
        bgr, bu, sc, sod, pot, hemo, pcv, wbcc, rbcc,
        htn_enc, dm_enc, cad_enc, appet_enc, pe_enc, ane_enc
    ]])

# ─────────────────────────────────────────
# PREDICT BUTTON
# ─────────────────────────────────────────
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_btn = st.button("Run Prediction")

# ─────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────
if predict_btn:
    input_data   = encode_inputs()
    prediction   = model.predict(input_data)[0]
    probability  = model.predict_proba(input_data)[0]
    ckd_prob     = probability[1] * 100
    not_ckd_prob = probability[0] * 100

    st.divider()
    st.markdown('<div class="section-header">Prediction Results</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    # ── Prediction ──
    with col1:
        st.markdown("**Diagnosis**")
        if prediction == 1:
            st.error("CKD Detected")
            st.caption("The model predicts this patient has Chronic Kidney Disease.")
        else:
            st.success("No CKD Detected")
            st.caption("The model predicts this patient does not have Chronic Kidney Disease.")

    # ── Probability ──
    with col2:
        st.markdown("**Prediction Probability**")
        st.metric("CKD", f"{ckd_prob:.1f}%")
        st.metric("No CKD", f"{not_ckd_prob:.1f}%")
        st.progress(int(ckd_prob))

    # ── Risk Level ──
    with col3:
        st.markdown("**Risk Level**")
        if ckd_prob >= 70:
            st.error("High Risk")
            st.caption("Immediate medical attention recommended.")
        elif ckd_prob >= 40:
            st.warning("Medium Risk")
            st.caption("Further testing and monitoring advised.")
        else:
            st.success("Low Risk")
            st.caption("Patient appears healthy. Routine checkups advised.")

    st.divider()
    st.caption("Disclaimer: This tool is intended for educational and research purposes only. It is not a substitute for professional medical diagnosis or clinical judgment.")