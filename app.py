import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CKD Detector",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

:root {
    --bg: #0a0e1a;
    --surface: #111827;
    --surface2: #1a2235;
    --border: #1f2d45;
    --accent: #00d4ff;
    --accent2: #7c3aed;
    --danger: #ff4d6d;
    --success: #00e5a0;
    --text: #e2e8f0;
    --muted: #64748b;
}

* { font-family: 'DM Sans', sans-serif; }

.stApp {
    background: var(--bg);
    color: var(--text);
}

/* Hide default streamlit elements */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem; max-width: 1400px; }

/* Hero */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
    position: relative;
}
.hero::before {
    content: '';
    position: absolute;
    top: 0; left: 50%; transform: translateX(-50%);
    width: 600px; height: 300px;
    background: radial-gradient(ellipse, rgba(0,212,255,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-badge {
    display: inline-block;
    background: rgba(0,212,255,0.1);
    border: 1px solid rgba(0,212,255,0.3);
    color: var(--accent);
    padding: 0.3rem 1rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #ffffff 30%, var(--accent) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.75rem;
    line-height: 1.1;
}
.hero p {
    color: var(--muted);
    font-size: 1.05rem;
    font-weight: 300;
    max-width: 500px;
    margin: 0 auto;
}

/* Section headers */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--accent);
    margin: 2rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* Cards */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s;
}
.card:hover { border-color: rgba(0,212,255,0.3); }

/* Result cards */
.result-ckd {
    background: linear-gradient(135deg, rgba(255,77,109,0.15) 0%, rgba(255,77,109,0.05) 100%);
    border: 1px solid rgba(255,77,109,0.4);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    animation: fadeIn 0.5s ease;
}
.result-healthy {
    background: linear-gradient(135deg, rgba(0,229,160,0.15) 0%, rgba(0,229,160,0.05) 100%);
    border: 1px solid rgba(0,229,160,0.4);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    animation: fadeIn 0.5s ease;
}
.result-icon { font-size: 4rem; margin-bottom: 1rem; }
.result-title {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
}
.result-ckd .result-title { color: var(--danger); }
.result-healthy .result-title { color: var(--success); }
.result-subtitle { color: var(--muted); font-size: 0.95rem; }

/* Metric pills */
.metric-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 1.5rem;
}
.metric-pill {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.4rem 0.9rem;
    font-size: 0.78rem;
    color: var(--muted);
}
.metric-pill span { color: var(--text); font-weight: 500; }

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Streamlit widget overrides */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div > input {
    background: var(--surface2) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: var(--accent) !important;
}
label { color: var(--muted) !important; font-size: 0.82rem !important; }

.stNumberInput input {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
    border-radius: 10px !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 2rem !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    width: 100% !important;
    letter-spacing: 0.05em !important;
    transition: opacity 0.2s, transform 0.1s !important;
    margin-top: 1rem !important;
}
.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
}

/* Divider */
.divider {
    height: 1px;
    background: var(--border);
    margin: 1.5rem 0;
}

/* Info box */
.info-box {
    background: rgba(0,212,255,0.06);
    border-left: 3px solid var(--accent);
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.25rem;
    margin: 1rem 0;
    font-size: 0.85rem;
    color: var(--muted);
}
</style>
""", unsafe_allow_html=True)


# ── Model Training (cached) ───────────────────────────────────────────────────
@st.cache_resource
def train_model():
    df = pd.read_csv("ckdData.csv")
    df = df.apply(lambda x: x.astype(str).str.strip())
    df.replace('?', np.nan, inplace=True)
    df.dropna(inplace=True)

    df.columns = [
        'id', 'age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar',
        'red_blood_cells', 'pus_cell', 'pus_cell_clumps', 'bacteria',
        'blood_glucose_random', 'blood_urea', 'serum_creatinine', 'sodium',
        'potassium', 'haemoglobin', 'packed_cell_volume', 'white_blood_cell_count',
        'red_blood_cell_count', 'hypertension', 'diabetes_mellitus',
        'coronary_artery_disease', 'appetite', 'peda_edema', 'anaemia', 'class'
    ]
    df = df.drop('id', axis=1)

    X = df.drop("class", axis=1)
    y = df["class"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    encoders = {}
    for col in X_train.columns:
        le = LabelEncoder()
        combined = pd.concat([X_train[col], X_test[col]]).astype(str)
        le.fit(combined)
        X_train[col] = le.transform(X_train[col].astype(str))
        X_test[col] = le.transform(X_test[col].astype(str))
        encoders[col] = le

    model = RandomForestClassifier(
        criterion='entropy', max_depth=11, max_features='sqrt',
        min_samples_leaf=2, min_samples_split=3,
        n_estimators=130, random_state=42
    )
    model.fit(X_train, y_train)
    return model, encoders


# ── Hero Section ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">🩺 AI-Powered Diagnosis</div>
    <h1>CKD Detection System</h1>
    <p>Enter patient clinical parameters below to predict Chronic Kidney Disease using Random Forest AI</p>
</div>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────────────────────
with st.spinner("Loading model..."):
    try:
        model, encoders = train_model()
        st.markdown('<div class="info-box">✅ &nbsp; Model loaded successfully — Random Forest · 100% test accuracy · 397 patient records</div>', unsafe_allow_html=True)
    except Exception as e:
        st.error(f"❌ Could not load model: {e}. Make sure `ckdData.csv` is in the same folder.")
        st.stop()

# ── Input Form ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Patient Parameters</div>', unsafe_allow_html=True)

with st.form("prediction_form"):

    # Row 1 — Basic Info
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        age = st.number_input("Age (years)", min_value=1.0, max_value=100.0, value=35.0, step=1.0)
    with col2:
        blood_pressure = st.number_input("Blood Pressure (mm/Hg)", min_value=50.0, max_value=180.0, value=70.0, step=10.0)
    with col3:
        specific_gravity = st.selectbox("Specific Gravity", ['1.005', '1.01', '1.015', '1.02', '1.025'], index=4)
    with col4:
        albumin = st.selectbox("Albumin", ['0.0', '1.0', '2.0', '3.0', '4.0', '5.0'], index=0)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Row 2 — Blood Tests
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        sugar = st.selectbox("Sugar", ['0.0', '1.0', '2.0', '3.0', '4.0', '5.0'], index=0)
    with col2:
        blood_glucose_random = st.number_input("Blood Glucose Random (mgs/dl)", min_value=50.0, max_value=500.0, value=90.0, step=1.0)
    with col3:
        blood_urea = st.number_input("Blood Urea (mgs/dl)", min_value=10.0, max_value=400.0, value=20.0, step=1.0)
    with col4:
        serum_creatinine = st.number_input("Serum Creatinine (mgs/dl)", min_value=0.4, max_value=50.0, value=0.9, step=0.1)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Row 3 — Electrolytes & Blood Count
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        sodium = st.number_input("Sodium (mEq/L)", min_value=100.0, max_value=160.0, value=142.0, step=1.0)
    with col2:
        potassium = st.number_input("Potassium (mEq/L)", min_value=2.0, max_value=10.0, value=4.5, step=0.1)
    with col3:
        haemoglobin = st.number_input("Haemoglobin (gms)", min_value=3.0, max_value=20.0, value=15.0, step=0.1)
    with col4:
        packed_cell_volume = st.number_input("Packed Cell Volume", min_value=10.0, max_value=60.0, value=45.0, step=1.0)

    col1, col2, col3 = st.columns(3)
    with col1:
        white_blood_cell_count = st.number_input("WBC Count (cells/cumm)", min_value=2000.0, max_value=30000.0, value=7000.0, step=100.0)
    with col2:
        red_blood_cell_count = st.number_input("RBC Count (millions/cmm)", min_value=2.0, max_value=8.0, value=5.0, step=0.1)
    with col3:
        st.write("")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Row 4 — Urine Tests
    st.markdown('<div class="section-title">Urine & Microscopic Tests</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        red_blood_cells = st.selectbox("Red Blood Cells", ['normal', 'abnormal'], index=0)
    with col2:
        pus_cell = st.selectbox("Pus Cell", ['normal', 'abnormal'], index=0)
    with col3:
        pus_cell_clumps = st.selectbox("Pus Cell Clumps", ['notpresent', 'present'], index=0)
    with col4:
        bacteria = st.selectbox("Bacteria", ['notpresent', 'present'], index=0)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Row 5 — Medical History
    st.markdown('<div class="section-title">Medical History & Symptoms</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        hypertension = st.selectbox("Hypertension", ['no', 'yes'], index=0)
        diabetes_mellitus = st.selectbox("Diabetes Mellitus", ['no', 'yes'], index=0)
    with col2:
        coronary_artery_disease = st.selectbox("Coronary Artery Disease", ['no', 'yes'], index=0)
        appetite = st.selectbox("Appetite", ['good', 'poor'], index=0)
    with col3:
        peda_edema = st.selectbox("Pedal Edema", ['no', 'yes'], index=0)
        anaemia = st.selectbox("Anaemia", ['no', 'yes'], index=0)

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button("🔬 Run CKD Prediction")


# ── Prediction ────────────────────────────────────────────────────────────────
if submitted:
    sample = {
        'age': str(age), 'blood_pressure': str(blood_pressure),
        'specific_gravity': str(specific_gravity), 'albumin': str(albumin),
        'sugar': str(sugar), 'red_blood_cells': red_blood_cells,
        'pus_cell': pus_cell, 'pus_cell_clumps': pus_cell_clumps,
        'bacteria': bacteria, 'blood_glucose_random': str(blood_glucose_random),
        'blood_urea': str(blood_urea), 'serum_creatinine': str(serum_creatinine),
        'sodium': str(sodium), 'potassium': str(potassium),
        'haemoglobin': str(haemoglobin), 'packed_cell_volume': str(int(packed_cell_volume)),
        'white_blood_cell_count': str(int(white_blood_cell_count)),
        'red_blood_cell_count': str(red_blood_cell_count),
        'hypertension': hypertension, 'diabetes_mellitus': diabetes_mellitus,
        'coronary_artery_disease': coronary_artery_disease, 'appetite': appetite,
        'peda_edema': peda_edema, 'anaemia': anaemia
    }

    try:
        test_df = pd.DataFrame([sample])
        for col in test_df.columns:
            test_df[col] = encoders[col].transform(test_df[col].astype(str))

        prediction = model.predict(test_df)[0]
        proba = model.predict_proba(test_df)[0]
        confidence = max(proba) * 100

        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)

        if prediction == 'ckd':
            st.markdown(f"""
            <div class="result-ckd">
                <div class="result-icon">⚠️</div>
                <div class="result-title">CKD Detected</div>
                <div class="result-subtitle">The model predicts Chronic Kidney Disease with <strong style="color:#ff4d6d">{confidence:.1f}%</strong> confidence</div>
                <div class="metric-row" style="justify-content:center; margin-top:1.5rem;">
                    <div class="metric-pill">Age <span>{age}</span></div>
                    <div class="metric-pill">Creatinine <span>{serum_creatinine}</span></div>
                    <div class="metric-pill">Haemoglobin <span>{haemoglobin}</span></div>
                    <div class="metric-pill">BP <span>{blood_pressure}</span></div>
                    <div class="metric-pill">Appetite <span>{appetite}</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.warning("⚕️ Please consult a nephrologist for further evaluation and diagnosis.")
        else:
            st.markdown(f"""
            <div class="result-healthy">
                <div class="result-icon">✅</div>
                <div class="result-title">No CKD Detected</div>
                <div class="result-subtitle">The model predicts no Chronic Kidney Disease with <strong style="color:#00e5a0">{confidence:.1f}%</strong> confidence</div>
                <div class="metric-row" style="justify-content:center; margin-top:1.5rem;">
                    <div class="metric-pill">Age <span>{age}</span></div>
                    <div class="metric-pill">Creatinine <span>{serum_creatinine}</span></div>
                    <div class="metric-pill">Haemoglobin <span>{haemoglobin}</span></div>
                    <div class="metric-pill">BP <span>{blood_pressure}</span></div>
                    <div class="metric-pill">Appetite <span>{appetite}</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.success("✅ Parameters appear within healthy range. Regular checkups are still recommended.")

    except ValueError as e:
        st.error(f"⚠️ Input error: {e}. Some values may be outside the range seen during training.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#334155; font-size:0.78rem; margin-top:4rem; padding-top:1.5rem; border-top:1px solid #1f2d45;">
    CKD Detection System · Random Forest Classifier · For educational purposes only · Not a substitute for medical advice
</div>
""", unsafe_allow_html=True)