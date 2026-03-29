import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ── PAGE CONFIG ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide"
)

# ── CUSTOM CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    body { background-color: #0f0f1a; }
    .stApp { background-color: #0f0f1a; }

    h1, h2, h3, h4 { color: #e2e8f0 !important; }
    p, label, .stMarkdown { color: #cbd5e1 !important; }

    .metric-card {
        background: #1e1b2e;
        border: 1px solid #3d3a52;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #06b6d4;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .predict-result {
        background: linear-gradient(135deg, #7c3aed22, #06b6d422);
        border: 1px solid #7c3aed;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        margin-top: 16px;
    }
    .predict-score {
        font-size: 3.5rem;
        font-weight: 900;
        color: #7c3aed;
    }
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #06b6d4);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 700;
        width: 100%;
    }
    .stButton > button:hover {
        opacity: 0.9;
        transform: scale(1.02);
    }
    .stSlider > div { color: #e2e8f0 !important; }
    div[data-testid="stSelectbox"] label { color: #e2e8f0 !important; }
    div[data-testid="metric-container"] {
        background: #1e1b2e;
        border: 1px solid #3d3a52;
        border-radius: 10px;
        padding: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ── COLORS ───────────────────────────────────────────────────────
ACCENT='#7c3aed'; PINK='#ec4899'; CYAN='#06b6d4'
GREEN='#10b981'; TEXT='#e2e8f0'; CARD='#1e1b2e'

# ── HEADER ───────────────────────────────────────────────────────
st.markdown("# 🎓 Student Score Predictor")
st.markdown("**ML-powered math score prediction** using Linear Regression · Built with Scikit-learn & Streamlit")
st.markdown("---")

# ── LOAD & TRAIN ─────────────────────────────────────────────────
@st.cache_data
def load_and_train(df):
    df = df.copy()
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    le = LabelEncoder()
    df['gender_enc']   = le.fit_transform(df['gender'])
    df['lunch_enc']    = le.fit_transform(df['lunch'])
    df['testprep_enc'] = le.fit_transform(df['test_preparation_course'])

    features = ['reading_score','writing_score','lunch_enc','testprep_enc','gender_enc']
    X = df[features]
    y = df['math_score']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2   = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return model, df, X_train, X_test, y_train, y_test, y_pred, r2, rmse

# ── SIDEBAR — FILE UPLOAD ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📂 Upload Dataset")
    uploaded = st.file_uploader("Upload students.csv", type=["csv"])
    st.markdown("---")
    st.markdown("**Expected columns:**")
    st.code("gender\nrace_ethnicity\nparental_level_of_education\nlunch\ntest_preparation_course\nmath_score\nreading_score\nwriting_score")
    st.markdown("---")
    st.markdown("**Built by** [Sonika Deshwal](https://linkedin.com/in/sonikadeshwal)")
    st.markdown("**GitHub** [sonikadeshwal](https://github.com/sonikadeshwal)")

# ── LOAD DATA ────────────────────────────────────────────────────
if uploaded:
    df_raw = pd.read_csv(uploaded)
else:
    # use bundled CSV
    try:
        df_raw = pd.read_csv("students.csv")
        st.info("Using bundled dataset. Upload your own CSV in the sidebar for custom data.")
    except:
        st.error("students.csv not found. Please upload a CSV file from the sidebar.")
        st.stop()

model, df, X_train, X_test, y_train, y_test, y_pred, r2, rmse = load_and_train(df_raw)

# ── METRICS ROW ──────────────────────────────────────────────────
st.markdown("### 📊 Model Performance")
c1, c2, c3, c4 = st.columns(4)
c1.metric("R² Score",      f"{r2:.4f}",      "Explained Variance")
c2.metric("RMSE",          f"{rmse:.2f}",    "Points Error")
c3.metric("Train Samples", str(len(X_train)), "80% of data")
c4.metric("Test Samples",  str(len(X_test)),  "20% of data")

st.markdown("---")

# ── TWO COLUMN LAYOUT ─────────────────────────────────────────────
left, right = st.columns([1, 2])

# ── LEFT — PREDICTION FORM ───────────────────────────────────────
with left:
    st.markdown("### 🔮 Predict Math Score")
    reading  = st.slider("Reading Score",  0, 100, 72)
    writing  = st.slider("Writing Score",  0, 100, 68)
    lunch    = st.selectbox("Lunch Type",    ["standard", "free/reduced"])
    testprep = st.selectbox("Test Prep",     ["completed", "none"])
    gender   = st.selectbox("Gender",        ["male", "female"])

    if st.button("Predict Now"):
        lunch_enc    = 1 if lunch    == "standard"  else 0
        testprep_enc = 0 if testprep == "completed" else 1
        gender_enc   = 1 if gender   == "male"      else 0

        inp = pd.DataFrame([{
            'reading_score': reading,
            'writing_score': writing,
            'lunch_enc':     lunch_enc,
            'testprep_enc':  testprep_enc,
            'gender_enc':    gender_enc
        }])
        score = model.predict(inp)[0]
        score = max(0, min(100, score))

        grade = "A+" if score>=90 else "A" if score>=80 else "B" if score>=70 else "C" if score>=60 else "D"

        st.markdown(f"""
        <div class="predict-result">
            <div style="color:#94a3b8;font-size:0.9rem;margin-bottom:8px">Predicted Math Score</div>
            <div class="predict-score">{score:.1f}</div>
            <div style="color:#10b981;font-size:1.2rem;font-weight:700;margin-top:8px">Grade : {grade}</div>
        </div>
        """, unsafe_allow_html=True)

# ── RIGHT — CHARTS ───────────────────────────────────────────────
with right:
    st.markdown("### 📈 Model Visualizations")

    tab1, tab2, tab3 = st.tabs(["Actual vs Predicted", "Score Distributions", "Test Prep Impact"])

    def dark_fig(w=8, h=4):
        fig, ax = plt.subplots(figsize=(w, h), facecolor='#0f0f1a')
        ax.set_facecolor(CARD)
        ax.tick_params(colors=TEXT)
        for sp in ax.spines.values(): sp.set_edgecolor('#3d3a52')
        return fig, ax

    with tab1:
        fig, ax = dark_fig()
        ax.scatter(y_test, y_pred, alpha=0.75, color=ACCENT, edgecolors=PINK, linewidths=0.5, s=60)
        ax.plot([20,100],[20,100],'w--',linewidth=1.5,label='Perfect fit')
        ax.set_xlabel('Actual Score', color=TEXT); ax.set_ylabel('Predicted Score', color=TEXT)
        ax.set_title('Actual vs Predicted Math Score', color=TEXT, fontweight='bold')
        ax.legend(labelcolor=TEXT, facecolor=CARD)
        st.pyplot(fig)

    with tab2:
        fig, ax = dark_fig()
        for col, c, lbl in zip(['math_score','reading_score','writing_score'],
                                [ACCENT, CYAN, GREEN], ['Math','Reading','Writing']):
            ax.hist(df[col], bins=20, alpha=0.55, color=c, label=lbl, edgecolor='none')
        ax.set_xlabel('Score', color=TEXT); ax.set_ylabel('Count', color=TEXT)
        ax.set_title('Score Distributions', color=TEXT, fontweight='bold')
        ax.legend(labelcolor=TEXT, facecolor=CARD)
        st.pyplot(fig)

    with tab3:
        fig, ax = dark_fig()
        prep_avg = df.groupby('test_preparation_course')[['math_score','reading_score','writing_score']].mean()
        x = np.arange(3); w = 0.35
        bars1 = ax.bar(x - w/2, prep_avg.loc['completed'], w, color=ACCENT, label='Completed', edgecolor='none')
        bars2 = ax.bar(x + w/2, prep_avg.loc['none'],      w, color=CYAN,   label='None',      edgecolor='none')
        ax.set_xticks(x); ax.set_xticklabels(['Math','Reading','Writing'], color=TEXT)
        ax.set_ylabel('Avg Score', color=TEXT)
        ax.set_title('Scores by Test Preparation', color=TEXT, fontweight='bold')
        ax.legend(labelcolor=TEXT, facecolor=CARD)
        st.pyplot(fig)

st.markdown("---")

# ── DATA PREVIEW ─────────────────────────────────────────────────
with st.expander("🔍 View Raw Dataset"):
    st.dataframe(df_raw.head(20), use_container_width=True)
    st.caption(f"Showing 20 of {len(df_raw)} rows")
