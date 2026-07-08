"""
RiskScope — Cross-Validated Machine Learning for Health Insurance Cost Analysis
Streamlit App
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="RiskScope | Insurance Cost Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent

# ----------------------------------------------------------------------
# CUSTOM CSS — dark, professional, fintech/insurtech aesthetic
# ----------------------------------------------------------------------
st.markdown("""
<style>
:root {
    --rs-bg: #0B1220;
    --rs-panel: #131C2E;
    --rs-accent: #34D1BF;
    --rs-accent2: #6C7BFF;
    --rs-text: #E6EAF2;
    --rs-muted: #8B98B3;
}
.stApp {
    background: radial-gradient(1200px 600px at 10% -10%, #17243d 0%, #0B1220 55%);
    color: var(--rs-text);
}
section[data-testid="stSidebar"] {
    background-color: #0E1728;
    border-right: 1px solid #22314D;
}
h1, h2, h3 { color: var(--rs-text) !important; font-weight: 700; }
.rs-hero {
    padding: 1.6rem 2rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(52,209,191,0.15), rgba(108,123,255,0.10));
    border: 1px solid #22314D;
    margin-bottom: 1.2rem;
}
.rs-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(52,209,191,0.15);
    color: var(--rs-accent);
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    border: 1px solid rgba(52,209,191,0.4);
}
.rs-card {
    background: var(--rs-panel);
    border: 1px solid #22314D;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}
.rs-metric-big {
    font-size: 2.6rem;
    font-weight: 800;
    color: var(--rs-accent);
    margin: 0;
}
.rs-metric-label {
    color: var(--rs-muted);
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
div[data-testid="stMetricValue"] { color: var(--rs-accent); }
.stButton>button {
    background: linear-gradient(135deg, var(--rs-accent), var(--rs-accent2));
    color: #06111F;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.4rem;
    width: 100%;
}
.stButton>button:hover { filter: brightness(1.08); }
hr { border-color: #22314D; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# LOAD ARTIFACTS (cached so they're loaded once per session)
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "riskscope_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "insurance_data.csv")

@st.cache_data
def load_cv_results():
    try:
        return pd.read_csv(BASE_DIR / "cv_results.csv")
    except FileNotFoundError:
        return None

model = load_model()
df = load_data()
cv_df = load_cv_results()

NUMERIC_FEATURES = ["age", "bmi", "children", "annual_income", "hospital_visits_last_year"]
CATEGORICAL_FEATURES = ["sex", "smoker", "region", "exercise_frequency",
                         "pre_existing_condition", "alcohol_consumption"]

# ----------------------------------------------------------------------
# HERO HEADER
# ----------------------------------------------------------------------
st.markdown("""
<div class="rs-hero">
    <span class="rs-badge">CROSS-VALIDATED ML</span>
    <h1 style="margin-top:0.6rem; margin-bottom:0.2rem;">🏥 RiskScope</h1>
    <p style="color:#8B98B3; font-size:1.05rem; margin-bottom:0;">
        Predict health insurance premiums instantly, backed by 5-fold cross-validated regression
        trained on 10,000 policyholder records.
    </p>
</div>
""", unsafe_allow_html=True)

tab_predict, tab_insights, tab_about = st.tabs(["💰 Predict Cost", "📊 Model Insights", "ℹ️ About RiskScope"])

# ========================================================================
# TAB 1 — PREDICTION
# ========================================================================
with tab_predict:
    left, right = st.columns([1, 1.3], gap="large")

    with left:
        st.markdown("### Applicant Profile")
        with st.form("predict_form"):
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age", 18, 64, 30)
                bmi = st.slider("BMI", 15.0, 55.0, 26.5, step=0.1)
                children = st.selectbox("Children / Dependents", [0, 1, 2, 3, 4, 5], index=0)
                sex = st.radio("Sex", ["male", "female"], horizontal=True)
            with c2:
                smoker = st.radio("Smoker", ["no", "yes"], horizontal=True)
                region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
                exercise_frequency = st.select_slider(
                    "Exercise Frequency", options=["none", "low", "moderate", "high"], value="moderate"
                )
                alcohol_consumption = st.select_slider(
                    "Alcohol Consumption", options=["none", "moderate", "heavy"], value="none"
                )

            pre_existing_condition = st.radio("Pre-existing Condition", ["no", "yes"], horizontal=True)
            annual_income = st.number_input("Annual Income (₹)", min_value=15000, max_value=400000,
                                             value=60000, step=1000)
            hospital_visits_last_year = st.slider("Hospital Visits Last Year", 0, 12, 1)

            submitted = st.form_submit_button("🔮 Predict Insurance Cost")

    with right:
        if submitted:
            input_df = pd.DataFrame([{
                "age": age, "sex": sex, "bmi": bmi, "children": children,
                "smoker": smoker, "region": region,
                "exercise_frequency": exercise_frequency,
                "pre_existing_condition": pre_existing_condition,
                "alcohol_consumption": alcohol_consumption,
                "annual_income": annual_income,
                "hospital_visits_last_year": hospital_visits_last_year,
            }])

            prediction = model.predict(input_df)[0]
            prediction = max(prediction, 0)

            st.markdown(f"""
            <div class="rs-card">
                <div class="rs-metric-label">Predicted Annual Premium</div>
                <p class="rs-metric-big">₹ {prediction:,.2f}</p>
                <div class="rs-metric-label">≈ ₹ {prediction/12:,.2f} / month</div>
            </div>
            """, unsafe_allow_html=True)

            # ---- Percentile vs dataset ----
            percentile = (df["charges"] < prediction).mean() * 100
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=percentile,
                title={"text": "Percentile vs All Policyholders", "font": {"color": "#E6EAF2"}},
                number={"suffix": "%", "font": {"color": "#34D1BF"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8B98B3"},
                    "bar": {"color": "#34D1BF"},
                    "bgcolor": "#131C2E",
                    "steps": [
                        {"range": [0, 33], "color": "#1B2A44"},
                        {"range": [33, 66], "color": "#22314D"},
                        {"range": [66, 100], "color": "#2C3C5E"},
                    ],
                },
            ))
            fig_gauge.update_layout(height=280, margin=dict(t=50, b=10, l=20, r=20),
                                     paper_bgcolor="rgba(0,0,0,0)", font_color="#E6EAF2")
            st.plotly_chart(fig_gauge, use_container_width=True)

            # ---- Feature contribution breakdown (works when model is linear) ----
            model_step = model.named_steps["model"]
            preproc = model.named_steps["preprocessor"]

            if hasattr(model_step, "coef_"):
                feature_names = (NUMERIC_FEATURES +
                    list(preproc.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)))
                transformed = preproc.transform(input_df)
                if hasattr(transformed, "toarray"):
                    transformed = transformed.toarray()
                contributions = transformed[0] * model_step.coef_
                contrib_series = pd.Series(contributions, index=feature_names)
                contrib_series = contrib_series[contrib_series.abs() > 1].sort_values()

                fig_bar = px.bar(
                    contrib_series, orientation="h",
                    title="What's Driving This Prediction (₹ impact vs. average)",
                    labels={"value": "₹ Impact", "index": ""},
                    color=contrib_series.values,
                    color_continuous_scale=["#6C7BFF", "#34D1BF"],
                )
                fig_bar.update_layout(
                    height=380, showlegend=False, paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EAF2", coloraxis_showscale=False,
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            st.caption(
                "⚠️ This is an illustrative estimate from a model trained on synthetic data — "
                "not a real quote from any insurer."
            )
        else:
            st.info("👈 Fill in the applicant profile and click **Predict Insurance Cost** to see results.")
            st.markdown("#### Dataset Snapshot")
            st.dataframe(df.head(8), use_container_width=True)

# ========================================================================
# TAB 2 — MODEL INSIGHTS
# ========================================================================
with tab_insights:
    st.markdown("### Cross-Validation Results (5-Fold)")
    if cv_df is not None:
        st.dataframe(cv_df, use_container_width=True, hide_index=True)
        fig_cv = px.bar(
            cv_df.sort_values("CV R2 (mean)"), x="CV R2 (mean)", y="Model", orientation="h",
            error_x="CV R2 (std)", color="CV R2 (mean)", color_continuous_scale=["#6C7BFF", "#34D1BF"],
            title="Mean CV R² Score by Model (error bars = std across folds)",
        )
        fig_cv.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#E6EAF2", coloraxis_showscale=False, height=380)
        st.plotly_chart(fig_cv, use_container_width=True)
        best_row = cv_df.sort_values("CV R2 (mean)", ascending=False).iloc[0]
        st.success(f"✅ Deployed model: **{best_row['Model']}** — "
                   f"CV R² = {best_row['CV R2 (mean)']:.4f}, CV RMSE ≈ ₹{best_row['CV RMSE (mean)']:,.0f}")
    else:
        st.warning("cv_results.csv not found — run train_model.py or the notebook first.")

    st.markdown("---")
    st.markdown("### Dataset Exploration")
    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.histogram(df, x="charges", nbins=50, title="Distribution of Charges",
                             color_discrete_sequence=["#34D1BF"])
        fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EAF2")
        st.plotly_chart(fig1, use_container_width=True)
    with c2:
        fig2 = px.box(df, x="smoker", y="charges", color="smoker", title="Charges by Smoker Status",
                       color_discrete_sequence=["#34D1BF", "#6C7BFF"])
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EAF2")
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig3 = px.scatter(df, x="age", y="charges", color="smoker", opacity=0.4,
                           title="Age vs Charges", color_discrete_sequence=["#6C7BFF", "#34D1BF"])
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EAF2")
        st.plotly_chart(fig3, use_container_width=True)
    with c4:
        fig4 = px.bar(df.groupby("region", as_index=False)["charges"].mean(),
                       x="region", y="charges", title="Average Charges by Region",
                       color_discrete_sequence=["#34D1BF"])
        fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EAF2")
        st.plotly_chart(fig4, use_container_width=True)

# ========================================================================
# TAB 3 — ABOUT
# ========================================================================
with tab_about:
    st.markdown("""
    ### About This Project

    **RiskScope** is an end-to-end machine learning system for estimating health insurance premiums.

    **Pipeline:**
    1. **Data** — 10,000 synthetic policyholder records with 11 realistic features
       (demographics, lifestyle, and health-risk indicators).
    2. **Preprocessing** — `StandardScaler` for numeric features, `OneHotEncoder` for categoricals,
       combined in a single `ColumnTransformer`.
    3. **Model Selection** — 5 regressors (Linear Regression, Ridge, Random Forest,
       Gradient Boosting, XGBoost) compared via **5-Fold Cross-Validation** on R², RMSE, and MAE.
    4. **Deployment** — the winning pipeline (preprocessing + model) is serialized with `joblib`
       and served through this Streamlit interface.

    **Why cross-validation matters:** a single train/test split can make a mediocre model look great
    (or a great model look mediocre) purely by chance. Averaging performance across 5 different folds
    gives a far more reliable signal of how the model will behave on unseen applicants.

    **Files in this project:**
    - `insurance_data.csv` — training dataset
    - `RiskScope_Model_Development.ipynb` — full EDA + cross-validation + training notebook
    - `train_model.py` — standalone training script
    - `riskscope_model.pkl` — the final trained pipeline
    - `cv_results.csv` — cross-validation leaderboard
    - `app.py` — this Streamlit app
    - `requirements.txt` — dependencies

    ---
    *Built for educational purposes. Predictions are illustrative and not a substitute for a real insurance quote.*
    """)
