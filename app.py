from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(page_title="Employee Salary Analysis", page_icon="💼", layout="wide")

TARGET = "Base_Salary"
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f5f8ff 0%, #f8f5ff 48%, #eef9fb 100%);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #eaf4ff 0%, #f3efff 100%);
        border-right: 1px solid #dce7f5;
    }
    .block-container { padding-top: 1.7rem; padding-bottom: 2.5rem; }
    .hero-card {
        padding: 1.8rem 2rem;
        margin-bottom: 1.2rem;
        border-radius: 22px;
        color: #fff;
        background: linear-gradient(115deg, #126782 0%, #3869c8 55%, #7652bd 100%);
        box-shadow: 0 12px 30px rgba(46, 78, 150, .18);
    }
    .hero-card .eyebrow {
        margin-bottom: .35rem;
        color: #d8f4ff;
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .16em;
    }
    .hero-card h1 { margin: 0; color: #fff; font-size: 2.25rem; }
    .hero-card p { margin: .55rem 0 0; color: #edf6ff; font-size: 1rem; }
    [data-testid="stMetric"] {
        padding: 1rem 1.1rem;
        border: 1px solid #dbe7fa;
        border-radius: 16px;
        background: linear-gradient(145deg, #fff 0%, #edf5ff 100%);
        box-shadow: 0 5px 16px rgba(41, 72, 126, .08);
    }
    [data-testid="stMetricLabel"] { color: #4d5f7d; }
    [data-testid="stMetricValue"] { color: #176b91; }
    [data-testid="stTabs"] [role="tab"] {
        border-radius: 12px 12px 0 0;
        padding: .6rem 1rem;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: #fff;
        background: linear-gradient(110deg, #167b9b, #6656bd);
    }
    [data-testid="stDataFrame"] { border: 1px solid #dce6f4; border-radius: 12px; }
    .stButton > button[kind="primary"],
    [data-testid="stFormSubmitButton"] button {
        border: 0;
        border-radius: 10px;
        color: #fff;
        background: linear-gradient(110deg, #147b9b, #6656bd);
    }
    </style>
    """,
    unsafe_allow_html=True,
)
CATEGORICAL_COLS = ["Department", "Department_Name", "Division", "Gender", "Grade"]
NUMERICAL_COLS = ["Overtime_Pay", "Longevity_Pay"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERICAL_COLS
REQUIRED_COLS = FEATURE_COLS + [TARGET]
PUBLIC_DATASET_URL = (
    "https://data.montgomerycountymd.gov/api/views/njz9-yp4y/rows.csv"
    "?accessType=DOWNLOAD"
)
PUBLIC_DATASET_LABEL = "Montgomery County Employee Salaries (2022) — Open Data Portal"


def find_local_csv():
    """Look for the notebook's CSV beside this app or in its Colab location."""
    candidates = [
        Path(__file__).resolve().parent / "Employee_Salaries.csv",
        Path.cwd() / "Employee_Salaries.csv",
        Path("/content/Employee_Salaries.csv"),
    ]
    return next((path for path in candidates if path.is_file()), None)


@st.cache_data(ttl=24 * 60 * 60, show_spinner="Loading the public salary dataset…")
def load_public_dataset():
    """Load the official 2022 dataset when no upload or local CSV is available."""
    return pd.read_csv(PUBLIC_DATASET_URL)


@st.cache_resource(show_spinner="Training the Linear Regression model…")
def fit_model(data):
    """Fit and evaluate the same preprocessing and estimator used in the notebook."""
    clean = data.copy()
    clean[TARGET] = pd.to_numeric(clean[TARGET], errors="coerce")
    for column in NUMERICAL_COLS:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    for column in CATEGORICAL_COLS:
        clean[column] = clean[column].map(
            lambda value: str(value).strip() if pd.notna(value) else np.nan
        )
    clean = clean.dropna(subset=[TARGET]).copy()
    if len(clean) < 5:
        raise ValueError("At least five rows with a valid Base_Salary are required.")
    if clean[NUMERICAL_COLS].notna().sum().eq(0).any():
        raise ValueError("Overtime_Pay and Longevity_Pay must each have at least one numeric value.")

    X = clean[FEATURE_COLS]
    y = clean[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, NUMERICAL_COLS),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ]
    )
    model = Pipeline(
        steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R²": r2_score(y_test, predictions),
    }
    return model, clean, metrics, len(X_train), len(X_test)


def money(value):
    return f"${value:,.2f}"


st.markdown(
    """
    <div class="hero-card">
        <div class="eyebrow">PEOPLE ANALYTICS</div>
        <h1>Employee Salary Analysis</h1>
        <p>Explore salary patterns, review model performance, and estimate employee base salary.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Data source")
    uploaded_file = st.file_uploader(
        "Upload Employee_Salaries.csv", type=["csv"], help="The app expects the columns listed below."
    )
    local_csv = find_local_csv() if uploaded_file is None else None
    if uploaded_file is not None:
        try:
            raw_data = pd.read_csv(uploaded_file)
            source_label = uploaded_file.name
        except Exception as exc:
            st.error(f"Could not read the uploaded CSV: {exc}")
            st.stop()
    elif local_csv is not None:
        try:
            raw_data = pd.read_csv(local_csv)
            source_label = str(local_csv)
            st.caption(f"Using local file: {local_csv.name}")
        except Exception as exc:
            st.error(f"Could not read {local_csv.name}: {exc}")
            st.stop()
    else:
        try:
            raw_data = load_public_dataset()
            source_label = PUBLIC_DATASET_LABEL
            st.caption("Using the official 2022 salary dataset from Montgomery County.")
        except Exception as exc:
            st.error(f"Could not load the public dataset: {exc}")
            st.stop()

missing_cols = sorted(set(REQUIRED_COLS) - set(raw_data.columns))
if missing_cols:
    st.error("The CSV is missing required columns: " + ", ".join(missing_cols))
    st.stop()

try:
    model, clean_data, metrics, train_size, test_size = fit_model(raw_data[REQUIRED_COLS])
except Exception as exc:
    st.error(f"The model could not be trained: {exc}")
    st.stop()

st.caption(f"Data source: {source_label} · {len(clean_data):,} usable rows")
overview_tab, estimate_tab, weights_tab = st.tabs(
    ["Dataset overview", "Salary estimate", "Model weights"]
)

with overview_tab:
    st.subheader("Holdout evaluation")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Mean absolute error", money(metrics["MAE"]))
    metric_cols[1].metric("Root mean squared error", money(metrics["RMSE"]))
    metric_cols[2].metric("R² score", f"{metrics['R²']:.4f}")
    st.caption(
        f"Linear Regression · {train_size:,} training rows · {test_size:,} test rows · "
        "80/20 split with random_state=42"
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Base Salary distribution**")
        counts, edges = np.histogram(clean_data[TARGET], bins=20)
        salary_ranges = [
            f"{money(edges[index])}–{money(edges[index + 1])}"
            for index in range(len(counts))
        ]
        salary_histogram = pd.DataFrame(
            {"Employees": counts}, index=pd.Index(salary_ranges, name="Salary range")
        )
        st.bar_chart(salary_histogram)
    with right:
        st.markdown("**Average Base Salary by department**")
        department_salary = (
            clean_data.groupby("Department", dropna=False)[TARGET]
            .mean()
            .sort_values(ascending=False)
            .head(12)
            .sort_values()
        )
        st.bar_chart(department_salary)

    with st.expander("View dataset sample and summary"):
        st.dataframe(clean_data.head(20), width="stretch")
        st.dataframe(clean_data[REQUIRED_COLS].describe(include="all").T, width="stretch")

with estimate_tab:
    st.subheader("Estimate an employee's Base Salary")
    st.write("Choose employee attributes and pay details, then select **Estimate salary**.")

    departments = sorted(clean_data["Department"].dropna().unique().tolist())
    if not departments:
        st.warning("No Department values are available in this dataset.")
        st.stop()

    with st.form("salary_estimate_form"):
        department = st.selectbox("Department", departments)
        department_rows = clean_data[clean_data["Department"] == department]
        department_names = sorted(department_rows["Department_Name"].dropna().unique().tolist())
        divisions = sorted(department_rows["Division"].dropna().unique().tolist())
        genders = sorted(clean_data["Gender"].dropna().unique().tolist())
        grades = sorted(clean_data["Grade"].dropna().unique().tolist())

        col_a, col_b = st.columns(2)
        with col_a:
            department_name = st.selectbox(
                "Department name", department_names or ["Unknown"]
            )
            division = st.selectbox("Division", divisions or ["Unknown"])
            gender = st.selectbox("Gender", genders + ["Unknown"])
        with col_b:
            grade = st.selectbox("Grade", grades + ["Unknown"])
            overtime_default = float(clean_data["Overtime_Pay"].median())
            overtime_pay = st.number_input(
                "Overtime pay ($)", min_value=0.0, value=overtime_default, step=100.0
            )
            longevity_default = float(clean_data["Longevity_Pay"].median())
            longevity_pay = st.number_input(
                "Longevity pay ($)", min_value=0.0, value=longevity_default, step=100.0
            )
        submitted = st.form_submit_button("Estimate salary", type="primary")

    if submitted:
        employee = pd.DataFrame(
            [
                {
                    "Department": department,
                    "Department_Name": department_name,
                    "Division": division,
                    "Gender": gender,
                    "Grade": grade,
                    "Overtime_Pay": overtime_pay,
                    "Longevity_Pay": longevity_pay,
                }
            ],
            columns=FEATURE_COLS,
        )
        estimate = float(model.predict(employee)[0])
        st.success(f"Estimated Base Salary: {money(estimate)}")
        st.caption(
            "This is a model estimate based on the uploaded dataset and selected attributes. "
            "It is not an official pay determination."
        )

with weights_tab:
    st.subheader("Learned Linear Regression coefficients")
    fitted_preprocessor = model.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    coefficients = model.named_steps["regressor"].coef_
    coefficient_table = pd.DataFrame(
        {"Feature": feature_names, "Coefficient": coefficients}
    )
    coefficient_table["Absolute coefficient"] = coefficient_table["Coefficient"].abs()
    coefficient_table = coefficient_table.sort_values(
        "Absolute coefficient", ascending=False
    ).drop(columns="Absolute coefficient")
    st.metric("Intercept", money(float(model.named_steps["regressor"].intercept_)))
    st.caption(
        "Numeric inputs are standardized before fitting, so their coefficients represent "
        "a one-standard-deviation change. One-hot encoded category coefficients are learned "
        "associations and should not be read as causal effects."
    )
    st.dataframe(coefficient_table, hide_index=True, width="stretch")
    st.download_button(
        "Download coefficients as CSV",
        coefficient_table.to_csv(index=False).encode("utf-8"),
        file_name="linear_regression_coefficients.csv",
        mime="text/csv",
    )
