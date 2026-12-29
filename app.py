"""
Machine failure risk app
Move the sliders, see the failure risk, and see which readings pushed it up or down.

Run on your laptop:
    pip install -r requirements.txt
    streamlit run app.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
RANDOM_STATE = 42

# Same columns as the notebook, with ( ) instead of [ ] because XGBoost doesn't allow [ ] in names
SENSORS = ["Air temperature (K)", "Process temperature (K)", "Rotational speed (rpm)",
           "Torque (Nm)", "Tool wear (min)"]
NEW_FEATURES = ["Temp diff (K)", "Power (W)", "Strain (min*Nm)"]
NUMERIC = SENSORS + NEW_FEATURES
CATEGORICAL = ["Type"]

st.set_page_config(page_title="Machine failure risk", page_icon="⚙️", layout="wide")


def add_features(df):
    """The three engineering features from the notebook (Step 4)."""
    df = df.copy()
    df["Temp diff (K)"] = df["Process temperature (K)"] - df["Air temperature (K)"]
    df["Power (W)"] = df["Torque (Nm)"] * df["Rotational speed (rpm)"] * 2 * np.pi / 60
    df["Strain (min*Nm)"] = df["Tool wear (min)"] * df["Torque (Nm)"]
    return df


@st.cache_data(show_spinner="Loading the AI4I 2020 data...")
def load_data():
    """Read the data from UCI. If that fails, use ai4i2020.csv placed next to app.py."""
    try:
        df = pd.read_csv(DATA_URL)
    except Exception:
        df = pd.read_csv("ai4i2020.csv")
    df.columns = [c.replace("[", "(").replace("]", ")") for c in df.columns]
    return add_features(df)


@st.cache_resource(show_spinner="Training the XGBoost model (first time only)...")
def train(df):
    X = df[NUMERIC + CATEGORICAL]
    y = df["Machine failure"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    n_ok, n_fail = (y_train == 0).sum(), (y_train == 1).sum()
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])),
        ("model", XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4,
                                subsample=0.8, colsample_bytree=0.8,
                                scale_pos_weight=n_ok / n_fail, eval_metric="aucpr",
                                random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    # Out-of-fold probabilities on the training rows, used to pick the alarm level by cost
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

    pipe.fit(X_train, y_train)
    test_prob = pipe.predict_proba(X_test)[:, 1]

    prep = pipe.named_steps["prep"]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    return pipe, explainer, names, oof, y_train.values, test_prob, y_test.values


def cheapest_threshold(oof, y_true, cost_miss, cost_false):
    thresholds = np.linspace(0.05, 0.95, 91)
    costs = []
    for t in thresholds:
        pred = oof >= t
        costs.append(((~pred) & (y_true == 1)).sum() * cost_miss + (pred & (y_true == 0)).sum() * cost_false)
    return float(thresholds[int(np.argmin(costs))])


# ---------------- Load data and model ----------------
try:
    data = load_data()
except Exception:
    st.error("I couldn't download the data. Download ai4i2020.csv from "
             "https://archive.ics.uci.edu/dataset/601 and put it in the same folder as app.py.")
    st.stop()

pipe, explainer, feature_names, oof, y_train, test_prob, y_test = train(data)

# ---------------- Sidebar: costs and alarm level ----------------
st.sidebar.header("Costs (example numbers)")
cost_miss = st.sidebar.number_input("Cost of a missed failure (Rs)", 1000, 1_000_000, 50_000, step=5_000)
cost_false = st.sidebar.number_input("Cost of a false alarm (Rs)", 500, 500_000, 5_000, step=500)
threshold = cheapest_threshold(oof, y_train, cost_miss, cost_false)
st.sidebar.markdown(f"**Alarm level chosen by cost: {threshold:.2f}**")
st.sidebar.caption("The app picks the alarm level with the lowest total cost on the training data. "
                   "Raise the cost of a missed failure and the alarm becomes more sensitive.")

pred = (test_prob >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
st.sidebar.header("On the hidden test data")
st.sidebar.write(f"Caught **{tp}** of **{tp + fn}** failures, with **{fp}** false alarms.")

# ---------------- Main page ----------------
st.title("⚙️ Machine failure risk")
st.write("Set the machine's current readings. The model (XGBoost, trained on the AI4I 2020 "
         "milling machine data) gives the chance of failure and shows why.")

col1, col2 = st.columns(2)
with col1:
    product = st.selectbox("Product type", ["L", "M", "H"],
                           format_func=lambda t: {"L": "L (low quality)", "M": "M (medium)", "H": "H (high)"}[t])
    air = st.slider("Air temperature (K)", 295.0, 305.0, 300.0, 0.1)
    process = st.slider("Process temperature (K)", 305.0, 314.0, 310.0, 0.1)
with col2:
    rpm = st.slider("Rotational speed (rpm)", 1150, 2900, 1500, 10)
    torque = st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.5)
    wear = st.slider("Tool wear (min)", 0, 255, 50, 1)

reading = add_features(pd.DataFrame([{
    "Air temperature (K)": air, "Process temperature (K)": process,
    "Rotational speed (rpm)": rpm, "Torque (Nm)": torque, "Tool wear (min)": wear, "Type": product}]))
risk = float(pipe.predict_proba(reading[NUMERIC + CATEGORICAL])[0, 1])

st.divider()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Failure risk", f"{risk:.0%}")
c2.metric("Temp diff (K)", f"{reading['Temp diff (K)'][0]:.1f}")
c3.metric("Power (W)", f"{reading['Power (W)'][0]:,.0f}")
c4.metric("Strain (min*Nm)", f"{reading['Strain (min*Nm)'][0]:,.0f}")
st.progress(min(risk, 1.0))

if risk >= threshold:
    st.error(f"ALARM: plan maintenance. Risk {risk:.0%} is above the alarm level of {threshold:.0%}.")
else:
    st.success(f"OK: keep running. Risk {risk:.0%} is below the alarm level of {threshold:.0%}.")

# ---------------- Why? SHAP for this one reading ----------------
st.subheader("Why this risk?")
row_ready = pd.DataFrame(pipe.named_steps["prep"].transform(reading[NUMERIC + CATEGORICAL]),
                         columns=feature_names)
sv = explainer(row_ready)[0]

pushes = pd.Series(sv.values, index=feature_names).sort_values(key=np.abs, ascending=False)
for name, value in pushes.head(3).items():
    word = "raises" if value > 0 else "lowers"
    st.write(f"- **{name}** = {row_ready[name][0]:,.1f} {word} the risk")

plt.figure()
shap.plots.waterfall(sv, max_display=8, show=False)
st.pyplot(plt.gcf(), clear_figure=True)
plt.close("all")
st.caption("Red bars push towards failure, blue bars push towards OK. The numbers are in log-odds, "
           "the scale the model uses inside. Bigger red = stronger reason for the alarm.")

with st.expander("Try these examples"):
    st.write("- Worn tool under heavy load: type L, torque 65, tool wear 220, speed 1300")
    st.write("- Poor cooling: process temperature only 8 K above air, speed below 1380")
    st.write("- Healthy: type M, torque 40, tool wear 20, speed 1500")
