import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_bundle():
    return joblib.load("titanic_model.joblib")

bundle = load_bundle()
model = bundle["model"]
scaler = bundle["scaler"]
columns = bundle["columns"]

st.title("🚢 Titanic Survival Prediction")
st.write(
    "Enter passenger details to predict survival using the tuned **Random Forest** model "
    "(**81.6%** test accuracy · **76.5%** precision · **75.4%** recall · **75.9%** F1-score)."
)

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
    sex = st.selectbox("Sex", ["female", "male"], index=1)
    age = st.slider("Age", min_value=1, max_value=80, value=25)
    title = st.selectbox(
        "Title",
        ["Mr", "Mrs", "Ms", "Master", "Dr", "Rev", "Army", "Nobelity"]
    )

with col2:
    sibsp = st.number_input("Siblings / Spouses Aboard (SibSp)", min_value=0, max_value=8, value=0)
    parch = st.number_input("Parents / Children Aboard (Parch)", min_value=0, max_value=6, value=0)
    cabin = st.selectbox("Cabin Deck", ["M (Unknown)", "A", "B", "C", "D", "E", "F", "G"], index=0)
    embarked = st.selectbox(
        "Port of Embarkation",
        ["S (Southampton)", "C (Cherbourg)", "Q (Queenstown)"],
        index=0
    )

if st.button("Predict Survival", type="primary", use_container_width=True):
    # Match LabelEncoder (alphabetical on strings) from cell [31]
    pclass_enc = {1: 0, 2: 1, 3: 2}[pclass]
    cabin_enc = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "M": 7}[cabin[0]]

    # Age_bin matches bins=[0, 10, 20, 30, 40, 50, 60, 70, 80] from cell [21]
    age_bin_enc = min(max(int((age - 0.01) // 10), 0), 7)

    # Family size string-sorted LabelEncoder from cell [26] & [31]
    fam_size = sibsp + parch + 1
    fam_map = {"1": 0, "11": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8}
    fam_enc = fam_map.get(str(fam_size), 0)

    # Build a single-row DataFrame matching exact 19 columns from cell [32]
    row = pd.DataFrame(np.zeros((1, len(columns))), columns=columns)
    row["Pclass"] = pclass_enc
    row["SibSp"] = sibsp
    row["Parch"] = parch
    row["Cabin"] = cabin_enc
    row["Age_bin"] = age_bin_enc
    row["No_of_family"] = fam_enc

    # One-hot Sex
    row["Sex_0" if sex == "female" else "Sex_1"] = 1

    # One-hot Embarked (C, Q, S)
    emb_map = {"C": "Embarked_0", "Q": "Embarked_1", "S": "Embarked_2"}
    row[emb_map[embarked[0]]] = 1

    # One-hot Title (matches cell [20])
    title_map = {
        "Army": "Title_0",
        "Dr": "Title_1",
        "Master": "Title_2",
        "Mr": "Title_3",
        "Mrs": "Title_4",
        "Ms": "Title_5",
        "Nobelity": "Title_6",
        "Rev": "Title_7"
    }
    row[title_map[title]] = 1

    # Scale with fitted MinMaxScaler and predict
    X_scaled = scaler.transform(row.values)
    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0]

    st.divider()
    if pred == 1:
        st.success(f"**Survived!** — Estimated survival probability: **{prob[1] * 100:.1f}%**")
    else:
        st.error(f"**Did Not Survive** — Estimated survival probability: **{prob[1] * 100:.1f}%**")

    st.progress(float(prob[1]), text=f"Survival Confidence: {prob[1] * 100:.1f}%")