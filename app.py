import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

LABELS = {
    "age": "Age",
    "sex": "Sex (1=Male, 0=Female)",
    "cp": "Chest Pain Type (1-4)",
    "trestbps": "Resting Blood Pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting Blood Sugar >120 (1/0)",
    "restecg": "Resting ECG (0-2)",
    "thalach": "Maximum Heart Rate",
    "exang": "Exercise Angina (1/0)",
    "oldpeak": "Oldpeak",
    "slope": "ST Slope (1-3)",
    "ca": "Major Vessels (0-3)",
    "thal": "Thalassemia (3/6/7)"
}

st.title("❤️ PBL 2 – Heart Disease Prediction")
st.caption("Offline machine-learning project for educational use. This is not a medical diagnosis.")

@st.cache_data
def load_data():
    data = pd.read_csv("data/heart.csv")
    data["target"] = pd.to_numeric(data["target"], errors="coerce")
    data = data.dropna(subset=["target"])
    data["target"] = data["target"].astype(int)
    return data

@st.cache_resource
def train_models(data):
    X = data[FEATURES]
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000))
        ]),
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", probability=True, random_state=42))
        ]),
        "Naive Bayes": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GaussianNB())
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=200, random_state=42, max_depth=7
            ))
        ])
    }

    results = []
    fitted = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1 Score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, proba)
        })
        fitted[name] = model

    return X_test, y_test, pd.DataFrame(results), fitted

data = load_data()
X_test, y_test, results, models = train_models(data)

st.sidebar.header("Project")
st.sidebar.write("**Data:** Local CSV")
st.sidebar.write("**Models:** 4")
st.sidebar.write("**Scaling:** StandardScaler")
st.sidebar.write("**Evaluation:** Confusion Matrix + ROC-AUC")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dataset", "🏆 Model Comparison", "📈 Confusion Matrix & ROC", "🔮 Prediction"
])

with tab1:
    st.subheader("Local Heart Disease Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(data))
    c2.metric("Features", len(FEATURES))
    c3.metric("Disease Cases", int(data["target"].sum()))
    st.dataframe(data, use_container_width=True)

    st.subheader("Target Distribution")
    counts = data["target"].value_counts().sort_index()
    fig, ax = plt.subplots()
    sns.barplot(x=["No Disease", "Disease"], y=[counts.get(0, 0), counts.get(1, 0)], ax=ax)
    ax.set_ylabel("Number of Records")
    ax.set_xlabel("")
    st.pyplot(fig)

with tab2:
    st.subheader("Performance Comparison")
    display_results = results.copy()
    for col in display_results.columns[1:]:
        display_results[col] = display_results[col].round(3)
    st.dataframe(display_results, use_container_width=True)

    fig, ax = plt.subplots()
    sns.barplot(data=results.melt(id_vars="Model", value_vars=["Accuracy", "F1 Score", "ROC-AUC"]),
                x="Model", y="value", hue="variable", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    plt.xticks(rotation=15)
    st.pyplot(fig)

    best = results.loc[results["ROC-AUC"].idxmax()]
    st.success(f"Best model by ROC-AUC: **{best['Model']}** ({best['ROC-AUC']:.3f})")

with tab3:
    st.subheader("Confusion Matrices")
    selected = st.selectbox("Choose model", list(models.keys()))
    pred = models[selected].predict(X_test)
    cm = confusion_matrix(y_test, pred)

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{selected} – Confusion Matrix")
    st.pyplot(fig)

    st.subheader("ROC-AUC Curves")
    fig, ax = plt.subplots()
    for name, model in models.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend()
    st.pyplot(fig)

with tab4:
    st.subheader("Enter Clinical Attributes")
    st.info("The fields below use the same 13 features as the dataset. Values are for a classroom ML demonstration.")

    values = {}
    cols = st.columns(3)
    defaults = {
        "age": 55, "sex": 1, "cp": 3, "trestbps": 130, "chol": 240,
        "fbs": 0, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 1.0, "slope": 2, "ca": 0, "thal": 3
    }

    for i, feature in enumerate(FEATURES):
        with cols[i % 3]:
            if feature in ["sex", "fbs", "exang"]:
                values[feature] = st.selectbox(LABELS[feature], [0, 1], index=defaults[feature], key=feature)
            elif feature == "cp":
                values[feature] = st.selectbox(LABELS[feature], [1, 2, 3, 4], index=2, key=feature)
            elif feature == "restecg":
                values[feature] = st.selectbox(LABELS[feature], [0, 1, 2], index=0, key=feature)
            elif feature == "slope":
                values[feature] = st.selectbox(LABELS[feature], [1, 2, 3], index=1, key=feature)
            elif feature == "ca":
                values[feature] = st.selectbox(LABELS[feature], [0, 1, 2, 3], index=0, key=feature)
            elif feature == "thal":
                values[feature] = st.selectbox(LABELS[feature], [3, 6, 7], index=0, key=feature)
            elif feature == "oldpeak":
                values[feature] = st.number_input(LABELS[feature], min_value=0.0, max_value=7.0,
                                                  value=float(defaults[feature]), step=0.1, key=feature)
            elif feature == "age":
                values[feature] = st.number_input(LABELS[feature], min_value=1, max_value=120,
                                                  value=defaults[feature], key=feature)
            elif feature == "trestbps":
                values[feature] = st.number_input(LABELS[feature], min_value=50, max_value=250,
                                                  value=defaults[feature], key=feature)
            elif feature == "chol":
                values[feature] = st.number_input(LABELS[feature], min_value=50, max_value=700,
                                                  value=defaults[feature], key=feature)
            elif feature == "thalach":
                values[feature] = st.number_input(LABELS[feature], min_value=50, max_value=250,
                                                  value=defaults[feature], key=feature)

    if st.button("🔍 Predict", type="primary"):
        input_df = pd.DataFrame([values], columns=FEATURES)
        best_name = results.loc[results["ROC-AUC"].idxmax(), "Model"]
        best_model = models[best_name]
        prediction = int(best_model.predict(input_df)[0])
        probability = float(best_model.predict_proba(input_df)[0, 1])

        st.write(f"Model used: **{best_name}**")
        st.metric("Predicted Probability of Class 1", f"{probability:.1%}")

        if prediction == 1:
            st.warning("Model output: **Heart disease class predicted (1)**")
        else:
            st.success("Model output: **No heart disease class predicted (0)**")

        st.caption("This output is for a PBL/ML demonstration and must not be used as medical advice.")

st.divider()
st.caption("PBL 2 • Heart Disease Prediction • Python + Pandas + NumPy + Matplotlib + Seaborn + Scikit-learn")
