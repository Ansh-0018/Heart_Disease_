# PBL 2 – Heart Disease Prediction

A simple offline VS Code project based on the features in the provided PBL sheet.

## Features included

- Predict presence of heart disease from clinical attributes
- Feature scaling with `StandardScaler`
- Logistic Regression
- SVM
- Naive Bayes
- Random Forest
- Confusion Matrix
- ROC curve
- ROC-AUC comparison
- Accuracy, Precision, Recall and F1 Score
- Local CSV dataset
- Single-patient prediction form
- No internet is required while running the project

## Project structure

```text
Heart_Disease_PBL/
│
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── heart.csv
```

## Run in VS Code

1. Open this folder in VS Code.
2. Open Terminal.
3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate it on Windows:

```bash
venv\Scripts\activate
```

5. Install libraries:

```bash
pip install -r requirements.txt
```

6. Start the offline app:

```bash
streamlit run app.py
```

7. Open the local address shown in the terminal, usually `http://localhost:8501`.

After the libraries and local dataset are installed, the application does not need internet access.

## Dataset note

The included `data/heart.csv` is a **local classroom demo dataset** using the same 13 input feature names as the UCI Heart Disease dataset. For an official submission specifically requiring the UCI dataset, replace this file with the UCI Cleveland data after obtaining it through your course-approved source.

The original UCI target is commonly represented as 0–4, where 0 means no disease and values above 0 indicate disease. This project uses a binary target (`0`/`1`) for simple classification.

## Important

This is an academic machine-learning project. The prediction is not a medical diagnosis.
