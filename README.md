# Breast Cancer Diagnostic Data — ML Dashboard

Educational statistical and machine learning project comparing logistic regression and random forest on the Breast Cancer Wisconsin (Diagnostic) dataset.

**Portfolio focus:** Exploratory data analysis, statistical modeling, classification metrics and interpretable visualization.

## Features

- Interactive distributions and model comparison.
- ROC curve, confusion matrix and feature importance.
- Example inference via a logistic regression calculator and custom dataset upload.

## Stack

Python, Streamlit, pandas, NumPy, scikit-learn, statsmodels, Plotly, Matplotlib and Seaborn.

## Run locally

```sh
git clone https://github.com/wauprianto/Dashboard_breast_cancer.git
cd Dashboard_breast_cancer
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app2.py
```

## Data and structure

- `app2.py` — dashboard and analysis.
- `data.csv` — bundled dataset; keep alongside the script.
- `requirements.txt` — Python packages.

## Limitations

Research and education only; not a medical device or a clinically validated diagnostic tool. Do not use predictions for patient care. Validate data splits, leakage, calibration and external generalizability before making performance claims. Do not upload identifiable patient information.
