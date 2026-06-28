# Chronic Kidney Disease Predictor

A machine learning web application that predicts the likelihood of Chronic Kidney Disease (CKD) based on clinical parameters. Built as an end-to-end ML project following industry-standard practices.

---

## Problem Statement

Chronic Kidney Disease affects over 800 million people worldwide and often goes undetected until it reaches an advanced stage. Early detection using clinical markers can significantly improve patient outcomes. This project aims to assist in early screening by predicting CKD risk from routine blood and urine test results.

---

## Features

- Clean end-to-end machine learning pipeline from raw data to deployed application
- Handles real-world data challenges including missing values and mixed data types
- Trains and compares 5 machine learning models with full evaluation metrics
- Automatically selects the best performing model
- Interactive web application for real-time patient risk assessment
- Professional visualizations including correlation heatmap, confusion matrix, ROC curve, and feature importance

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| Pandas and NumPy | Data manipulation and preprocessing |
| Scikit-learn | Model training and evaluation |
| Matplotlib and Seaborn | Data visualization |
| Streamlit | Web application framework |

---

## Dataset

- **Source:** UCI Machine Learning Repository — Chronic Kidney Disease Dataset
- **Link:** https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease
- **Size:** 400 patient records, 24 clinical features
- **Target:** Binary classification — CKD or Not CKD

### Features Include

- Blood pressure, specific gravity, albumin, sugar
- Red blood cell count, white blood cell count
- Haemoglobin, packed cell volume
- Serum creatinine, blood urea, blood glucose
- Sodium, potassium
- Presence of hypertension, diabetes, coronary artery disease, anaemia

---

## Project Structure
Chronic Kidney Disease/

│

├── app.py                   # Streamlit web application

├── train_model.py           # ML pipeline — preprocessing, training, evaluation

├── model.pkl                # Saved best model (Random Forest)

├── requirements.txt         # Project dependencies

├── README.md                # Project documentation

│

├── dataset/

│   ├── ckd_raw.csv          # Raw dataset

│   ├── ckd_cleaned.csv      # Preprocessed dataset

│   └── model_comparison.csv # Model evaluation results

│

├── images/

│   ├── correlation_heatmap.png

│   ├── confusion_matrix.png

│   ├── roc_curve.png

│   └── feature_importance.png

│

├── notebooks/

│   └── eda.py               # Exploratory data analysis

│

└── utils/

└── init.py
---

## Installation

1. Clone the repository

```bash
git clone https://github.com/playfulmonkey/chronic-kidney-disease-predictor.git
cd chronic-kidney-disease-predictor
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Train the model

```bash
python train_model.py
```

4. Run the application

```bash
streamlit run app.py
```

---

## Results

### Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 1.0000 | 1.0000 | 1.00 | 1.0000 | 1.0000 |
| Decision Tree | 0.9875 | 1.0000 | 0.98 | 0.9899 | 0.9900 |
| Logistic Regression | 0.9250 | 0.9583 | 0.92 | 0.9388 | 0.9813 |
| Support Vector Machine | 0.6250 | 0.6250 | 1.00 | 0.7692 | 0.8833 |
| K-Nearest Neighbors | 0.6750 | 0.7609 | 0.70 | 0.7292 | 0.7667 |

### Best Model — Random Forest

- Accuracy: 100%
- ROC-AUC: 1.0
- Cross Validation ROC-AUC: 0.9997 (+/- 0.0007)

### Key Findings from Feature Importance

- Packed Cell Volume is the strongest predictor of CKD
- Haemoglobin is the second most important feature
- Serum Creatinine ranks third
- These findings align with established medical literature on CKD diagnosis

---

## Visualizations

### Correlation Heatmap
![Correlation Heatmap](images/correlation_heatmap.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

### ROC Curve
![ROC Curve](images/roc_curve.png)

### Feature Importance
![Feature Importance](images/feature_importance.png)

---

## Future Improvements

- Incorporate a larger and more diverse dataset to improve generalization
- Add SHAP values for individual prediction explainability
- Implement model retraining pipeline with new incoming data
- Add patient history tracking across sessions
- Deploy on cloud platform such as Streamlit Cloud or AWS

---

## Disclaimer

This application is intended for educational and research purposes only. It is not a substitute for professional medical diagnosis or clinical judgment. Always consult a qualified healthcare professional for medical advice.