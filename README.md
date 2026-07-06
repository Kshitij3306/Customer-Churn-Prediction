# Customer Churn Prediction

A complete Machine Learning project that predicts whether a customer is likely to leave a telecommunications company.

## Project Overview

Customer churn is a major business challenge. This project uses machine learning algorithms to identify customers who are at risk of leaving the company.

The project covers the complete machine learning workflow:

- Data loading
- Data cleaning
- Missing value handling
- Feature preprocessing
- Categorical encoding
- Feature scaling
- Train-test splitting
- Model training
- Model comparison
- Model evaluation
- Confusion matrix
- ROC curve
- ROC-AUC score
- Interactive Streamlit application

## Machine Learning Models

The following classification algorithms are compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

The best-performing model is automatically selected using ROC-AUC score.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   └── customer_churn.csv
│
├── models/
│   ├── churn_model.pkl
│   └── model_results.csv
│
├── images/
│   ├── confusion_matrix.png
│   └── roc_curve.png
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md