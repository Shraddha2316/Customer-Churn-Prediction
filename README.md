# Customer Churn Prediction

## Project Overview
This project predicts whether a telecom customer is likely to leave the company using Machine Learning.

Developed as part of the DATHEON Internship Project.

## Dataset
- Dataset: Telco Customer Churn
- Total Records: 7,043
- Target Variable: Churn

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)
- XGBoost
- Streamlit

## Project Workflow
1. Data Cleaning and Preprocessing
2. Exploratory Data Analysis (EDA)
3. Categorical Encoding
4. Train-Test Split
5. Handling Imbalanced Data using SMOTE
6. Random Forest and XGBoost
7. Hyperparameter Tuning using GridSearchCV
8. Model Evaluation
9. Streamlit Web Application

## Model Performance

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---:|---:|---:|
| Corrected Random Forest | 76.2% | 60.8% | 83.0% |
| Corrected XGBoost | 76.1% | 61.6% | 83.3% |

Corrected XGBoost was selected as the preferred model based on its Recall, F1 Score and ROC-AUC.

## Streamlit Application
The application provides:
- Dataset overview
- Exploratory data analysis
- Model performance comparison
- Feature importance
- Customer churn prediction

## How to Run the Project

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Objective
To help telecom companies identify customers who may leave their services and support better customer retention decisions.
