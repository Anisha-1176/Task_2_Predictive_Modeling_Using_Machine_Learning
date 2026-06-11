# Credit Card Fraud Detection - Task 2
## Predictive Modeling Using Machine Learning

---

# Project Overview

This project focuses on building machine learning models to detect fraudulent credit card transactions. The objective is to train classification algorithms capable of identifying fraud while minimizing false alarms.

Credit card fraud detection is a critical application of machine learning in the financial industry, where even a small improvement in fraud detection can save significant financial losses.

---

# Problem Statement

Financial institutions process millions of transactions daily. Fraudulent transactions account for a very small percentage of all transactions, making fraud detection a challenging classification problem.

The goal of this project is to develop and evaluate machine learning models that can accurately distinguish between legitimate and fraudulent transactions.

---

# Dataset Information

Dataset: Credit Card Fraud Detection Dataset

Source:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

### Dataset Characteristics

- Total Transactions: 284,807
- Features: 30
- Target Variable: Class

### Target Classes

| Class | Description |
|---------|-------------|
| 0 | Genuine Transaction |
| 1 | Fraudulent Transaction |

### Class Distribution

| Transaction Type | Count |
|------------------|--------|
| Genuine | 283,253 |
| Fraud | 473 |

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.17% of all observations.

---

# Project Objectives

- Prepare data for machine learning.
- Split dataset into training and testing sets.
- Train multiple classification models.
- Evaluate model performance using standard metrics.
- Compare models using confusion matrices and ROC curves.
- Identify the best-performing fraud detection model.

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

# Machine Learning Workflow

Dataset
↓
Data Preparation
↓
Train-Test Split
↓
Feature Scaling
↓
Model Training
↓
Model Evaluation
↓
Performance Comparison
↓
Best Model Selection

---

# Data Preprocessing

## Feature Selection

Input Features:

- Time
- Amount
- V1 – V28

Target Variable:

- Class

---

## Train-Test Split

The dataset was divided into:

- Training Set: 80%
- Testing Set: 20%

Stratified sampling was used to preserve the original fraud-to-legitimate transaction ratio.

```python
train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

---

## Feature Scaling

StandardScaler was applied to normalize feature values before model training.

Benefits:

- Faster convergence
- Improved model performance
- Reduced bias caused by feature magnitude differences

---

# Models Implemented

## 1. Logistic Regression

### Purpose

A baseline linear classification model used to establish initial performance.

### Advantages

- Fast training
- Easy interpretation
- Suitable for binary classification

---

## 2. Decision Tree Classifier

### Purpose

A tree-based model that learns decision rules from transaction patterns.

### Advantages

- Easy visualization
- Handles nonlinear relationships
- Feature importance extraction

---

## 3. Random Forest Classifier

### Purpose

An ensemble learning method that combines multiple decision trees.

### Advantages

- High accuracy
- Reduced overfitting
- Strong fraud detection performance

---

# Evaluation Metrics

The following metrics were used:

## Accuracy

Measures overall prediction correctness.

Accuracy = Correct Predictions / Total Predictions

---

## Precision

Measures how many predicted fraud cases were actually fraud.

Precision = TP / (TP + FP)

---

## Recall

Measures how many actual fraud cases were correctly identified.

Recall = TP / (TP + FN)

---

## F1 Score

Harmonic mean of Precision and Recall.

F1 Score = 2 × (Precision × Recall) / (Precision + Recall)

---

## ROC-AUC Score

Measures the model's ability to distinguish between classes across different thresholds.

---

# Visualizations Generated

## Confusion Matrix

Generated for:

- Logistic Regression
- Decision Tree
- Random Forest

Purpose:

Visualize True Positives, True Negatives, False Positives, and False Negatives.

---

## ROC Curve

Purpose:

Evaluate the trade-off between True Positive Rate and False Positive Rate.

---

## Feature Importance

Generated using Random Forest.

Purpose:

Identify the most influential features contributing to fraud detection.

---

## Model Comparison Chart

Compared:

- Logistic Regression
- Decision Tree
- Random Forest

Using:

- Accuracy
- Precision
- Recall
- F1 Score

---

# Results

## Logistic Regression

- Captured fraud patterns effectively.
- Performed well on imbalanced data.
- Served as a strong baseline model.

---

## Decision Tree

- Achieved high accuracy.
- Demonstrated interpretable decision rules.
- Showed sensitivity to overfitting.

---

## Random Forest

- Delivered the best overall performance.
- Achieved higher fraud detection capability.
- Reduced overfitting through ensemble learning.

---

# Key Findings

### Severe Class Imbalance

Fraudulent transactions represented less than 1% of all transactions.

### Importance of Recall

In fraud detection, missing a fraudulent transaction can be more costly than flagging a legitimate one.

### Best Performing Model

Random Forest provided the most balanced performance across Accuracy, Precision, Recall, and F1 Score.

### Feature Importance

Several PCA-transformed features contributed significantly to fraud prediction and played a major role in identifying suspicious transactions.

---

# Business Impact

An effective fraud detection system can:

- Reduce financial losses.
- Improve customer trust.
- Enable faster fraud investigation.
- Support real-time transaction monitoring.

Machine learning models such as Random Forest can assist financial institutions in proactively detecting potentially fraudulent activities.

---

# Project Structure

```text
Task_2_ML_Modeling/
│
├── data/
│   └── creditcard.csv
│
├── notebooks/
│   └── Task2_ML_Modeling.ipynb
│
├── images/
│   ├── logistic_confusion_matrix.png
│   ├── decision_tree_confusion_matrix.png
│   ├── random_forest_confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   └── model_comparison.png
│
├── README.md
└── requirements.txt
```

---

# Learning Outcomes

Through this project, I gained practical experience in:

- Supervised Machine Learning
- Binary Classification
- Fraud Detection Systems
- Data Preprocessing
- Feature Scaling
- Model Training and Testing
- Performance Evaluation
- ROC Curve Analysis
- Feature Importance Interpretation
- Model Comparison Techniques

---

# Future Improvements

- Hyperparameter tuning using GridSearchCV
- SMOTE for class imbalance handling
- XGBoost implementation
- LightGBM implementation
- Real-time fraud detection deployment
- Streamlit dashboard integration

---

