# Phishing Email Detection using Machine Learning

## About the Project

This project detects whether an email is Safe or Phishing using Machine Learning.

The system analyzes email content using:

- TF-IDF text features
- URL detection
- Suspicious phishing keyword detection

A Logistic Regression model is used for classification.

## Dataset

The dataset contains 10,000 email samples with the following columns:

- email_text
- label
- phishing_type
- severity
- confidence

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SciPy

## Machine Learning Algorithm

Logistic Regression

## Features

1. Email text analysis
2. TF-IDF feature extraction
3. URL detection
4. Suspicious keyword detection
5. Phishing email classification
6. Accuracy evaluation
7. Precision, Recall and F1-score
8. Confusion Matrix

## How to Run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy
