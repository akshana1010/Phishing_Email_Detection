# ============================================================
# PHISHING EMAIL DETECTION
# Dataset: 10,000 Emails
#
# Columns:
# email_text
# label
# phishing_type
# severity
# confidence
#
# ML Features:
# 1. TF-IDF
# 2. URL Count
# 3. Suspicious Keyword Count
#
# Algorithm:
# Logistic Regression
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import re

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import hstack, csr_matrix

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n============================================")
print("PHISHING EMAIL DETECTION SYSTEM")
print("============================================")

print("\nLoading dataset...")

df = pd.read_csv("phishing_emails.csv")


# ============================================================
# 3. DISPLAY DATASET INFORMATION
# ============================================================

print("\nFirst 5 rows:")

print(df.head())


print("\nDataset Shape:")

print(df.shape)


print("\nDataset Columns:")

print(df.columns.tolist())


print("\nMissing values:")

print(df.isnull().sum())


# ============================================================
# 4. DATA CLEANING
# ============================================================

print("\n============================================")
print("DATA CLEANING")
print("============================================")


# Remove rows where email text or label is missing

df = df.dropna(

    subset=[

        "email_text",

        "label"

    ]

)


# Remove duplicate emails

df = df.drop_duplicates(

    subset=[

        "email_text"

    ]

)


# Convert email text to string

df["email_text"] = df[

    "email_text"

].astype(str)


# Clean label values

df["label"] = df[

    "label"

].astype(str).str.strip().str.lower()


print(

    "\nDataset Shape After Cleaning:",

    df.shape

)


# ============================================================
# 5. CHECK UNIQUE LABEL VALUES
# ============================================================

print("\n============================================")
print("LABEL ANALYSIS")
print("============================================")


print(

    "\nUnique labels found in dataset:"

)


print(

    df["label"].unique()

)


print(

    "\nLabel counts:"

)


print(

    df["label"].value_counts()

)


# ============================================================
# 6. CONVERT LABELS TO 0 AND 1
# ============================================================

print("\n============================================")
print("CONVERTING LABELS")
print("============================================")


# IMPORTANT:
#
# 0 = Safe / Legitimate
# 1 = Phishing
#
# This mapping supports common label formats.


label_mapping = {

    "safe": 0,

    "legitimate": 0,

    "ham": 0,

    "benign": 0,

    "normal": 0,

    "0": 0,

    "phishing": 1,

    "phish": 1,

    "malicious": 1,

    "spam": 1,

    "fraud": 1,

    "1": 1

}


df["label_encoded"] = df[

    "label"

].map(

    label_mapping

)


# ============================================================
# 7. CHECK FOR UNRECOGNIZED LABELS
# ============================================================

unknown_labels = df[

    df["label_encoded"].isna()

]["label"].unique()


if len(unknown_labels) > 0:

    print(

        "\nWARNING: The following labels were not recognized:"

    )

    print(

        unknown_labels

    )

    print(

        "\nThese rows will be removed."

    )


# Remove rows with unknown labels

df = df.dropna(

    subset=[

        "label_encoded"

    ]

)


# Convert encoded labels to integer

df["label_encoded"] = df[

    "label_encoded"

].astype(int)


# ============================================================
# 8. CHECK FINAL LABEL DISTRIBUTION
# ============================================================

print("\n============================================")
print("FINAL LABEL DISTRIBUTION")
print("============================================")


print(

    "\n0 = Safe / Legitimate"

)


print(

    "1 = Phishing"

)


print(

    "\nLabel Distribution:"

)


print(

    df["label_encoded"].value_counts()

)


# Make sure both classes exist

if df["label_encoded"].nunique() < 2:

    print(

        "\nERROR: Dataset must contain both Safe and Phishing emails."

    )

    exit()


# ============================================================
# 9. SUSPICIOUS PHISHING KEYWORDS
# ============================================================

phishing_keywords = [

    "urgent",

    "verify",

    "verification",

    "account",

    "password",

    "click",

    "winner",

    "prize",

    "bank",

    "suspended",

    "confirm",

    "claim",

    "security",

    "reward",

    "lottery",

    "login",

    "update",

    "immediately",

    "limited time",

    "free",

    "gift",

    "credit card",

    "social security",

    "reset password",

    "expire",

    "expired",

    "unlock",

    "payment",

    "invoice",

    "transaction",

    "refund",

    "2fa",

    "verification code",

    "passcode",

    "recovery key",

    "temporary loan",

    "emergency loan",

    "financial request",

    "reactivate",

    "deactivated",

    "unusual activity",

    "fraud alert",

    "security alert",

    "last chance",

    "act now",

    "expires soon"

]


# ============================================================
# 10. FUNCTION TO COUNT URLS
# ============================================================

def count_urls(text):

    urls = re.findall(

        r'https?://\S+|www\.\S+',

        str(text)

    )

    return len(urls)


# ============================================================
# 11. FUNCTION TO COUNT PHISHING KEYWORDS
# ============================================================

def count_phishing_keywords(text):

    text = str(text).lower()

    count = 0

    for keyword in phishing_keywords:

        if keyword in text:

            count += 1

    return count


# ============================================================
# 12. FUNCTION TO FIND PHISHING KEYWORDS
# ============================================================

def find_phishing_keywords(text):

    text = str(text).lower()

    found_keywords = []

    for keyword in phishing_keywords:

        if keyword in text:

            found_keywords.append(

                keyword

            )

    return found_keywords


# ============================================================
# 13. EXTRACT URL FEATURES
# ============================================================

print("\n============================================")
print("EXTRACTING URL FEATURES")
print("============================================")


df["url_count"] = df[

    "email_text"

].apply(

    count_urls

)


print(

    "\nURL feature extraction completed."

)


print(

    "Total URLs detected:",

    df["url_count"].sum()

)


# ============================================================
# 14. EXTRACT KEYWORD FEATURES
# ============================================================

print("\n============================================")
print("EXTRACTING PHISHING KEYWORD FEATURES")
print("============================================")


df["keyword_count"] = df[

    "email_text"

].apply(

    count_phishing_keywords

)


print(

    "\nKeyword feature extraction completed."

)


print(

    "Total suspicious keyword occurrences:",

    df["keyword_count"].sum()

)


# ============================================================
# 15. PREPARE FEATURES
# ============================================================

X_text = df[

    "email_text"

]


X_url = df[

    "url_count"

].values.reshape(

    -1,

    1

)


X_keyword = df[

    "keyword_count"

].values.reshape(

    -1,

    1

)


y = df[

    "label_encoded"

]


# ============================================================
# 16. TRAIN TEST SPLIT
# ============================================================

print("\n============================================")
print("TRAIN TEST SPLIT")
print("============================================")


X_text_train, X_text_test, \
X_url_train, X_url_test, \
X_keyword_train, X_keyword_test, \
y_train, y_test = train_test_split(

    X_text,

    X_url,

    X_keyword,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)


print(

    "\nTraining Emails:",

    len(X_text_train)

)


print(

    "Testing Emails:",

    len(X_text_test)

)


# ============================================================
# 17. TF-IDF FEATURE EXTRACTION
# ============================================================

print("\n============================================")
print("TF-IDF FEATURE EXTRACTION")
print("============================================")


vectorizer = TfidfVectorizer(

    lowercase=True,

    stop_words="english",

    max_features=5000,

    ngram_range=(1, 2)

)


# Fit TF-IDF only on training data

X_train_tfidf = vectorizer.fit_transform(

    X_text_train

)


# Transform test data

X_test_tfidf = vectorizer.transform(

    X_text_test

)


print(

    "\nTF-IDF feature extraction completed."

)


print(

    "Number of TF-IDF features:",

    len(

        vectorizer.get_feature_names_out()

    )

)


# ============================================================
# 18. CONVERT EXTRA FEATURES TO SPARSE MATRICES
# ============================================================

X_url_train_sparse = csr_matrix(

    X_url_train

)


X_url_test_sparse = csr_matrix(

    X_url_test

)


X_keyword_train_sparse = csr_matrix(

    X_keyword_train

)


X_keyword_test_sparse = csr_matrix(

    X_keyword_test

)


# ============================================================
# 19. COMBINE ALL FEATURES
# ============================================================

print("\n============================================")
print("COMBINING FEATURES")
print("============================================")


# Features:
#
# TF-IDF
# URL Count
# Keyword Count


X_train_combined = hstack(

    [

        X_train_tfidf,

        X_url_train_sparse,

        X_keyword_train_sparse

    ]

)


X_test_combined = hstack(

    [

        X_test_tfidf,

        X_url_test_sparse,

        X_keyword_test_sparse

    ]

)


print(

    "\nCombined Training Feature Shape:"

)


print(

    X_train_combined.shape

)


print(

    "\nCombined Testing Feature Shape:"

)


print(

    X_test_combined.shape

)


# ============================================================
# 20. TRAIN LOGISTIC REGRESSION
# ============================================================

print("\n============================================")
print("TRAINING MODEL")
print("============================================")


model = LogisticRegression(

    max_iter=1000,

    random_state=42

)


model.fit(

    X_train_combined,

    y_train

)


print(

    "\nModel training completed successfully."

)


# ============================================================
# 21. PREDICTION
# ============================================================

y_pred = model.predict(

    X_test_combined

)


# ============================================================
# 22. ACCURACY
# ============================================================

accuracy = accuracy_score(

    y_test,

    y_pred

)


print("\n============================================")
print("MODEL PERFORMANCE")
print("============================================")


print(

    "\nAccuracy:",

    round(

        accuracy * 100,

        2

    ),

    "%"

)


# ============================================================
# 23. CLASSIFICATION REPORT
# ============================================================

print("\n============================================")
print("CLASSIFICATION REPORT")
print("============================================")


print(

    classification_report(

        y_test,

        y_pred,

        target_names=[

            "Safe",

            "Phishing"

        ],

        zero_division=0

    )

)


# ============================================================
# 24. CONFUSION MATRIX
# ============================================================

print("\n============================================")
print("CONFUSION MATRIX")
print("============================================")


cm = confusion_matrix(

    y_test,

    y_pred

)


print(

    "\nConfusion Matrix:"

)


print(

    cm

)


# ============================================================
# 25. DISPLAY CONFUSION MATRIX
# ============================================================

plt.figure(

    figsize=(7, 5)

)


sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    xticklabels=[

        "Safe",

        "Phishing"

    ],

    yticklabels=[

        "Safe",

        "Phishing"

    ]

)


plt.xlabel(

    "Predicted Label"

)


plt.ylabel(

    "Actual Label"

)


plt.title(

    "Phishing Email Detection - Confusion Matrix"

)


plt.tight_layout()


plt.show()


# ============================================================
# 26. CUSTOM EMAIL PREDICTION
# ============================================================

def predict_email(email):

    print("\n============================================")

    print("EMAIL ANALYSIS")

    print("============================================")


    print("\nEmail:")

    print(email)


    # Count URLs

    url_count = count_urls(

        email

    )


    print(

        "\nNumber of URLs:",

        url_count

    )


    # Find suspicious keywords

    found_keywords = find_phishing_keywords(

        email

    )


    keyword_count = len(

        found_keywords

    )


    print(

        "Suspicious Keyword Count:",

        keyword_count

    )


    if keyword_count > 0:

        print(

            "Keywords Found:",

            ", ".join(

                found_keywords

            )

        )

    else:

        print(

            "Keywords Found: None"

        )


    # Convert email to TF-IDF

    email_tfidf = vectorizer.transform(

        [

            email

        ]

    )


    # URL feature

    email_url_feature = csr_matrix(

        [

            [

                url_count

            ]

        ]

    )


    # Keyword feature

    email_keyword_feature = csr_matrix(

        [

            [

                keyword_count

            ]

        ]

    )


    # Combine features

    email_combined = hstack(

        [

            email_tfidf,

            email_url_feature,

            email_keyword_feature

        ]

    )


    # Prediction

    prediction = model.predict(

        email_combined

    )[0]


    # Probability

    probability = model.predict_proba(

        email_combined

    )[0]


    print(

        "\n--------------------------------------------"

    )


    if prediction == 1:

        print(

            "RESULT: PHISHING EMAIL"

        )


        print(

            "Phishing Probability:",

            round(

                probability[1] * 100,

                2

            ),

            "%"

        )


    else:

        print(

            "RESULT: SAFE / LEGITIMATE EMAIL"

        )


        print(

            "Safe Probability:",

            round(

                probability[0] * 100,

                2

            ),

            "%"

        )


    print(

        "--------------------------------------------"

    )


# ============================================================
# 27. TEST PHISHING EMAIL
# ============================================================

email1 = """

URGENT SECURITY ALERT!

Your bank account has been suspended due to
unusual activity.

Click https://fake-bank-login.com immediately
to verify your password and account.

Failure to verify your account will result
in permanent account suspension.

"""


print("\n============================================")

print("TEST EMAIL 1")

print("============================================")


predict_email(

    email1

)


# ============================================================
# 28. TEST SAFE EMAIL
# ============================================================

email2 = """

Subject: Project Meeting

Hello Team,

Our project meeting is scheduled for tomorrow
at 10 AM.

Please bring your project report.

Thank you.

Best Regards

"""


print("\n============================================")

print("TEST EMAIL 2")

print("============================================")


predict_email(

    email2

)


# ============================================================
# 29. CUSTOM EMAIL INPUT
# ============================================================

print("\n============================================")

print("CUSTOM EMAIL PREDICTION")

print("============================================")


print(

    "\nEnter your own email text."

)


print(

    "Type 'exit' to stop."

)


while True:

    user_email = input(

        "\nEnter email text: "

    )


    if user_email.lower() == "exit":

        print(

            "\nProgram ended."

        )

        break


    if user_email.strip() == "":

        print(

            "\nPlease enter some email text."

        )

        continue


    predict_email(

        user_email

    )