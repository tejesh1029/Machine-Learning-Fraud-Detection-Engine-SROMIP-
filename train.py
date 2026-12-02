
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

import joblib
import os

data = pd.read_csv("data/raw/creditcard.csv")

print("Dataset loaded successfully!")

print(data.head())

print("\nDataset Information:")
print(data.info())

print("\nDataset Shape:")
print(data.shape)

print("\nMissing Values:")
print(data.isnull().sum().sum())

print("\nFraud Distribution:")
print(data["Class"].value_counts())

# DATA CLEANING

print("\n--- DATA CLEANING ---")

print("Duplicate records:", data.duplicated().sum())

data = data.drop_duplicates()

print("Dataset shape after removing duplicates:", data.shape)

print("Missing values:", data.isnull().sum().sum())

print("Data cleaning completed!")

# EXPLORATORY DATA ANALYSIS

print("\n--- EXPLORATORY DATA ANALYSIS ---")

print("\nTransaction Distribution:")

print(data["Class"].value_counts())

print("\nTransaction Percentage:")

print(data["Class"].value_counts(normalize=True) * 100)

plt.figure(figsize=(7, 5))

sns.countplot(x="Class", data=data)

plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

plt.xticks([0, 1], ["Genuine", "Fraud"])

plt.savefig("results/class_distribution.png")

plt.show()

plt.figure(figsize=(8, 5))

sns.histplot(
    data=data,
    x="Amount",
    hue="Class",
    bins=50,
    log_scale=(False, True)
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.savefig("results/amount_distribution.png")

plt.show()

# DATA PREPROCESSING

print("\n--- DATA PREPROCESSING ---")

X = data.drop("Class", axis=1)
y = data["Class"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "scaled",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            ["Time", "Amount"]
        )
    ],
    remainder="passthrough"
)

print("\nPreprocessing completed!")

# MODEL TRAINING

print("\n--- MODEL TRAINING ---")

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

for name, classifier in models.items():

    print("\nTraining:", name)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    print(name, "training completed!")


# MODEL TRAINING AND EVALUATION

results = []

for name, classifier in models.items():

    print("\nTraining:", name)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    pr_auc = average_precision_score(y_test, probabilities)

    print("\nModel:", name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("PR-AUC:", pr_auc)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 4))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    filename = name.lower().replace(" ", "_")

    plt.savefig("results/" + filename + "_confusion_matrix.png")
    plt.close()

    # Save trained model
    joblib.dump(model, "models/" + filename + ".pkl")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "PR-AUC": pr_auc
    })

# Compare models
results_df = pd.DataFrame(results)

print("\n--- FINAL MODEL COMPARISON ---")
print(results_df)

results_df.to_csv("results/model_comparison.csv", index=False)

print("\nAll models trained and saved successfully!")
