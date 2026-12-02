# Machine Learning Fraud Detection Engine (SROMIP)

## Project Overview

The Machine Learning Fraud Detection Engine is a Python-based machine learning project designed to identify potentially fraudulent financial transactions.

The project uses Logistic Regression and Random Forest classification algorithms to classify transactions as genuine or fraudulent.

## Objectives

- Identify potentially fraudulent financial transactions.
- Perform data cleaning and exploratory data analysis.
- Apply data preprocessing and feature scaling.
- Train and compare machine learning classification models.
- Evaluate models using standard classification metrics.
- Develop an interactive fraud detection application using Streamlit.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Dataset

**Credit Card Fraud Detection Dataset**

Dataset source: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Dataset details:

- 284,807 transactions
- 492 originally labelled fraudulent transactions
- 28 PCA-transformed features (V1–V28)
- Time and Amount features
- Class column (0 = Genuine, 1 = Fraud)

The dataset is highly imbalanced.

The original dataset is not included in this GitHub repository. Download it from Kaggle and place `creditcard.csv` inside `data/raw/`.

## Project Structure

```text
fraud-detection-engine/
│
├── data/
│   ├── raw/
│   └── sample_transactions.csv
│
├── models/
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
│
├── results/
│   ├── class_distribution.png
│   ├── amount_distribution.png
│   ├── logistic_regression_confusion_matrix.png
│   ├── random_forest_confusion_matrix.png
│   └── model_comparison.csv
│
├── train.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Machine Learning Algorithms

### 1. Logistic Regression

A classification algorithm used to predict whether a transaction is fraudulent or genuine.

### 2. Random Forest

An ensemble learning algorithm that combines multiple decision trees to classify transactions.

## Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- PR-AUC
- Confusion Matrix

The evaluation results are generated in `results/model_comparison.csv`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tejesh1029/Machine-Learning-Fraud-Detection-Engine-SROMIP-.git
```

### 2. Navigate to the project folder

```bash
cd fraud-detection-engine
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Mac/Linux:

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the dataset

Download `creditcard.csv` from Kaggle and place it inside:

```text
data/raw/creditcard.csv
```

### 7. Train the models

```bash
python train.py
```

### 8. Launch the application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Streamlit Application

The application provides:

- Machine learning model selection.
- CSV transaction upload.
- Fraud prediction.
- Fraud probability estimation.
- Prediction results table.
- Downloadable prediction results.

## Future Improvements

- Improve fraud detection performance.
- Experiment with additional classification algorithms.
- Add interactive data visualizations.
- Deploy the application online.
- Implement real-time transaction monitoring.

## Author

Tejesh
