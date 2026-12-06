# ML Showdown

This project trains three different ML models on the same dataset and compares how well each one does. The models use **scikit-learn**, **PyTorch**, and **TensorFlow**. The goal is to predict which telecom customers are likely to cancel their service.

Each model sees the same data, the same split, and the same preprocessing — so any difference in results comes from the model itself, not the setup.

---

## Results

Here's what each model scored after training:

| Model           | Accuracy |     F1 | Inference (ms) |
|-----------------|----------|--------|----------------|
| scikit-learn RF |   0.7875 | 0.5583 |          27.29 |
| PyTorch MLP     |   0.7946 | 0.5877 |           0.49 |
| TensorFlow MLP  |   0.7946 | 0.5889 |          47.76 |

---

## Project Structure

```
ml-showdown/
├── data/
│   ├── churn.csv          # Telco customer dataset (7,044 rows)
│   └── preprocess.py      # Shared data loading and feature engineering
├── sklearn_model/
│   └── model.py           # Random Forest classifier
├── pytorch_model/
│   └── model.py           # 2-layer MLP with PyTorch
├── tensorflow_model/
│   └── model.py           # 2-layer MLP with TensorFlow/Keras
├── compare.py             # Runs all three and prints the comparison table
└── requirements.txt
```

---

## Setup

**Prerequisites:** Python 3.9+

```bash
git clone <repo-url>
cd ml-showdown
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running

**Run all three models and see the comparison table:**

```bash
python -m compare
```

**Run any model individually:**

```bash
python -m sklearn_model.model
python -m pytorch_model.model
python -m tensorflow_model.model
```

**Check the preprocessed data shape:**

```bash
python -m data.preprocess
```

---

## Dataset

The dataset is the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle. It has 7,044 rows, one per customer, with columns like contract type, monthly charges, and how long they've been a customer. The column we're trying to predict is `Churn` — did they cancel or not.

Before training, the data is cleaned up the same way for all three models:
- Remove the `customerID` column (it's just an ID, not useful)
- Fix `TotalCharges` — it's stored as text and is blank for brand-new customers, so those rows are dropped
- Convert text columns (like contract type) into numbers
- Split into 80% training and 20% testing
- Scale the numbers so they're on the same range
