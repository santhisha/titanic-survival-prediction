# 🚢 Titanic Survival Prediction

Predicts whether a Titanic passenger survived using Machine Learning.

## Model
- **Algorithm:** SVM (RBF kernel)
- **Accuracy:** 82.1%
- **ROC-AUC:** 0.861

## How to Run
```bash
pip install flask scikit-learn pandas numpy matplotlib seaborn joblib
python titanic_complete.py   # Train model
python app.py                # Start API
```
Open **http://localhost:5000**

## Prediction Methods
- Web UI Form
- Single JSON POST
- Batch JSON POST
- URL Parameters (Postman)
- CSV File Upload

## Dataset
[Kaggle — Titanic Dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset)
