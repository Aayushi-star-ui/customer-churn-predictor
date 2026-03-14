# 📡 ChurnRadar AI — Telecom Customer Churn Predictor

ML project that predicts whether a telecom customer will churn using **Logistic Regression**, **Random Forest**, and **Gradient Boosting** — built for job interviews and portfolios.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.3-red?style=flat-square)
![AUC](https://img.shields.io/badge/AUC--ROC-0.769-brightgreen?style=flat-square)

---

## 📌 Project Overview

Predicts customer churn for a telecom company (Airtel/Jio type) based on:

| Feature | Description |
|---|---|
| `tenure` | Months as customer |
| `monthly_charges` | Monthly bill amount |
| `num_complaints` | Number of complaints filed |
| `support_calls` | Number of support calls made |
| `contract_type` | Month-to-Month / One Year / Two Year |
| `internet_service` | Fiber Optic / DSL / None |
| `payment_method` | Electronic Check / Card / Bank Transfer |
| `age_group` | Young / Middle / Senior |
| `has_dependents` | Whether customer has dependents |
| `paperless_billing` | Paperless billing enabled |

**Output:** `0 = Safe` ✅ | `1 = Will Churn` ❌

---

## 🧠 Models Compared

| Model | Accuracy | AUC-ROC |
|---|---|---|
| Logistic Regression | 75.00% | 0.747 |
| Random Forest | 76.00% | 0.742 |
| **Gradient Boosting** | **75.50%** | **0.769** |

✅ **Best Model**: Gradient Boosting (highest AUC-ROC)

---

## 🚀 How to Run

```bash
python generate_data.py
python eda_and_model.py
python -m streamlit run streamlit_app.py
```

---

## 💡 Key Business Insights

- Month-to-Month customers churn **3x more** than 2-Year contract customers
- Customers with **3+ complaints** have 80%+ churn probability
- **New customers (< 12 months)** are highest risk
- High bills (Rs 1000+) increase churn by 15%

---

## 🔍 Concepts Demonstrated

- ✅ Binary Classification (Churn / No Churn)
- ✅ Logistic Regression, Random Forest, Gradient Boosting
- ✅ AUC-ROC Score (better metric than accuracy for imbalanced data)
- ✅ ROC Curve visualization
- ✅ Feature Importance Analysis
- ✅ Stratified Train-Test Split
- ✅ Business actionable insights

---

**Author:** Aayushi | GitHub: [@Aayushi-star-ui](https://github.com/Aayushi-star-ui)
