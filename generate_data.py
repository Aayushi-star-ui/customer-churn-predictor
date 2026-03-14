import numpy as np
import pandas as pd
import os

np.random.seed(42)
n = 2000

tenure          = np.random.randint(1, 72, n)
monthly_charges = np.round(np.random.uniform(300, 1500, n), 2)
num_complaints  = np.random.randint(0, 10, n)
support_calls   = np.random.randint(0, 15, n)
contract_type   = np.random.choice(['Month-to-Month', 'One Year', 'Two Year'], n, p=[0.5, 0.3, 0.2])
internet_service= np.random.choice(['Fiber Optic', 'DSL', 'None'], n, p=[0.45, 0.35, 0.2])
payment_method  = np.random.choice(['Electronic Check', 'Mailed Check', 'Bank Transfer', 'Credit Card'], n)
age_group       = np.random.choice(['Young', 'Middle', 'Senior'], n, p=[0.35, 0.45, 0.2])
has_dependents  = np.random.choice([0, 1], n, p=[0.5, 0.5])
paperless_billing = np.random.choice([0, 1], n, p=[0.4, 0.6])

# Churn probability formula
churn_prob = 0.1
churn_prob += np.where(contract_type == 'Month-to-Month', 0.35, 0)
churn_prob += np.where(contract_type == 'One Year', 0.1, 0)
churn_prob += num_complaints * 0.05
churn_prob += support_calls * 0.02
churn_prob += np.where(tenure < 12, 0.2, 0)
churn_prob += np.where(tenure > 48, -0.15, 0)
churn_prob += np.where(monthly_charges > 1000, 0.1, 0)
churn_prob += np.where(internet_service == 'Fiber Optic', 0.05, 0)
churn_prob += np.where(age_group == 'Senior', 0.1, 0)
churn_prob += np.where(has_dependents == 0, 0.05, 0)
churn_prob += np.random.normal(0, 0.05, n)
churn_prob = np.clip(churn_prob, 0.02, 0.95)
churn = (np.random.uniform(0, 1, n) < churn_prob).astype(int)

total_charges = np.round(monthly_charges * tenure * np.random.uniform(0.95, 1.05, n), 2)

df = pd.DataFrame({
    'tenure': tenure,
    'monthly_charges': monthly_charges,
    'total_charges': total_charges,
    'num_complaints': num_complaints,
    'support_calls': support_calls,
    'contract_type': contract_type,
    'internet_service': internet_service,
    'payment_method': payment_method,
    'age_group': age_group,
    'has_dependents': has_dependents,
    'paperless_billing': paperless_billing,
    'churn': churn
})

os.makedirs('data', exist_ok=True)
df.to_csv('data/churn_data.csv', index=False)
print(f"✅ Dataset created! Shape: {df.shape}")
print(f"Churn Rate: {churn.mean()*100:.1f}%")
print(df.head())
