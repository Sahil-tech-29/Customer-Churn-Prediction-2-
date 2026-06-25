"""
Generates a realistic synthetic Telecom Customer Churn dataset
and saves it to data/customers.csv
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000

genders = np.random.choice(["Male", "Female"], N)
senior = np.random.choice([0, 1], N, p=[0.85, 0.15])
partner = np.random.choice(["Yes", "No"], N, p=[0.5, 0.5])
dependents = np.random.choice(["Yes", "No"], N, p=[0.3, 0.7])
tenure = np.random.randint(0, 73, N)  # months

phone_service = np.random.choice(["Yes", "No"], N, p=[0.9, 0.1])
multiple_lines = np.random.choice(["Yes", "No", "No phone service"], N, p=[0.4, 0.5, 0.1])
internet_service = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.35, 0.45, 0.2])
contract = np.random.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.2])
paperless = np.random.choice(["Yes", "No"], N, p=[0.6, 0.4])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], N
)

online_security = np.random.choice(["Yes", "No", "No internet service"], N, p=[0.3, 0.5, 0.2])
tech_support = np.random.choice(["Yes", "No", "No internet service"], N, p=[0.3, 0.5, 0.2])

monthly_charges = np.round(np.random.uniform(18, 120, N), 2)
total_charges = np.round(monthly_charges * tenure + np.random.uniform(-50, 50, N), 2)
total_charges = np.clip(total_charges, 0, None)

# ---- Build churn probability based on realistic business logic ----
churn_prob = np.full(N, 0.15)

churn_prob += (contract == "Month-to-month") * 0.30
churn_prob += (contract == "One year") * 0.05
churn_prob -= (contract == "Two year") * 0.10

churn_prob += (internet_service == "Fiber optic") * 0.10
churn_prob += (tenure < 6) * 0.25
churn_prob -= (tenure > 48) * 0.20

churn_prob += (monthly_charges > 80) * 0.10
churn_prob += (online_security == "No") * 0.08
churn_prob += (tech_support == "No") * 0.08
churn_prob += (payment_method == "Electronic check") * 0.10
churn_prob += (senior == 1) * 0.05
churn_prob -= (partner == "Yes") * 0.05
churn_prob -= (dependents == "Yes") * 0.05

churn_prob = np.clip(churn_prob, 0.02, 0.95)
churn = np.random.binomial(1, churn_prob)

df = pd.DataFrame({
    "customerID": [f"CUST-{i:05d}" for i in range(N)],
    "gender": genders,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "TechSupport": tech_support,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Churn": np.where(churn == 1, "Yes", "No"),
})

df.to_csv("data/customers.csv", index=False)
print("Saved data/customers.csv with shape:", df.shape)
print(df["Churn"].value_counts(normalize=True))
