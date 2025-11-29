# save_final_model.py
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data.csv")
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

le = LabelEncoder()
df["diagnosis_enc"] = le.fit_transform(df["diagnosis"])

X = df.drop(columns=["diagnosis", "diagnosis_enc"])
y = df["diagnosis_enc"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(max_iter=1000, solver="liblinear")
model.fit(X_scaled, y)

with open("final_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("Model, scaler, and encoder saved.")
