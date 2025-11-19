import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle

# -------------------------
# Load dataset
# -------------------------
df = pd.read_csv("../dataset/sample_data.csv")

# Features and label
X = df[[
    "attendance",
    "study_hours",
    "internal_marks",
    "assignments_submitted",
    "activities_participation"
]]

# Target column (corrected)
y = df["label"]

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Standard scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model & preprocessing tools
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("scaler.pkl", "wb") as file:
    pickle.dump(scaler, file)

with open("label_encoder.pkl", "wb") as file:
    pickle.dump(label_encoder, file)

print("Model trained and saved successfully.")
