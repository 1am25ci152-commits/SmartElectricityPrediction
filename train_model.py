import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 1: Load processed electricity data
file_path = "data/processed_electricity.csv"

df = pd.read_csv(file_path)

print("Electricity dataset loaded!")

# Step 2: Create previous consumption features
df["previous_hour"] = df["load_kW"].shift(1)
df["previous_day"] = df["load_kW"].shift(24)

# Remove missing records
df = df.dropna()

# Step 3: Select input and output
features = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "previous_hour",
    "previous_day"
]

X = df[features]
y = df["load_kW"]

# Step 4: Split data chronologically
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Step 5: Create Machine Learning model
model = RandomForestRegressor(
    n_estimators=20,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=1
)

# Step 6: Train model
print("\nTraining model...")
model.fit(X_train, y_train)

# Step 7: Test predictions
predictions = model.predict(X_test)

# Save Actual vs Predicted values
os.makedirs("data", exist_ok=True)

comparison = pd.DataFrame({
    "actual": y_test.values[:100],
    "predicted": predictions[:100]
})

comparison.to_csv(
    "data/prediction_comparison.csv",
    index=False
)

print("Prediction comparison saved successfully!")

# Save Actual vs Predicted values
comparison = pd.DataFrame({
    "actual": y_test.values[:100],
    "predicted": predictions[:100]
})

comparison.to_csv(
    "data/prediction_comparison.csv",
    index=False
)

print("Prediction comparison saved successfully!")
import matplotlib.pyplot as plt

# Actual vs Predicted Graph
plt.figure(figsize=(10, 5))

plt.plot(y_test.values[:100], label="Actual Load")
plt.plot(predictions[:100], label="Predicted Load")

plt.xlabel("Time")
plt.ylabel("Electricity Load (kW)")
plt.title("Actual vs Predicted Electricity Load")

plt.legend()
plt.tight_layout()
plt.show()

# Step 8: Calculate accuracy metrics
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nMODEL EVALUATION")
print("-----------------------")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Step 9: Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/load_model.pkl")

print("\nModel trained successfully!")
print("Model saved in models/load_model.pkl")