import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/load_model.pkl")

# Load processed electricity data
df = pd.read_csv("data/processed_electricity.csv")

# Get latest available record
last = df.iloc[-1]

# Prepare next hour's input
next_hour = (int(last["hour"]) + 1) % 24

next_day = int(last["day"])
next_month = int(last["month"])
next_weekday = int(last["day_of_week"])

if next_hour == 0:
    next_day += 1
    next_weekday = (next_weekday + 1) % 7

previous_hour = float(last["load_kW"])

previous_day = float(df.iloc[-24]["load_kW"])

# Create prediction input
input_data = pd.DataFrame([{
    "hour": next_hour,
    "day": next_day,
    "month": next_month,
    "day_of_week": next_weekday,
    "previous_hour": previous_hour,
    "previous_day": previous_day
}])

# Predict electricity load
prediction = model.predict(input_data)[0]

print("\nSMART ELECTRICITY LOAD PREDICTION")
print("--------------------------------")
print("Predicted next-hour load:", round(prediction, 3), "kW")
print("--------------------------------")