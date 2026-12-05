import pandas as pd
import os

# Dataset location
file_path = "data/household_power_consumption.txt"

# Check dataset
if not os.path.exists(file_path):
    print("Dataset not found! Check the data folder.")
    exit()

# Read electricity dataset
df = pd.read_csv(
    file_path,
    sep=";",
    na_values=["?"],
    low_memory=False
)

print("Dataset loaded successfully!")

# Convert date and time
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True,
    errors="coerce"
)

# Convert electricity values into numbers
df["Global_active_power"] = pd.to_numeric(
    df["Global_active_power"],
    errors="coerce"
)

# Remove missing values
df = df.dropna(subset=["Datetime", "Global_active_power"])

# Set datetime as index
df = df.set_index("Datetime")

# Calculate hourly average load
hourly = df["Global_active_power"].resample("h").mean()

# Fill missing hourly values
hourly = hourly.interpolate()

# Create final dataset
hourly_df = hourly.to_frame(name="load_kW")

# Add time features
hourly_df["hour"] = hourly_df.index.hour
hourly_df["day"] = hourly_df.index.day
hourly_df["month"] = hourly_df.index.month
hourly_df["day_of_week"] = hourly_df.index.dayofweek

# Save processed dataset
output_path = "data/processed_electricity.csv"
hourly_df.to_csv(output_path)

print("\nData preprocessing completed!")
print("Processed dataset shape:", hourly_df.shape)
print("\nFirst five records:")
print(hourly_df.head())
print("\nSaved file:", output_path)