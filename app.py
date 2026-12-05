from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("models/load_model.pkl")


@app.route("/")
def home():

    df = pd.read_csv("data/processed_electricity.csv")

    last = df.iloc[-1]

    next_hour = (int(last["hour"]) + 1) % 24
    next_day = int(last["day"])
    next_month = int(last["month"])
    next_weekday = int(last["day_of_week"])

    if next_hour == 0:
        next_day += 1
        next_weekday = (next_weekday + 1) % 7

    input_data = pd.DataFrame([{
        "hour": next_hour,
        "day": next_day,
        "month": next_month,
        "day_of_week": next_weekday,
        "previous_hour": float(last["load_kW"]),
        "previous_day": float(df.iloc[-24]["load_kW"])
    }])

    prediction = float(model.predict(input_data)[0])
    rate = 7

    estimated_bill = round(prediction * 24 * 30 * rate, 2)
    # Model accuracy metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import numpy as np

    comparison = pd.read_csv("data/prediction_comparison.csv")

    mae = mean_absolute_error(
    comparison["actual"],
    comparison["predicted"]
)

    rmse = np.sqrt(mean_squared_error(
    comparison["actual"],
    comparison["predicted"]
))

    r2 = r2_score(
    comparison["actual"],
    comparison["predicted"]
)
    current_load = float(last["load_kW"])

    # Get last 24 hours of electricity data
    recent = df.tail(24)

    chart_labels = pd.to_datetime(
        recent["Datetime"]
    ).dt.strftime("%H:%M").tolist()

    chart_values = recent["load_kW"].tolist()
    # Load actual vs predicted comparison
    comparison = pd.read_csv("data/prediction_comparison.csv")

    actual_values = comparison["actual"].tolist()
    predicted_values = comparison["predicted"].tolist()
    # Electricity bill estimation

    df["Datetime"] = pd.to_datetime(df["Datetime"])

    df["date"] = df["Datetime"].dt.date
    df["month_key"] = df["Datetime"].dt.to_period("M")

    # Daily electricity consumption
    daily_usage = df.groupby("date")["load_kW"].sum()

    # Monthly electricity consumption
    monthly_usage = df.groupby("month_key")["load_kW"].sum()
    # Last 7 days data
    daily_labels = [str(x) for x in daily_usage.tail(7).index]
    daily_values = [round(float(x), 2) for x in daily_usage.tail(7).values]

# Last 12 months data
    monthly_labels = [str(x) for x in monthly_usage.tail(12).index]
    monthly_values = [round(float(x), 2) for x in monthly_usage.tail(12).values]

    daily_kwh = float(daily_usage.iloc[-1])
    monthly_kwh = float(monthly_usage.iloc[-1])

    # Sample electricity rate
    rate = 7

    estimated_bill = monthly_kwh * rate
    # Electricity usage alert

    if current_load > 2:
     alert_message = "High Electricity Usage Alert!"
    else:
     alert_message = "Electricity Usage is Normal"

    return render_template(
        "index.html",
        current_load=round(current_load, 3),
        prediction=round(prediction, 3),
        chart_labels=chart_labels,
        chart_values=chart_values,
        daily_kwh=round(daily_kwh, 2),
        monthly_kwh=round(monthly_kwh, 2),
        estimated_bill=round(estimated_bill, 2),
        alert_message=alert_message,
        daily_labels=daily_labels,
        daily_values=daily_values,
        monthly_labels=monthly_labels,
        monthly_values=monthly_values,
        actual_values=actual_values,
        predicted_values=predicted_values,
        mae=round(mae, 3),
       rmse=round(rmse, 3),
       r2=round(r2, 3),
)

@app.route("/user_prediction", methods=["GET", "POST"])
def user_prediction():

    prediction = None
    estimated_bill = None

    if request.method == "POST":

        hour = int(request.form["hour"])
        day = int(request.form["day"])
        month = int(request.form["month"])
        day_of_week = int(request.form["day_of_week"])
        previous_hour = float(request.form["previous_hour"])
        previous_day = float(request.form["previous_day"])

        input_data = pd.DataFrame([{
            "hour": hour,
            "day": day,
            "month": month,
            "day_of_week": day_of_week,
            "previous_hour": previous_hour,
            "previous_day": previous_day
        }])

        prediction = round(
            float(model.predict(input_data)[0]), 3
        )

        rate = 7
        estimated_bill = round(prediction * 24 * 30 * rate, 2)

    return render_template(
        "user_prediction.html",
        prediction=prediction,
        estimated_bill=estimated_bill
    )

if __name__ == "__main__":
    app.run(debug=True)