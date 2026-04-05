from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import os

from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# ================================
# LOAD DATASET
# ================================
data = pd.read_csv("weather data.csv")

# ================================
# FEATURE ENGINEERING
# ================================
data['date'] = pd.to_datetime(data['date'])

data['month'] = data['date'].dt.month
data['day'] = data['date'].dt.day
data['day_of_year'] = data['date'].dt.dayofyear
data['week_of_year'] = data['date'].dt.isocalendar().week.astype(int)
data['quarter'] = data['date'].dt.quarter
data['year'] = data['date'].dt.year

X = data[['month', 'day', 'day_of_year', 'week_of_year', 'quarter', 'year']]

targets = {
    "precipitation": "mm",
    "wind": "m/s",
    "temp_min": "°C",
    "temp_max": "°C"
}

# ================================
# TRAIN MODEL
# ================================
models = {}

for target in targets:
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42
    )
    model.fit(X, data[target])
    models[target] = model

print("✅ Model trained successfully")

# ================================
# ROUTE
# ================================
@app.route("/", methods=["GET", "POST"])
def index():
    predictions = {}
    selected_date = ""
    season = ""

    if request.method == "POST":
        selected_date = request.form["date"]
        input_date = pd.to_datetime(selected_date)

        # Features
        features = np.array([[ 
            input_date.month,
            input_date.day,
            input_date.dayofyear,
            input_date.isocalendar().week,
            input_date.quarter,
            input_date.year
        ]])

        # Predictions
        for target, unit in targets.items():
            value = models[target].predict(features)[0]
            predictions[target] = f"{value:.2f} {unit}"

        # ================================
        # SEASON DETECTION
        # ================================
        month = input_date.month

        if month in [3, 4, 5]:
            season = "summer"
        elif month in [6, 7, 8, 9]:
            season = "rainy"
        elif month in [10, 11]:
            season = "autumn"
        else:
            season = "winter"

    return render_template("index.html",
                           predictions=predictions,
                           selected_date=selected_date,
                           season=season)

# ================================
# RUN APP
# ================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)