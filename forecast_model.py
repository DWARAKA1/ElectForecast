import numpy as np
from sklearn.ensemble import RandomForestRegressor

class ElectricityForecaster:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.trained = False

    def train(self, df):
        # Use last 168 hours for training (or all if you want)
        df = df.dropna()
        X = df[['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3', 'Voltage']]
        y = df['Global_active_power']
        self.model.fit(X, y)
        self.trained = True

    def predict(self, df, steps=24):
        # Predict next 'steps' hours using last available data
        last = df.tail(steps)
        X_pred = last[['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3', 'Voltage']]
        preds = self.model.predict(X_pred)
        return preds