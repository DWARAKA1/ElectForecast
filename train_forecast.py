import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from forecast_model import ElectricityForecaster
import os

def load_data():
    """Load and preprocess the electricity consumption data"""
    path = kagglehub.dataset_download("uciml/electric-power-consumption-data-set")
    
    df = pd.read_csv(os.path.join(path, "household_power_consumption.txt"), 
                     sep=';', na_values='?', low_memory=False)
    
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df = df.set_index('DateTime').drop(['Date', 'Time'], axis=1)
    
    # Clean data
    df = df.dropna()
    
    print(f"Loaded data shape: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    return df

def train_model():
    """Train the electricity forecasting model"""
    print("Loading data...")
    df = load_data()
    
    print("Training forecasting model...")
    forecaster = ElectricityForecaster()
    
    # Train model
    X_train, y_train = forecaster.train(df)
    print(f"Training completed with {len(X_train)} samples")
    
    # Evaluate model
    metrics = forecaster.evaluate(df)
    print(f"Model Performance:")
    print(f"MAE: {metrics['MAE']:.4f} kW")
    print(f"RMSE: {metrics['RMSE']:.4f} kW")
    
    # Save model
    forecaster.save_model('electricity_forecaster.pkl')
    print("Model saved successfully!")
    
    return forecaster, df

def make_forecast(forecaster, df, hours=24):
    """Generate short-term forecast"""
    print(f"Generating {hours}-hour forecast...")
    
    predictions = forecaster.predict(df, steps=hours)
    
    # Create forecast timestamps
    last_timestamp = df.index[-1]
    forecast_timestamps = pd.date_range(
        start=last_timestamp + pd.Timedelta(hours=1),
        periods=hours,
        freq='H'
    )
    
    forecast_df = pd.DataFrame({
        'timestamp': forecast_timestamps,
        'predicted_power': predictions
    })
    
    return forecast_df

def visualize_forecast(df, forecast_df):
    """Visualize the forecast results"""
    plt.figure(figsize=(15, 8))
    
    # Plot last 7 days of actual data
    last_week = df.tail(168)  # 7 days * 24 hours
    
    plt.subplot(2, 1, 1)
    plt.plot(last_week.index, last_week['Global_active_power'], 
             label='Actual', color='blue', alpha=0.7)
    plt.plot(forecast_df['timestamp'], forecast_df['predicted_power'], 
             label='Forecast', color='red', linewidth=2)
    plt.title('Electricity Consumption Forecast')
    plt.ylabel('Power (kW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot forecast only
    plt.subplot(2, 1, 2)
    plt.plot(forecast_df['timestamp'], forecast_df['predicted_power'], 
             color='red', marker='o', linewidth=2)
    plt.title('24-Hour Forecast Detail')
    plt.xlabel('Time')
    plt.ylabel('Power (kW)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    return plt.gcf()

def main():
    """Main execution function"""
    # Train model
    forecaster, df = train_model()
    
    # Generate forecast
    forecast_df = make_forecast(forecaster, df, hours=24)
    
    # Display forecast
    print("\n24-Hour Electricity Consumption Forecast:")
    print(forecast_df.to_string(index=False))
    
    # Save forecast
    forecast_df.to_csv('electricity_forecast.csv', index=False)
    print("\nForecast saved to 'electricity_forecast.csv'")
    
    # Visualize
    fig = visualize_forecast(df, forecast_df)
    fig.savefig('forecast_plot.png', dpi=300, bbox_inches='tight')
    print("Forecast plot saved to 'forecast_plot.png'")
    
    # Summary statistics
    print(f"\nForecast Summary:")
    print(f"Average predicted consumption: {forecast_df['predicted_power'].mean():.2f} kW")
    print(f"Peak predicted consumption: {forecast_df['predicted_power'].max():.2f} kW")
    print(f"Minimum predicted consumption: {forecast_df['predicted_power'].min():.2f} kW")

if __name__ == "__main__":
    main()