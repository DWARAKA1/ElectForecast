import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from forecast_model import ElectricityForecaster
import kagglehub
import os

@st.cache_data
def load_data():
    """Load electricity consumption data"""
    path = kagglehub.dataset_download("uciml/electric-power-consumption-data-set")
    df = pd.read_csv(os.path.join(path, "household_power_consumption.txt"), 
                     sep=';', na_values='?', low_memory=False)
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df = df.set_index('DateTime').drop(['Date', 'Time'], axis=1).dropna()
    return df

def main():
    st.title("🏠 Household Electricity Demand Forecasting")
    st.markdown("Short-term electricity consumption prediction for a single home")
    
    # Load data
    with st.spinner("Loading data..."):
        df = load_data()
    
    st.success(f"Data loaded: {df.shape[0]:,} records from {df.index.min().date()} to {df.index.max().date()}")
    
    # Sidebar controls
    st.sidebar.header("Forecast Settings")
    forecast_hours = st.sidebar.slider("Forecast Hours", 1, 72, 24)
    
    if st.sidebar.button("Generate Forecast"):
        with st.spinner("Training model and generating forecast..."):
            # Train model
            forecaster = ElectricityForecaster()
            forecaster.train(df)
            
            # Generate forecast
            predictions = forecaster.predict(df, steps=forecast_hours)
            
            # Create forecast dataframe
            last_timestamp = df.index[-1]
            forecast_timestamps = pd.date_range(
                start=last_timestamp + pd.Timedelta(hours=1),
                periods=forecast_hours,
                freq='H'
            )
            
            forecast_df = pd.DataFrame({
                'Time': forecast_timestamps,
                'Predicted_Power_kW': predictions
            })
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Avg Forecast", f"{predictions.mean():.2f} kW")
                st.metric("Peak Forecast", f"{predictions.max():.2f} kW")
            
            with col2:
                st.metric("Min Forecast", f"{predictions.min():.2f} kW")
                st.metric("Total Energy", f"{predictions.sum():.1f} kWh")
            
            # Plot forecast
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
            
            # Last week + forecast
            last_week = df.tail(168)
            ax1.plot(last_week.index, last_week['Global_active_power'], 
                    label='Historical', alpha=0.7)
            ax1.plot(forecast_timestamps, predictions, 
                    label='Forecast', color='red', linewidth=2)
            ax1.set_title('Electricity Consumption: Historical + Forecast')
            ax1.set_ylabel('Power (kW)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Forecast detail
            ax2.plot(forecast_timestamps, predictions, 
                    color='red', marker='o', linewidth=2)
            ax2.set_title(f'{forecast_hours}-Hour Forecast Detail')
            ax2.set_xlabel('Time')
            ax2.set_ylabel('Power (kW)')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Forecast table
            st.subheader("Detailed Forecast")
            st.dataframe(forecast_df, use_container_width=True)
            
            # Download forecast
            csv = forecast_df.to_csv(index=False)
            st.download_button(
                label="Download Forecast CSV",
                data=csv,
                file_name=f"electricity_forecast_{forecast_hours}h.csv",
                mime="text/csv"
            )
    
    # Show recent data
    st.subheader("Recent Consumption Data")
    recent_data = df.tail(48)[['Global_active_power', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']]
    st.line_chart(recent_data)
    
    # Data statistics
    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Avg Consumption", f"{df['Global_active_power'].mean():.2f} kW")
    with col3:
        st.metric("Peak Consumption", f"{df['Global_active_power'].max():.2f} kW")
    with col4:
        st.metric("Data Period", f"{(df.index.max() - df.index.min()).days} days")

if __name__ == "__main__":
    main()