#!/usr/bin/env python3
"""
Quick script to run electricity demand forecasting
"""

from train_forecast import main

if __name__ == "__main__":
    print("🏠 ElectForecast - Household Electricity Demand Forecasting")
    print("=" * 60)
    main()
    print("\n✅ Forecasting complete!")
    print("\nNext steps:")
    print("1. Check 'electricity_forecast.csv' for detailed predictions")
    print("2. View 'forecast_plot.png' for visualization")
    print("3. Run 'streamlit run forecast_app.py' for web interface")