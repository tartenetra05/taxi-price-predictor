# taxi-price-predictor
Taxi fare prediction using regression models in Python
# Taxi Fare Prediction

## Project Overview
This machine learning project predicts taxi trip fares based on trip distance, duration, fare rates, passenger count, traffic conditions, weather, and time-related features.

## Objectives
- Explore and analyze taxi trip data.
- Handle missing values in numerical and categorical features.
- Train and compare regression models.
- Evaluate model performance using R², MAE, and RMSE.
- Save the trained model for future predictions.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Jupyter Notebook in VS Code

## Machine Learning Models
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Tuned Random Forest Regressor

## Best Model
The Random Forest Regressor achieved the best test-set performance.

| Metric | Score |
|---|---:|
| R² | 0.945 |
| MAE | 6.25 |
| RMSE | 11.36 |

## Key Findings
- Trip distance was the most important feature.
- Per-kilometer rate and trip duration also influenced predictions.
- The model showed higher prediction errors for some high-fare, long-distance trips.

## Project Files
- `Taxi_Fare_Prediction.ipynb` — Data analysis, preprocessing, model training, and evaluation
- `random_forest_taxi_model.pkl` — Saved trained model
- `feature_importance.csv` — Feature importance results
- `taxi_trip_pricing.csv` — Dataset

## Limitations
The dataset contains missing values and unusual high-fare records. The model's performance is based on this dataset and should not be assumed to represent real-world taxi pricing accuracy without further validation.

## Conclusion
The Random Forest Regressor performed better than the other tested models on the held-out test set and was selected as the final model.
