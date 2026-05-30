# Spotify Chart Duration Forecast

A production-ready machine learning pipeline for forecasting song duration on Spotify charts using time-series analysis with proper data leakage prevention.

## Project Overview

This project builds predictive models to forecast song performance metrics (streams) on Spotify charts using historical chart data. It demonstrates best practices for time-series machine learning including:

- ✅ Proper temporal validation (TimeSeriesSplit - no data leakage)
- ✅ Lag feature engineering (yesterday's data predicts today)
- ✅ Automatic log transformations via TransformedTargetRegressor
- ✅ Production-safe prediction pipeline
- ✅ Feature interpretability with SHAP & permutation importance

## Key Features

### Data Pipeline
- Loads Spotify chart data from Kaggle (50,000+ records)
- Merges track metadata with daily chart performance
- Creates lag features (1-day, 7-day momentum)
- Handles missing values with median imputation
- Scales features for optimal model performance

### Models Implemented
- **XGBoost Regressor** (Best performer: R² = 0.9839)
- **Gradient Boosting Regressor** (R² = 0.9835)
- **Random Forest Regressor** (R² = 0.9828)

All models wrapped in `TransformedTargetRegressor` for safe log transformations.

### Time-Series Validation
- 3-fold TimeSeriesSplit ensures chronological integrity
- No future data leaks into training
- Fold structure: Training → Validation → Test (temporal order preserved)

### Production Safety
```python
# Model predictions are automatically inverse-transformed
# NO manual np.expm1() needed - prevents developer mistakes!
predictions = pipeline.predict(X_new)  # Returns raw stream counts
```

## Project Structure

```
├── duration_forecaster.ipynb    # Main ML pipeline (all cells executed)
├── dataset_loader.py             # Utilities for data access
├── train_model.py                # Standalone training script
├── models/
│   ├── spotify_forecast_pipeline_xgboost.pkl
│   ├── spotify_forecast_pipeline_gradient_boosting.pkl
│   ├── metadata.json             # Model specs & performance metrics
│   └── ...
├── spotify_data/                 # Kaggle dataset (not tracked in git)
└── README.md                      # This file
```

## Installation

### 1. Clone Repository
```bash
git clone <your-repo-url>
cd Spotify-Chart-Duration-Forecast
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Kaggle Credentials
```bash
pip install kagglehub
# Create ~/.kaggle/kaggle.json with your API credentials
```

## Usage

### Run Full Pipeline
```bash
jupyter notebook duration_forecaster.ipynb
```

### Load Pre-trained Model
```python
import joblib
import pandas as pd

# Load saved pipeline
pipeline = joblib.load('./models/spotify_forecast_pipeline_xgboost.pkl')

# Prepare features for 1 track, multiple days
X_new = pd.DataFrame({
    'streams_yesterday': [50000],
    'rank_yesterday': [15],
    'streams_7days_ago': [45000],
    'weekly_stream_momentum': [5000],
    'days_on_chart': [20],
    'consecutive_days': [10],
    'month': [5],
    'day_of_week': [3],
    'day_of_year': [150]
})

# Get predictions (raw stream counts, no transformation needed)
predictions = pipeline.predict(X_new)
print(f"Predicted streams: {predictions[0]:.0f}")
```

### Model Performance (Test Set)
- **Best Model**: XGBoost
  - R² Score: 0.9839
  - RMSE: 133 streams
  - MAE: 88 streams
  - MAPE: 4.54%

## Key Insights

### Feature Importance (Top 5)
1. **streams_yesterday** (1.5x more important than others)
2. **streams_7days_ago** (weekly momentum indicator)
3. **rank_yesterday** (position momentum)
4. **consecutive_days** (chart tenure)
5. **day_of_week** (temporal pattern)

### Why This Works
- Songs maintain momentum - yesterday's performance is the best predictor
- 7-day momentum captures trend direction
- Time-based features capture seasonal patterns
- No data leakage - only uses past information

## Architecture Decisions

### Why TransformedTargetRegressor?
Modern ML pipelines require automatic target transformations:
- Prevents developer mistakes (forgetting expm1)
- Ensures consistent transformation in train/predict
- Handles log scaling of non-negative targets safely

### Why TimeSeriesSplit?
Time-series data is fundamentally different from i.i.d. data:
- Random train/test split = data leakage
- TimeSeriesSplit = chronological integrity
- Fold structure: Training always before validation

### Why Lag Features Not Current Day?
- Current-day rank directly determines streams (near-perfect correlation)
- Real forecasting uses historical data, not future
- This pipeline predicts using only information from yesterday

## Data Leakage Prevention

**The Problem**: Naïve models cheated by using `rank` (the thing that determines streams)
- Rank #1 = highest streams (tautological relationship)
- Model achieved R² = 0.9892 but was predicting the target proxy

**The Solution**: Replace with lag features
- `streams_yesterday` = yesterday's stream count
- `rank_yesterday` = yesterday's chart position  
- `streams_7days_ago` = momentum indicator
- **Result**: R² = 0.9839 (realistic, leak-free)

## Development Notes

### Dependencies
- Python 3.14.3
- scikit-learn 1.8.0 (Pipeline, TimeSeriesSplit, TransformedTargetRegressor)
- XGBoost 3.2.0
- Pandas 3.0.3
- Matplotlib/Seaborn (visualization)
- SHAP (feature interpretability)
- Joblib (model serialization)
- Kagglehub (data access)

### Common Issues & Solutions

**Issue**: `NotFittedError` in SHAP analysis
- **Cause**: Using fitted pipeline instead of raw model
- **Solution**: Extract base regressor from TransformedTargetRegressor before SHAP

**Issue**: Index misalignment in TimeSeriesSplit
- **Cause**: Creating X/y from separately sorted dataframes
- **Solution**: Sort once, create X/y directly from sorted data

**Issue**: Manual expm1() in production
- **Cause**: Forgetting pipeline handles transformation
- **Solution**: Use `pipeline.predict()` directly, no inverse needed

## Future Improvements

- [ ] Add exogenous features (artist popularity, genre trends)
- [ ] Implement ensemble stacking
- [ ] Add real-time prediction API
- [ ] Deploy to production (Docker + FastAPI)
- [ ] Monitoring & retraining pipeline

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request with description

## License

MIT License - See LICENSE file for details

## Citation

If you use this project, please cite:
```
Spotify Chart Duration Forecast (2026)
Dataset: Spotify Charts via Kaggle
```

---

**Last Updated**: May 2026  
**Status**: Production Ready ✅
