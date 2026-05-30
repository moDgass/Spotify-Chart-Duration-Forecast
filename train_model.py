import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from xgboost import XGBRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("SPOTIFY CHART PERFORMANCE FORECASTING MODEL")
print("=" * 70)

DATA_DIR = "./spotify_data"

print("\n1. Loading data...")
charts_songs = pd.read_csv(f"{DATA_DIR}/charts_songs_daily.csv", nrows=100000)
print(f"   Charts songs: {charts_songs.shape}")

print("\n2. Preparing data...")
df_model = charts_songs.dropna(subset=['streams']).copy()
print(f"   After removing missing streams: {df_model.shape}")

if 'date' in df_model.columns:
    df_model['date'] = pd.to_datetime(df_model['date'])
    df_model['year'] = df_model['date'].dt.year
    df_model['month'] = df_model['date'].dt.month
    df_model['day_of_week'] = df_model['date'].dt.dayofweek
    df_model['quarter'] = df_model['date'].dt.quarter
    df_model['day_of_year'] = df_model['date'].dt.dayofyear

df_model['rank_percentile'] = (1 - df_model['rank'] / df_model['rank'].max()) * 100

print("\n3. Feature selection...")
target = 'streams'
numeric_cols = df_model.select_dtypes(include=[np.number]).columns.tolist()
numeric_features = [col for col in numeric_cols if col != target and col not in ['entry_rank']]

X = df_model[numeric_features].fillna(df_model[numeric_features].mean())
y = df_model[target]

print(f"   Features ({len(numeric_features)}): {numeric_features[:5]}...")
print(f"   Target: {target}")
print(f"   X shape: {X.shape}, y shape: {y.shape}")

print("\n4. Train-test split...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"   Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")

print("\n5. Training models...")
models = {
    'XGBoost': XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, verbosity=0),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
}

results = {}
for name, model in models.items():
    print(f"\n   {name}...")
    model.fit(X_train_scaled, y_train)
    
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    
    train_mse = mean_squared_error(y_train, y_pred_train)
    test_mse = mean_squared_error(y_test, y_pred_test)
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    
    results[name] = {
        'model': model,
        'train_mse': train_mse,
        'test_mse': test_mse,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_rmse': np.sqrt(train_mse),
        'test_rmse': np.sqrt(test_mse)
    }
    
    print(f"      Train R2: {train_r2:.4f}, Test R2: {test_r2:.4f}")
    print(f"      Train RMSE: {np.sqrt(train_mse):.0f}, Test RMSE: {np.sqrt(test_mse):.0f}")

print("\n6. Model comparison...")
results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Train R2': [results[m]['train_r2'] for m in results.keys()],
    'Test R2': [results[m]['test_r2'] for m in results.keys()],
    'Train RMSE': [results[m]['train_rmse'] for m in results.keys()],
    'Test RMSE': [results[m]['test_rmse'] for m in results.keys()],
})

print("\n" + results_df.to_string())
best_model_name = results_df.loc[results_df['Test R2'].idxmax(), 'Model']
best_model = results[best_model_name]['model']
print(f"\nBest Model: {best_model_name} (Test R2: {results[best_model_name]['test_r2']:.4f})")

print("\n7. Feature importance...")
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'Feature': numeric_features,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\nTop 10 Important Features:")
    for idx, row in feature_importance.head(10).iterrows():
        print(f"   {row['Feature']:25s}: {row['Importance']:.4f}")

print("\n8. Saving model...")
model_output_dir = "./models"
os.makedirs(model_output_dir, exist_ok=True)

model_path = f"{model_output_dir}/chart_forecaster_{best_model_name.lower().replace(' ', '_')}.pkl"
scaler_path = f"{model_output_dir}/scaler.pkl"

joblib.dump(best_model, model_path)
joblib.dump(scaler, scaler_path)
print(f"   Model: {model_path}")
print(f"   Scaler: {scaler_path}")

metadata = {
    'model_name': best_model_name,
    'target': target,
    'num_features': len(numeric_features),
    'features': numeric_features,
    'test_r2': float(results[best_model_name]['test_r2']),
    'test_rmse': float(results[best_model_name]['test_rmse']),
    'test_mae': float(results[best_model_name]['test_mae'])
}

metadata_path = f"{model_output_dir}/metadata.json"
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"   Metadata: {metadata_path}")

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETE")
print("=" * 70)
