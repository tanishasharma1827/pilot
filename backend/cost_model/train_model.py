"""
Training script for trip cost prediction model.
Generates synthetic data, trains RandomForestRegressor, and saves the model.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
import sys
from pathlib import Path

# Add parent directory to path to import feature_engineering
sys.path.append(str(Path(__file__).parent.parent.parent))
from backend.cost_model.feature_engineering import FeatureEngineer

# Set random seed for reproducibility
np.random.seed(42)


def generate_synthetic_data(n_samples=5000):
    """
    Generate synthetic dataset for trip cost prediction.
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        DataFrame with features and target variable
    """
    
    # Define possible values for categorical features
    cities = ['Manali', 'Goa', 'Jaipur', 'Kerala', 'Ladakh', 'Udaipur', 
              'Coorg', 'Darjeeling', 'Rishikesh', 'Ooty']
    
    stay_types = ['Budget', 'Standard', 'Premium']
    transport_modes = ['Bus', 'Train', 'Cab', 'Mixed']
    seasons = ['Summer', 'Winter', 'Monsoon']
    
    # Generate random samples
    data = {
        'city': np.random.choice(cities, n_samples),
        'days': np.random.randint(1, 15, n_samples),
        'group_size': np.random.randint(1, 11, n_samples),
        'stay_type': np.random.choice(stay_types, n_samples),
        'transport_mode': np.random.choice(transport_modes, n_samples),
        'season': np.random.choice(seasons, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Calculate base costs based on features
    # City base cost
    city_base = {
        'Manali': 2000, 'Goa': 2500, 'Jaipur': 1800, 'Kerala': 2200,
        'Ladakh': 3000, 'Udaipur': 1900, 'Coorg': 2100, 'Darjeeling': 2000,
        'Rishikesh': 1700, 'Ooty': 1900
    }
    
    # Stay type multiplier
    stay_mult = {'Budget': 0.8, 'Standard': 1.0, 'Premium': 1.5}
    
    # Transport mode multiplier
    transport_mult = {'Bus': 0.7, 'Train': 0.85, 'Cab': 1.4, 'Mixed': 1.1}
    
    # Season multiplier
    season_mult = {'Summer': 1.0, 'Winter': 1.3, 'Monsoon': 0.9}
    
    # Calculate base cost per person per day
    df['base_per_person'] = df['city'].map(city_base)
    
    # Apply multipliers
    df['cost'] = (
        df['base_per_person'] * 
        df['days'] * 
        df['group_size'] * 
        df['stay_type'].map(stay_mult) * 
        df['transport_mode'].map(transport_mult) * 
        df['season'].map(season_mult)
    )
    
    # Add some random noise (±10%)
    noise = np.random.normal(1, 0.1, n_samples)
    df['total_trip_cost'] = (df['cost'] * noise).round(-2)  # Round to nearest 100
    
    # Drop intermediate calculation columns
    df = df.drop(['base_per_person', 'cost'], axis=1)
    
    return df


def train_model(X_train, y_train):
    """
    Train RandomForestRegressor model.
    
    Args:
        X_train: Training features
        y_train: Training targets
        
    Returns:
        Trained model
    """
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model and print metrics.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test targets
    """
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION METRICS")
    print("="*50)
    print(f"RMSE: ₹{rmse:,.2f}")
    print(f"R² Score: {r2:.4f}")
    print(f"Accuracy (within ±20%): {calculate_accuracy_within_percentage(y_test, y_pred, 20):.2f}%")
    print("="*50 + "\n")
    
    return rmse, r2


def calculate_accuracy_within_percentage(y_true, y_pred, percentage):
    """
    Calculate the percentage of predictions within a certain percentage of true values.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        percentage: Percentage threshold
        
    Returns:
        Accuracy percentage
    """
    diff_percentage = np.abs((y_true - y_pred) / y_true) * 100
    return np.mean(diff_percentage <= percentage) * 100


def save_model_artifacts(model, feature_engineer, path='backend/cost_model/model_artifacts'):
    """
    Save model and feature engineer to disk.
    
    Args:
        model: Trained model
        feature_engineer: Fitted FeatureEngineer instance
        path: Directory path to save artifacts
    """
    os.makedirs(path, exist_ok=True)
    
    # Save model
    joblib.dump(model, os.path.join(path, 'model.pkl'))
    
    # Save feature engineer
    feature_engineer.save(path)
    
    print(f"✅ Model artifacts saved to {path}")


def load_model_artifacts(path='backend/cost_model/model_artifacts'):
    """
    Load model and feature engineer from disk.
    
    Args:
        path: Directory path to load artifacts from
        
    Returns:
        tuple: (model, feature_engineer)
    """
    model = joblib.load(os.path.join(path, 'model.pkl'))
    feature_engineer = FeatureEngineer().load(path)
    
    return model, feature_engineer


def main():
    """Main training pipeline."""
    
    print("🚀 Starting trip cost model training...")
    
    # Generate synthetic data
    print("📊 Generating synthetic dataset...")
    df = pd.read_csv("real_trip_dataset.csv")
    print(f"✅ Generated {len(df)} samples")
    
    # Feature engineering
    print("🔧 Performing feature engineering...")
    feature_engineer = FeatureEngineer()
    
    # Separate features and target
    X = df.drop('total_trip_cost', axis=1)
    y = df['total_trip_cost']
    
    # Fit and transform features
    X_transformed = feature_engineer.fit_transform(X)
    
    # Split data
    print("✂️ Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_transformed, y, test_size=0.2, random_state=42
    )
    
    # Train model
    print("🤖 Training RandomForestRegressor model...")
    model = train_model(X_train, y_train)
    
    # Evaluate model
    print("📈 Evaluating model performance...")
    rmse, r2 = evaluate_model(model, X_test, y_test)
    
    # Save model artifacts
    print("💾 Saving model artifacts...")
    save_model_artifacts(model, feature_engineer)
    
    print("✅ Training completed successfully!")
    
    # Show sample predictions
    print("\n📝 Sample Predictions:")
    sample_indices = np.random.choice(len(X_test), 5, replace=False)
    for idx in sample_indices:
        true_cost = y_test.iloc[idx]
        pred_cost = model.predict(X_test[idx].reshape(1, -1))[0]
        error_pct = abs((true_cost - pred_cost) / true_cost) * 100
        print(f"  True: ₹{true_cost:,.0f} | Pred: ₹{pred_cost:,.0f} | Error: {error_pct:.1f}%")


if __name__ == "__main__":
    main()