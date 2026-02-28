"""
Feature engineering module for trip cost prediction.
Handles encoding of categorical features and feature transformations.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
import os

class FeatureEngineer:
    """
    Handles feature encoding and transformation for trip cost prediction.
    """
    
    def __init__(self):
        self.encoder = None
        self.scaler = None
        self.categorical_features = ['city', 'stay_type', 'transport_mode', 'season']
        self.numerical_features = ['days', 'group_size']
        self.feature_names = None
        
    def fit(self, df):
        """
        Fit the encoder and scaler on the training data.
        
        Args:
            df: DataFrame containing all features
        """
        # Fit OneHotEncoder for categorical features
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoded_cats = self.encoder.fit_transform(df[self.categorical_features])
        
        # Get feature names after encoding
        cat_feature_names = self.encoder.get_feature_names_out(self.categorical_features)
        
        # Fit StandardScaler for numerical features
        self.scaler = StandardScaler()
        scaled_nums = self.scaler.fit_transform(df[self.numerical_features])
        
        # Combine all feature names
        self.feature_names = list(cat_feature_names) + self.numerical_features
        
        return self
    
    def transform(self, df):
        """
        Transform the input data using fitted encoder and scaler.
        
        Args:
            df: DataFrame containing all features
            
        Returns:
            Transformed feature matrix
        """
        if self.encoder is None or self.scaler is None:
            raise ValueError("Encoder and scaler must be fitted before transform")
        
        # Encode categorical features
        encoded_cats = self.encoder.transform(df[self.categorical_features])
        
        # Scale numerical features
        scaled_nums = self.scaler.transform(df[self.numerical_features])
        
        # Combine features
        X = np.hstack([encoded_cats, scaled_nums])
        
        return X
    
    def fit_transform(self, df):
        """
        Fit the encoder and scaler and transform the data.
        
        Args:
            df: DataFrame containing all features
            
        Returns:
            Transformed feature matrix
        """
        self.fit(df)
        return self.transform(df)
    
    def save(self, path):
        """
        Save the fitted encoder and scaler to disk.
        
        Args:
            path: Directory path to save the models
        """
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.encoder, os.path.join(path, 'encoder.pkl'))
        joblib.dump(self.scaler, os.path.join(path, 'scaler.pkl'))
        joblib.dump(self.feature_names, os.path.join(path, 'feature_names.pkl'))
    
    def load(self, path):
        """
        Load fitted encoder and scaler from disk.
        
        Args:
            path: Directory path to load the models from
        """
        self.encoder = joblib.load(os.path.join(path, 'encoder.pkl'))
        self.scaler = joblib.load(os.path.join(path, 'scaler.pkl'))
        self.feature_names = joblib.load(os.path.join(path, 'feature_names.pkl'))
        return self


def create_sample_input(city, days, group_size, stay_type, transport_mode, season):
    """
    Create a DataFrame from input parameters for prediction.
    
    Args:
        city: Destination city
        days: Number of days
        group_size: Number of travellers
        stay_type: Budget/Standard/Premium
        transport_mode: Bus/Train/Cab/Mixed
        season: Summer/Winter/Monsoon
        
    Returns:
        DataFrame with the input data
    """
    data = {
        'city': [city],
        'days': [days],
        'group_size': [group_size],
        'stay_type': [stay_type],
        'transport_mode': [transport_mode],
        'season': [season]
    }
    return pd.DataFrame(data)