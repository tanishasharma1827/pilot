"""
Prediction module for trip cost estimation.
Loads trained model and makes predictions on new inputs.
"""

import pandas as pd
import numpy as np
import joblib
import os
import sys
from pathlib import Path

# Add parent directory to path to import feature_engineering
sys.path.append(str(Path(__file__).parent.parent.parent))
from backend.cost_model.feature_engineering import FeatureEngineer, create_sample_input


class TripCostPredictor:
    """
    Handles trip cost predictions using trained model.
    """
    
    def __init__(self, model_path='backend/cost_model/model_artifacts'):
        """
        Initialize predictor by loading model and feature engineer.
        
        Args:
            model_path: Path to model artifacts directory
        """
        self.model_path = model_path
        self.model = None
        self.feature_engineer = None
        self.load_artifacts()
    
    def load_artifacts(self):
        """Load model and feature engineer from disk."""
        try:
            # Load model
            model_file = os.path.join(self.model_path, 'model.pkl')
            if not os.path.exists(model_file):
                raise FileNotFoundError(f"Model file not found at {model_file}")
            
            self.model = joblib.load(model_file)
            
            # Load feature engineer
            self.feature_engineer = FeatureEngineer().load(self.model_path)
            
            print(f"✅ Model artifacts loaded successfully from {self.model_path}")
            
        except Exception as e:
            print(f"❌ Error loading model artifacts: {str(e)}")
            raise
    
    def predict(self, input_dict):
        """
        Predict trip cost for given input parameters.
        
        Args:
            input_dict: Dictionary containing:
                - city: str
                - days: int
                - group_size: int
                - stay_type: str (Budget/Standard/Premium)
                - transport_mode: str (Bus/Train/Cab/Mixed)
                - season: str (Summer/Winter/Monsoon)
                
        Returns:
            float: Predicted trip cost
        """
        # Validate input
        self._validate_input(input_dict)
        
        # Create DataFrame from input
        df = create_sample_input(
            city=input_dict['city'],
            days=input_dict['days'],
            group_size=input_dict['group_size'],
            stay_type=input_dict['stay_type'],
            transport_mode=input_dict['transport_mode'],
            season=input_dict['season']
        )
        
        # Transform features
        X = self.feature_engineer.transform(df)
        
        # Make prediction
        prediction = self.model.predict(X)[0]
        
        # Round to nearest 100 for cleaner output
        prediction = round(prediction / 100) * 100
        
        return float(prediction)
    
    def predict_batch(self, input_list):
        """
        Predict trip costs for multiple inputs.
        
        Args:
            input_list: List of input dictionaries
            
        Returns:
            List of predicted costs
        """
        return [self.predict(input_dict) for input_dict in input_list]
    
    def _validate_input(self, input_dict):
        """Validate input parameters."""
        required_fields = ['city', 'days', 'group_size', 'stay_type', 
                          'transport_mode', 'season']
        
        for field in required_fields:
            if field not in input_dict:
                raise ValueError(f"Missing required field: {field}")
        
        # Validate numeric fields
        if input_dict['days'] < 1:
            raise ValueError("Days must be at least 1")
        
        if input_dict['group_size'] < 1:
            raise ValueError("Group size must be at least 1")
        
        # Validate categorical fields
        valid_stay = ['Budget', 'Standard', 'Premium']
        if input_dict['stay_type'] not in valid_stay:
            raise ValueError(f"stay_type must be one of {valid_stay}")
        
        valid_transport = ['Bus', 'Train', 'Cab', 'Mixed']
        if input_dict['transport_mode'] not in valid_transport:
            raise ValueError(f"transport_mode must be one of {valid_transport}")
        
        valid_season = ['Summer', 'Winter', 'Monsoon']
        if input_dict['season'] not in valid_season:
            raise ValueError(f"season must be one of {valid_season}")


def predict_trip_cost(city, days, group_size, stay_type, transport_mode, season):
    """
    Convenience function for making a single prediction.
    
    Args:
        city: Destination city
        days: Number of days
        group_size: Number of travellers
        stay_type: Budget/Standard/Premium
        transport_mode: Bus/Train/Cab/Mixed
        season: Summer/Winter/Monsoon
        
    Returns:
        float: Predicted trip cost
    """
    predictor = TripCostPredictor()
    
    input_dict = {
        'city': city,
        'days': days,
        'group_size': group_size,
        'stay_type': stay_type,
        'transport_mode': transport_mode,
        'season': season
    }
    
    return predictor.predict(input_dict)


def main():
    """Example usage of the prediction module."""
    
    # Example input
    test_input = {
        'city': 'Goa',
        'days': 5,
        'group_size': 3,
        'stay_type': 'Standard',
        'transport_mode': 'Train',
        'season': 'Winter'
    }
    
    try:
        # Initialize predictor
        predictor = TripCostPredictor()
        
        # Make prediction
        predicted_cost = predictor.predict(test_input)
        
        print("\n" + "="*50)
        print("TRIP COST PREDICTION")
        print("="*50)
        print(f"Destination: {test_input['city']}")
        print(f"Duration: {test_input['days']} days")
        print(f"Group Size: {test_input['group_size']}")
        print(f"Stay Type: {test_input['stay_type']}")
        print(f"Transport: {test_input['transport_mode']}")
        print(f"Season: {test_input['season']}")
        print("-"*50)
        print(f"Predicted Trip Cost: ₹{predicted_cost:,.0f}")
        print("="*50)
        
        # Test batch prediction
        print("\n🔄 Testing batch prediction...")
        test_batch = [
            {'city': 'Manali', 'days': 4, 'group_size': 2, 'stay_type': 'Budget', 
             'transport_mode': 'Bus', 'season': 'Summer'},
            {'city': 'Jaipur', 'days': 3, 'group_size': 4, 'stay_type': 'Premium', 
             'transport_mode': 'Cab', 'season': 'Winter'}
        ]
        
        batch_predictions = predictor.predict_batch(test_batch)
        for i, pred in enumerate(batch_predictions):
            print(f"  Trip {i+1}: ₹{pred:,.0f}")
        
    except Exception as e:
        print(f"❌ Error making prediction: {str(e)}")


if __name__ == "__main__":
    main()