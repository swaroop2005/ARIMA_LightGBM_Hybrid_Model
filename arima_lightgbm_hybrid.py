"""
ARIMA + LightGBM Hybrid Model for Biomass Forecasting
Shell 2023 AI Hackathon - Agricultural Waste Challenge

This hybrid approach combines:
1. ARIMA: Captures temporal trends and seasonality
2. LightGBM: Captures spatial patterns and complex non-linear relationships
3. Ensemble: Weighted combination of both models
"""

import pandas as pd
import numpy as np
import warnings
from tqdm import tqdm
import time

# Time series models
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

# Machine learning
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration parameters for the hybrid model"""
    
    # ARIMA parameters
    ARIMA_ORDER = (1, 1, 0)  # (p, d, q)
    
    # LightGBM parameters
    LGBM_PARAMS = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 3,
        'verbose': -1,
        'num_boost_round': 1000,
        'early_stopping_rounds': 50
    }
    
    # Hybrid ensemble weights
    ARIMA_WEIGHT = 0.3  # Weight for ARIMA predictions
    LGBM_WEIGHT = 0.7   # Weight for LightGBM predictions
    
    # Feature engineering
    ROLLING_WINDOW = 3
    NUM_NEIGHBORS = 5  # For spatial features
    
    # Data paths
    DATA_PATHS = {
        'biomass_history': 'Biomass_History.csv',
        'distance_matrix': 'Distance_Matrix.csv'
    }


# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

class DataLoader:
    """Load and preprocess data"""
    
    def __init__(self, biomass_path, distance_path):
        self.biomass_df = pd.read_csv(biomass_path)
        self.distance_df = pd.read_csv(distance_path)
        
        # Drop unnamed column if exists
        if 'Unnamed: 0' in self.distance_df.columns:
            self.distance_df = self.distance_df.drop('Unnamed: 0', axis=1)
    
    def get_biomass_data(self):
        """Extract biomass time series data"""
        return self.biomass_df
    
    def get_distance_matrix(self):
        """Extract distance matrix"""
        return self.distance_df.values
    
    def get_year_columns(self):
        """Get columns representing years"""
        return [col for col in self.biomass_df.columns if col.isdigit()]


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

class FeatureEngineer:
    """Create features for LightGBM model"""
    
    def __init__(self, biomass_df, distance_matrix, config):
        self.biomass_df = biomass_df
        self.distance_matrix = distance_matrix
        self.config = config
        self.year_cols = [col for col in biomass_df.columns if col.isdigit()]
    
    def create_temporal_features(self, biomass_array):
        """
        Create temporal features from historical data
        
        Args:
            biomass_array: Array of shape (n_sites, n_years)
        
        Returns:
            Temporal features array
        """
        n_sites = biomass_array.shape[0]
        
        # Rolling statistics
        roll_mean = np.zeros(n_sites)
        roll_std = np.zeros(n_sites)
        
        for i in range(n_sites):
            ts = biomass_array[i, :]
            roll_mean[i] = np.mean(ts[-self.config.ROLLING_WINDOW:])
            roll_std[i] = np.std(ts[-self.config.ROLLING_WINDOW:])
        
        # Trend features
        trend = np.zeros(n_sites)
        for i in range(n_sites):
            ts = biomass_array[i, :]
            # Simple linear trend
            years = np.arange(len(ts))
            trend[i] = np.polyfit(years, ts, 1)[0]
        
        return roll_mean, roll_std, trend
    
    def create_spatial_features(self, biomass_array):
        """
        Create spatial features based on neighboring sites
        
        Args:
            biomass_array: Array of shape (n_sites, n_years)
        
        Returns:
            Spatial features
        """
        n_sites = biomass_array.shape[0]
        k = self.config.NUM_NEIGHBORS
        
        nn_mean = np.zeros(n_sites)
        nn_std = np.zeros(n_sites)
        
        for i in tqdm(range(n_sites), desc="Creating spatial features"):
            # Find k nearest neighbors based on distance
            distances = self.distance_matrix[i, :]
            # Exclude self (distance = 0)
            nearest_indices = np.argsort(distances)[1:k+1]
            
            # Get historical biomass of neighbors
            neighbor_biomass = biomass_array[nearest_indices, :]
            nn_mean[i] = np.mean(neighbor_biomass)
            nn_std[i] = np.std(neighbor_biomass)
        
        return nn_mean, nn_std
    
    def create_features(self, year_to_predict):
        """
        Create complete feature set for LightGBM
        
        Args:
            year_to_predict: Year to forecast
        
        Returns:
            Feature matrix X and target vector y
        """
        # Get biomass data up to the year before prediction
        year_cols = [col for col in self.year_cols if int(col) < year_to_predict]
        biomass_array = self.biomass_df[year_cols].values
        
        # Historical features (the time series itself)
        X_historical = biomass_array
        
        # Location features
        X_location = self.biomass_df[['Latitude', 'Longitude']].values
        
        # Temporal features
        roll_mean, roll_std, trend = self.create_temporal_features(biomass_array)
        X_temporal = np.column_stack([roll_mean, roll_std, trend])
        
        # Spatial features
        nn_mean, nn_std = self.create_spatial_features(biomass_array)
        X_spatial = np.column_stack([nn_mean, nn_std])
        
        # Combine all features
        X = np.hstack([
            X_historical,
            X_location,
            X_temporal,
            X_spatial
        ])
        
        # Target (if available)
        y = None
        if str(year_to_predict) in self.biomass_df.columns:
            y = self.biomass_df[str(year_to_predict)].values
        
        return X, y


# ============================================================================
# ARIMA MODEL
# ============================================================================

class ARIMAForecaster:
    """ARIMA-based forecasting for each site"""
    
    def __init__(self, config):
        self.config = config
        self.order = config.ARIMA_ORDER
    
    def forecast_site(self, time_series, steps=1):
        """
        Forecast for a single site using ARIMA
        
        Args:
            time_series: Historical biomass data for one site
            steps: Number of steps to forecast
        
        Returns:
            Forecasted value(s)
        """
        try:
            model = ARIMA(time_series, order=self.order)
            model_fit = model.fit()
            forecast = model_fit.forecast(steps=steps)
            return forecast[0] if steps == 1 else forecast
        except:
            # Fallback to simple mean if ARIMA fails
            return np.mean(time_series[-3:])
    
    def forecast_all_sites(self, biomass_array):
        """
        Forecast for all sites
        
        Args:
            biomass_array: Array of shape (n_sites, n_years)
        
        Returns:
            Array of forecasts for each site
        """
        n_sites = biomass_array.shape[0]
        forecasts = np.zeros(n_sites)
        
        for i in tqdm(range(n_sites), desc="ARIMA forecasting"):
            forecasts[i] = self.forecast_site(biomass_array[i, :])
        
        return forecasts


# ============================================================================
# LIGHTGBM MODEL
# ============================================================================

class LightGBMForecaster:
    """LightGBM-based forecasting"""
    
    def __init__(self, config):
        self.config = config
        self.model = None
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train LightGBM model
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
        """
        train_data = lgb.Dataset(X_train, label=y_train)
        
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            self.model = lgb.train(
                self.config.LGBM_PARAMS,
                train_data,
                valid_sets=[train_data, val_data],
                valid_names=['train', 'valid']
            )
        else:
            self.model = lgb.train(
                self.config.LGBM_PARAMS,
                train_data
            )
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Feature matrix
        
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        return self.model.predict(X)
    
    def get_feature_importance(self):
        """Get feature importance"""
        if self.model is None:
            return None
        
        return self.model.feature_importance(importance_type='gain')


# ============================================================================
# HYBRID MODEL
# ============================================================================

class HybridARIMA_LightGBM:
    """
    Hybrid model combining ARIMA and LightGBM
    
    Strategy:
    1. ARIMA captures temporal trends
    2. LightGBM captures spatial patterns and complex relationships
    3. Final prediction is weighted ensemble
    """
    
    def __init__(self, config):
        self.config = config
        self.arima_forecaster = ARIMAForecaster(config)
        self.lgbm_forecaster = LightGBMForecaster(config)
        self.feature_engineer = None
    
    def prepare_data(self, biomass_df, distance_matrix):
        """Prepare feature engineer"""
        self.feature_engineer = FeatureEngineer(
            biomass_df, distance_matrix, self.config
        )
    
    def train(self, year_to_train_on):
        """
        Train the hybrid model
        
        Args:
            year_to_train_on: Year to use as target for training
        """
        print(f"\n{'='*60}")
        print(f"Training Hybrid Model for {year_to_train_on}")
        print(f"{'='*60}\n")
        
        # Create features
        print("Creating features...")
        X, y = self.feature_engineer.create_features(year_to_train_on)
        
        # Split for validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train LightGBM
        print("\nTraining LightGBM...")
        self.lgbm_forecaster.train(X_train, y_train, X_val, y_val)
        
        print("\nTraining complete!")
    
    def predict(self, year_to_predict, biomass_df):
        """
        Make hybrid predictions
        
        Args:
            year_to_predict: Year to forecast
            biomass_df: Biomass dataframe
        
        Returns:
            Hybrid predictions
        """
        print(f"\n{'='*60}")
        print(f"Predicting for {year_to_predict}")
        print(f"{'='*60}\n")
        
        # Get historical data
        year_cols = [col for col in biomass_df.columns 
                     if col.isdigit() and int(col) < year_to_predict]
        biomass_array = biomass_df[year_cols].values
        
        # ARIMA predictions
        print("Generating ARIMA predictions...")
        arima_pred = self.arima_forecaster.forecast_all_sites(biomass_array)
        
        # Create features for LightGBM
        print("\nCreating features for LightGBM...")
        X, _ = self.feature_engineer.create_features(year_to_predict)
        
        # LightGBM predictions
        print("Generating LightGBM predictions...")
        lgbm_pred = self.lgbm_forecaster.predict(X)
        
        # Ensemble predictions
        print("\nCombining predictions...")
        hybrid_pred = (
            self.config.ARIMA_WEIGHT * arima_pred +
            self.config.LGBM_WEIGHT * lgbm_pred
        )
        
        # Ensure non-negative predictions
        hybrid_pred = np.maximum(hybrid_pred, 0)
        
        print(f"\nPrediction Statistics:")
        print(f"  ARIMA  - Mean: {arima_pred.mean():.2f}, Std: {arima_pred.std():.2f}")
        print(f"  LightGBM - Mean: {lgbm_pred.mean():.2f}, Std: {lgbm_pred.std():.2f}")
        print(f"  Hybrid - Mean: {hybrid_pred.mean():.2f}, Std: {hybrid_pred.std():.2f}")
        
        return hybrid_pred, arima_pred, lgbm_pred
    
    def evaluate(self, predictions, actual):
        """
        Evaluate predictions against actual values
        
        Args:
            predictions: Predicted values
            actual: Actual values
        
        Returns:
            Dictionary of metrics
        """
        # Remove any NaN or infinite values
        mask = np.isfinite(actual) & np.isfinite(predictions)
        actual_clean = actual[mask]
        pred_clean = predictions[mask]
        
        # Ensure non-negative
        pred_clean = np.maximum(pred_clean, 0)
        
        # Calculate metrics
        mae = mean_absolute_error(actual_clean, pred_clean)
        rmse = np.sqrt(mean_squared_error(actual_clean, pred_clean))
        
        # SMAPE (Symmetric Mean Absolute Percentage Error)
        denom = np.abs(actual_clean) + np.abs(pred_clean)
        smape = np.zeros_like(actual_clean, dtype=float)
        nz = denom != 0
        smape[nz] = 2.0 * np.abs(pred_clean[nz] - actual_clean[nz]) / denom[nz]
        smape_pct = smape.mean() * 100
        
        accuracy = max(0, 100 - smape_pct)
        
        # MAPE
        mape_mask = actual_clean != 0
        mape = np.mean(np.abs((actual_clean[mape_mask] - pred_clean[mape_mask]) 
                               / actual_clean[mape_mask])) * 100
        
        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'SMAPE': smape_pct,
            'Accuracy': accuracy
        }
        
        return metrics


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    
    print("\n" + "="*60)
    print("ARIMA + LightGBM Hybrid Model")
    print("Shell 2023 AI Hackathon - Agricultural Waste Challenge")
    print("="*60 + "\n")
    
    start_time = time.time()
    
    # Initialize configuration
    config = Config()
    
    # Load data
    print("Loading data...")
    data_loader = DataLoader(
        config.DATA_PATHS['biomass_history'],
        config.DATA_PATHS['distance_matrix']
    )
    
    biomass_df = data_loader.get_biomass_data()
    distance_matrix = data_loader.get_distance_matrix()
    
    print(f"  Sites: {len(biomass_df)}")
    print(f"  Years: {len(data_loader.get_year_columns())}")
    print(f"  Distance matrix shape: {distance_matrix.shape}")
    
    # Initialize hybrid model
    hybrid_model = HybridARIMA_LightGBM(config)
    hybrid_model.prepare_data(biomass_df, distance_matrix)
    
    # Train on 2017 data
    hybrid_model.train(2017)
    
    # Backtest on 2017
    print("\n" + "="*60)
    print("BACKTESTING ON 2017")
    print("="*60)
    
    pred_2017, arima_2017, lgbm_2017 = hybrid_model.predict(2017, biomass_df)
    actual_2017 = biomass_df['2017'].values
    
    # Evaluate
    metrics_hybrid = hybrid_model.evaluate(pred_2017, actual_2017)
    metrics_arima = hybrid_model.evaluate(arima_2017, actual_2017)
    metrics_lgbm = hybrid_model.evaluate(lgbm_2017, actual_2017)
    
    print("\n2017 Backtest Results:")
    print("\nARIMA Model:")
    for metric, value in metrics_arima.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nLightGBM Model:")
    for metric, value in metrics_lgbm.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nHybrid Model:")
    for metric, value in metrics_hybrid.items():
        print(f"  {metric}: {value:.4f}")
    
    # Forecast 2018 and 2019
    print("\n" + "="*60)
    print("FORECASTING 2018 and 2019")
    print("="*60)
    
    # Predict 2018
    pred_2018, _, _ = hybrid_model.predict(2018, biomass_df)
    biomass_df['2018'] = pred_2018
    
    # Predict 2019
    pred_2019, _, _ = hybrid_model.predict(2019, biomass_df)
    biomass_df['2019'] = pred_2019
    
    # Save results
    output_path = 'Biomass_Forecast_Hybrid.csv'
    biomass_df.to_csv(output_path, index=False)
    print(f"\nForecasts saved to: {output_path}")
    
    elapsed_time = time.time() - start_time
    print(f"\nTotal execution time: {elapsed_time/60:.2f} minutes")
    
    return biomass_df, hybrid_model


if __name__ == "__main__":
    results_df, model = main()
