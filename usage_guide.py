"""
Quick Start Guide: ARIMA + LightGBM Hybrid Model
=================================================

This guide shows you how to use the hybrid model for the Shell 2023 Hackathon.

INSTALLATION
------------
pip install pandas numpy statsmodels lightgbm scikit-learn tqdm


BASIC USAGE
-----------
"""

# Example 1: Simple Usage
# -----------------------

from arima_lightgbm_hybrid import *

# Initialize and run
config = Config()
data_loader = DataLoader('Biomass_History.csv', 'Distance_Matrix.csv')

biomass_df = data_loader.get_biomass_data()
distance_matrix = data_loader.get_distance_matrix()

# Create and train hybrid model
hybrid_model = HybridARIMA_LightGBM(config)
hybrid_model.prepare_data(biomass_df, distance_matrix)
hybrid_model.train(2017)

# Forecast 2018
predictions_2018, _, _ = hybrid_model.predict(2018, biomass_df)


# Example 2: Custom Configuration
# --------------------------------

class CustomConfig(Config):
    # Try different ARIMA orders
    ARIMA_ORDER = (2, 1, 1)  # More complex ARIMA
    
    # Adjust ensemble weights
    ARIMA_WEIGHT = 0.4  # Give more weight to ARIMA
    LGBM_WEIGHT = 0.6
    
    # LightGBM parameters
    LGBM_PARAMS = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.03,  # Slower learning
        'num_leaves': 50,  # More complex trees
        'feature_fraction': 0.9,
        'bagging_fraction': 0.85,
        'bagging_freq': 5,
        'verbose': -1,
        'num_boost_round': 1500,
        'early_stopping_rounds': 100
    }

# Use custom config
custom_config = CustomConfig()
custom_model = HybridARIMA_LightGBM(custom_config)


# Example 3: Advanced - Try Different Weights
# --------------------------------------------

def find_best_weights(biomass_df, distance_matrix, year_to_test=2017):
    """
    Test different ensemble weights to find the best combination
    """
    best_accuracy = 0
    best_weights = None
    results = []
    
    # Try different weight combinations
    for arima_weight in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        lgbm_weight = 1 - arima_weight
        
        # Create config with these weights
        config = Config()
        config.ARIMA_WEIGHT = arima_weight
        config.LGBM_WEIGHT = lgbm_weight
        
        # Train model
        model = HybridARIMA_LightGBM(config)
        model.prepare_data(biomass_df, distance_matrix)
        model.train(year_to_test)
        
        # Predict and evaluate
        pred, _, _ = model.predict(year_to_test, biomass_df)
        actual = biomass_df[str(year_to_test)].values
        
        metrics = model.evaluate(pred, actual)
        accuracy = metrics['Accuracy']
        
        results.append({
            'arima_weight': arima_weight,
            'lgbm_weight': lgbm_weight,
            'accuracy': accuracy,
            'rmse': metrics['RMSE']
        })
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_weights = (arima_weight, lgbm_weight)
        
        print(f"Weights ({arima_weight:.1f}, {lgbm_weight:.1f}): "
              f"Accuracy = {accuracy:.2f}%")
    
    print(f"\nBest weights: ARIMA={best_weights[0]:.1f}, "
          f"LightGBM={best_weights[1]:.1f}")
    print(f"Best accuracy: {best_accuracy:.2f}%")
    
    return results, best_weights


# Example 4: Feature Importance Analysis
# ---------------------------------------

def analyze_feature_importance(model):
    """Analyze which features are most important in LightGBM"""
    importance = model.lgbm_forecaster.get_feature_importance()
    
    # Create feature names
    feature_names = (
        [f'Year_{i}' for i in range(8)] +  # Historical years
        ['Latitude', 'Longitude'] +
        ['Rolling_Mean', 'Rolling_Std', 'Trend'] +
        ['Neighbor_Mean', 'Neighbor_Std']
    )
    
    # Sort by importance
    importance_df = pd.DataFrame({
        'Feature': feature_names[:len(importance)],
        'Importance': importance
    }).sort_values('Importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10))
    
    return importance_df


# Example 5: Cross-Validation
# ----------------------------

def cross_validate(biomass_df, distance_matrix, test_years=[2016, 2017]):
    """
    Perform cross-validation across multiple years
    """
    results = {}
    
    for test_year in test_years:
        print(f"\n{'='*50}")
        print(f"Testing on {test_year}")
        print('='*50)
        
        config = Config()
        model = HybridARIMA_LightGBM(config)
        model.prepare_data(biomass_df, distance_matrix)
        
        # Train on previous year
        model.train(test_year)
        
        # Predict
        pred, arima_pred, lgbm_pred = model.predict(test_year, biomass_df)
        actual = biomass_df[str(test_year)].values
        
        # Evaluate all three
        metrics = {
            'Hybrid': model.evaluate(pred, actual),
            'ARIMA': model.evaluate(arima_pred, actual),
            'LightGBM': model.evaluate(lgbm_pred, actual)
        }
        
        results[test_year] = metrics
        
        # Print results
        for model_name, model_metrics in metrics.items():
            print(f"\n{model_name}:")
            print(f"  Accuracy: {model_metrics['Accuracy']:.2f}%")
            print(f"  RMSE: {model_metrics['RMSE']:.2f}")
    
    return results


# TROUBLESHOOTING
# ---------------

"""
Common Issues and Solutions:

1. Memory Error
   - Reduce NUM_NEIGHBORS in config
   - Use fewer features
   - Process data in batches

2. ARIMA Convergence Issues
   - Try simpler ARIMA order like (1,1,0)
   - Check for data quality issues
   - Handle missing values

3. Poor Performance
   - Tune hyperparameters
   - Try different weight combinations
   - Add more features
   - Check for data leakage

4. Negative Predictions
   - Already handled with np.maximum(pred, 0)
   - Check if input data has negatives

5. Long Training Time
   - Reduce num_boost_round in LightGBM
   - Reduce NUM_NEIGHBORS
   - Use parallel processing
"""


# PERFORMANCE OPTIMIZATION TIPS
# ------------------------------

"""
1. Parallel Processing:
   - Use joblib or multiprocessing for ARIMA
   - Example:
     from joblib import Parallel, delayed
     forecasts = Parallel(n_jobs=-1)(
         delayed(forecast_site)(ts) for ts in time_series
     )

2. Caching:
   - Save trained models using pickle
   - Cache feature engineering results
   
3. GPU Acceleration:
   - LightGBM supports GPU: set device='gpu' in params
   
4. Incremental Learning:
   - Update model with new data instead of retraining

5. Feature Selection:
   - Remove low-importance features
   - Use PCA for dimensionality reduction
"""


# ADVANCED: HYPERPARAMETER TUNING
# --------------------------------

def hyperparameter_tuning(biomass_df, distance_matrix):
    """
    Use Optuna for hyperparameter tuning
    
    Install: pip install optuna
    """
    import optuna
    
    def objective(trial):
        # Suggest hyperparameters
        config = Config()
        config.LGBM_PARAMS['learning_rate'] = trial.suggest_float('lr', 0.01, 0.1)
        config.LGBM_PARAMS['num_leaves'] = trial.suggest_int('num_leaves', 20, 60)
        config.LGBM_PARAMS['feature_fraction'] = trial.suggest_float('feat_frac', 0.6, 0.95)
        config.ARIMA_WEIGHT = trial.suggest_float('arima_weight', 0.1, 0.7)
        config.LGBM_WEIGHT = 1 - config.ARIMA_WEIGHT
        
        # Train and evaluate
        model = HybridARIMA_LightGBM(config)
        model.prepare_data(biomass_df, distance_matrix)
        model.train(2017)
        
        pred, _, _ = model.predict(2017, biomass_df)
        actual = biomass_df['2017'].values
        
        metrics = model.evaluate(pred, actual)
        
        return -metrics['RMSE']  # Minimize RMSE
    
    # Run optimization
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50)
    
    print(f"Best parameters: {study.best_params}")
    print(f"Best RMSE: {-study.best_value:.2f}")
    
    return study.best_params


# Quick Comparison Function
# --------------------------

def quick_comparison(biomass_df, distance_matrix, year=2017):
    """
    Quickly compare ARIMA, LightGBM, and Hybrid
    """
    import matplotlib.pyplot as plt
    
    config = Config()
    model = HybridARIMA_LightGBM(config)
    model.prepare_data(biomass_df, distance_matrix)
    model.train(year)
    
    hybrid_pred, arima_pred, lgbm_pred = model.predict(year, biomass_df)
    actual = biomass_df[str(year)].values
    
    # Create comparison plot
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.scatter(actual, arima_pred, alpha=0.5)
    plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'ARIMA\nAccuracy: {model.evaluate(arima_pred, actual)["Accuracy"]:.2f}%')
    
    plt.subplot(1, 3, 2)
    plt.scatter(actual, lgbm_pred, alpha=0.5)
    plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'LightGBM\nAccuracy: {model.evaluate(lgbm_pred, actual)["Accuracy"]:.2f}%')
    
    plt.subplot(1, 3, 3)
    plt.scatter(actual, hybrid_pred, alpha=0.5)
    plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'Hybrid\nAccuracy: {model.evaluate(hybrid_pred, actual)["Accuracy"]:.2f}%')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("Comparison plot saved as 'model_comparison.png'")


if __name__ == "__main__":
    print("This is a guide file. Import and use the functions as needed.")
    print("\nExample:")
    print("  from usage_guide import quick_comparison")
    print("  quick_comparison(biomass_df, distance_matrix)")
