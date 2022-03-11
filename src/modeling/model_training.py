"""
Model Training Module for Favorita Retail Forecasting Platform

This module provides comprehensive model training capabilities including
AutoML, custom models, ensemble methods, and hyperparameter optimization.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime, timedelta
from dataclasses import dataclass
import json
import pickle
from pathlib import Path

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, when, isnan, isnull

import mlflow
import mlflow.sklearn
import mlflow.pyfunc
from mlflow.models.signature import infer_signature

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline

import xgboost as xgb
import lightgbm as lgb

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

from databricks.feature_engineering import FeatureEngineeringClient
from databricks import automl

from ..utils.config_manager import get_config
from ..utils.logging_utils import get_logger, log_execution_time, log_operation


@dataclass
class ModelMetrics:
    """Container for model evaluation metrics"""
    rmse: float
    mae: float
    mape: float
    r2: float
    model_name: str
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'rmse': self.rmse,
            'mae': self.mae,
            'mape': self.mape,
            'r2': self.r2,
            'model_name': self.model_name,
            'timestamp': self.timestamp.isoformat()
        }


class BaseModel:
    """Base class for all models"""
    
    def __init__(self, name: str, **kwargs):
        self.name = name
        self.model = None
        self.is_fitted = False
        self.feature_names = None
        self.target_name = None
        self.config = get_config()
        self.logger = get_logger(__name__)
    
    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> 'BaseModel':
        """Fit the model"""
        raise NotImplementedError("Subclasses must implement fit method")
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Make predictions"""
        raise NotImplementedError("Subclasses must implement predict method")
    
    def evaluate(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> ModelMetrics:
        """Evaluate the model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        y_pred = self.predict(X)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        mape = np.mean(np.abs((y - y_pred) / (y + 1e-8))) * 100  # Add small constant to avoid division by zero
        r2 = r2_score(y, y_pred)
        
        return ModelMetrics(
            rmse=rmse,
            mae=mae,
            mape=mape,
            r2=r2,
            model_name=self.name
        )


class SklearnModel(BaseModel):
    """Wrapper for scikit-learn models"""
    
    def __init__(self, name: str, model_class, **model_params):
        super().__init__(name)
        self.model = model_class(**model_params)
        self.model_params = model_params
    
    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> 'SklearnModel':
        """Fit the sklearn model"""
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X = X.values
        
        if isinstance(y, pd.Series):
            self.target_name = y.name
            y = y.values
        
        self.model.fit(X, y)
        self.is_fitted = True
        
        return self
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Make predictions with sklearn model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        return self.model.predict(X)
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance if available"""
        if not self.is_fitted or not hasattr(self.model, 'feature_importances_'):
            return None
        
        if self.feature_names is None:
            return None
        
        return dict(zip(self.feature_names, self.model.feature_importances_))


class XGBoostModel(BaseModel):
    """XGBoost model wrapper"""
    
    def __init__(self, name: str = "xgboost", **xgb_params):
        super().__init__(name)
        self.xgb_params = xgb_params
        self.model = None
    
    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> 'XGBoostModel':
        """Fit XGBoost model"""
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
        
        if isinstance(y, pd.Series):
            self.target_name = y.name
        
        # Create DMatrix
        dtrain = xgb.DMatrix(X, label=y, feature_names=self.feature_names)
        
        # Train model
        self.model = xgb.train(
            params=self.xgb_params,
            dtrain=dtrain,
            num_boost_round=self.xgb_params.get('num_boost_round', 100),
            verbose_eval=False
        )
        
        self.is_fitted = True
        return self
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Make predictions with XGBoost model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        dtest = xgb.DMatrix(X, feature_names=self.feature_names)
        return self.model.predict(dtest)
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance from XGBoost model"""
        if not self.is_fitted:
            return None
        
        return self.model.get_score(importance_type='weight')


class ProphetModel(BaseModel):
    """Prophet time series model wrapper"""
    
    def __init__(self, name: str = "prophet", **prophet_params):
        super().__init__(name)
        self.prophet_params = prophet_params
        self.model = None
        
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is not available. Install with: pip install prophet")
    
    def fit(self, df: pd.DataFrame, date_col: str = "date", target_col: str = "sales") -> 'ProphetModel':
        """Fit Prophet model"""
        # Prepare data for Prophet (requires 'ds' and 'y' columns)
        prophet_df = df[[date_col, target_col]].copy()
        prophet_df.columns = ['ds', 'y']
        
        # Initialize and fit Prophet model
        self.model = Prophet(**self.prophet_params)
        self.model.fit(prophet_df)
        
        self.is_fitted = True
        return self
    
    def predict(self, df: pd.DataFrame, date_col: str = "date") -> np.ndarray:
        """Make predictions with Prophet model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Prepare future dataframe
        future_df = df[[date_col]].copy()
        future_df.columns = ['ds']
        
        # Make predictions
        forecast = self.model.predict(future_df)
        return forecast['yhat'].values


class EnsembleModel(BaseModel):
    """Ensemble model that combines multiple base models"""
    
    def __init__(self, name: str = "ensemble", models: List[BaseModel] = None, weights: List[float] = None):
        super().__init__(name)
        self.models = models or []
        self.weights = weights
        
        if self.weights is None and self.models:
            self.weights = [1.0 / len(self.models)] * len(self.models)
    
    def add_model(self, model: BaseModel, weight: float = 1.0):
        """Add a model to the ensemble"""
        self.models.append(model)
        
        if self.weights is None:
            self.weights = [weight]
        else:
            self.weights.append(weight)
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
    
    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> 'EnsembleModel':
        """Fit all models in the ensemble"""
        for model in self.models:
            if isinstance(model, ProphetModel):
                # Prophet needs special handling
                if isinstance(X, pd.DataFrame) and 'date' in X.columns:
                    prophet_df = X.copy()
                    prophet_df['sales'] = y
                    model.fit(prophet_df)
                else:
                    self.logger.warning(f"Skipping Prophet model - requires DataFrame with date column")
                    continue
            else:
                model.fit(X, y)
        
        self.is_fitted = True
        return self
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Make ensemble predictions"""
        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted before prediction")
        
        predictions = []
        
        for model, weight in zip(self.models, self.weights):
            try:
                if isinstance(model, ProphetModel):
                    if isinstance(X, pd.DataFrame) and 'date' in X.columns:
                        pred = model.predict(X)
                    else:
                        continue
                else:
                    pred = model.predict(X)
                
                predictions.append(pred * weight)
            except Exception as e:
                self.logger.warning(f"Model {model.name} failed to predict: {e}")
                continue
        
        if not predictions:
            raise ValueError("No models were able to make predictions")
        
        return np.sum(predictions, axis=0)


class ModelTrainer:
    """
    Main model training orchestrator that handles AutoML, custom models,
    hyperparameter tuning, and model evaluation.
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.config = get_config()
        self.logger = get_logger(__name__)
        self.fe_client = FeatureEngineeringClient()
        
        # Initialize MLflow
        mlflow.set_registry_uri("databricks-uc")
        
        # Model configurations
        self.model_config = self.config.get_model_config()
        
    @log_execution_time
    def run_automl(self, training_df: DataFrame, target_col: str = "sales",
                   timeout_minutes: Optional[int] = None) -> Dict[str, Any]:
        """
        Run Databricks AutoML for baseline model.
        
        Args:
            training_df: Training DataFrame
            target_col: Target column name
            timeout_minutes: Timeout for AutoML run
            
        Returns:
            Dictionary with AutoML results
        """
        with log_operation("automl_training", self.logger) as op_data:
            
            timeout = timeout_minutes or self.model_config.automl_timeout
            
            try:
                # Run AutoML
                automl_result = automl.regress(
                    dataset=training_df,
                    target_col=target_col,
                    primary_metric="rmse",
                    timeout_minutes=timeout,
                    max_trials=self.model_config.max_trials
                )
                
                # Extract results
                best_trial = automl_result.best_trial
                
                results = {
                    'experiment_id': automl_result.experiment.experiment_id,
                    'best_trial_run_id': best_trial.mlflow_run_id,
                    'best_trial_metrics': best_trial.metrics,
                    'model_uri': f"runs:/{best_trial.mlflow_run_id}/model",
                    'status': 'success'
                }
                
                op_data.update({
                    'best_rmse': best_trial.metrics.get('val_rmse', 'unknown'),
                    'trials_completed': len(automl_result.trials)
                })
                
                self.logger.info(f"AutoML completed successfully. Best RMSE: {best_trial.metrics.get('val_rmse', 'unknown')}")
                
                return results
                
            except Exception as e:
                self.logger.error(f"AutoML training failed: {e}")
                return {
                    'status': 'failed',
                    'error': str(e)
                }
    
    @log_execution_time
    def train_custom_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                           X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, BaseModel]:
        """
        Train custom models with hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            
        Returns:
            Dictionary of trained models
        """
        with log_operation("custom_model_training", self.logger) as op_data:
            
            trained_models = {}
            
            # Random Forest
            if self._is_model_enabled("random_forest"):
                rf_model = self._train_random_forest(X_train, y_train, X_val, y_val)
                trained_models['random_forest'] = rf_model
            
            # XGBoost
            if self._is_model_enabled("xgboost"):
                xgb_model = self._train_xgboost(X_train, y_train, X_val, y_val)
                trained_models['xgboost'] = xgb_model
            
            # LightGBM
            if self._is_model_enabled("lightgbm"):
                lgb_model = self._train_lightgbm(X_train, y_train, X_val, y_val)
                trained_models['lightgbm'] = lgb_model
            
            # Prophet (if time series data is available)
            if self._is_model_enabled("prophet") and PROPHET_AVAILABLE:
                if 'date' in X_train.columns:
                    prophet_model = self._train_prophet(X_train, y_train)
                    trained_models['prophet'] = prophet_model
            
            op_data['models_trained'] = len(trained_models)
            
            self.logger.info(f"Trained {len(trained_models)} custom models")
            return trained_models
    
    def _is_model_enabled(self, model_name: str) -> bool:
        """Check if a model is enabled in configuration"""
        config = self.config.load_config()
        models_config = config.get('models', {}).get('ensemble', {}).get('models', [])
        
        for model_config in models_config:
            if model_config.get('name') == model_name:
                return model_config.get('enabled', False)
        
        return False
    
    def _train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                            X_val: pd.DataFrame, y_val: pd.Series) -> SklearnModel:
        """Train Random Forest with hyperparameter tuning"""
        
        self.logger.info("Training Random Forest model")
        
        # Get hyperparameter grid
        config = self.config.load_config()
        rf_params = {}
        for model_config in config['models']['ensemble']['models']:
            if model_config['name'] == 'random_forest':
                rf_params = model_config.get('hyperparameters', {})
                break
        
        # Create parameter grid
        param_grid = {
            'n_estimators': rf_params.get('n_estimators', [100, 200]),
            'max_depth': rf_params.get('max_depth', [10, 20]),
            'min_samples_split': rf_params.get('min_samples_split', [2, 5])
        }
        
        # Hyperparameter tuning
        rf = RandomForestRegressor(random_state=42, n_jobs=-1)
        
        # Use TimeSeriesSplit for cross-validation
        tscv = TimeSeriesSplit(n_splits=3)
        
        grid_search = GridSearchCV(
            rf, param_grid, cv=tscv, scoring='neg_mean_squared_error',
            n_jobs=-1, verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        # Create model with best parameters
        best_rf = SklearnModel("random_forest", RandomForestRegressor, **grid_search.best_params_, random_state=42, n_jobs=-1)
        best_rf.fit(X_train, y_train)
        
        # Evaluate
        val_metrics = best_rf.evaluate(X_val, y_val)
        self.logger.info(f"Random Forest validation RMSE: {val_metrics.rmse:.4f}")
        
        return best_rf
    
    def _train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                      X_val: pd.DataFrame, y_val: pd.Series) -> XGBoostModel:
        """Train XGBoost with hyperparameter tuning"""
        
        self.logger.info("Training XGBoost model")
        
        # Get hyperparameter configuration
        config = self.config.load_config()
        xgb_params = {}
        for model_config in config['models']['ensemble']['models']:
            if model_config['name'] == 'xgboost':
                xgb_params = model_config.get('hyperparameters', {})
                break
        
        # Default XGBoost parameters
        best_params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'n_estimators': xgb_params.get('n_estimators', [200])[0],
            'learning_rate': xgb_params.get('learning_rate', [0.1])[0],
            'max_depth': xgb_params.get('max_depth', [6])[0],
            'random_state': 42
        }
        
        # Create and train model
        xgb_model = XGBoostModel("xgboost", **best_params)
        xgb_model.fit(X_train, y_train)
        
        # Evaluate
        val_metrics = xgb_model.evaluate(X_val, y_val)
        self.logger.info(f"XGBoost validation RMSE: {val_metrics.rmse:.4f}")
        
        return xgb_model
    
    def _train_lightgbm(self, X_train: pd.DataFrame, y_train: pd.Series,
                       X_val: pd.DataFrame, y_val: pd.Series) -> BaseModel:
        """Train LightGBM model"""
        
        self.logger.info("Training LightGBM model")
        
        # LightGBM parameters
        lgb_params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.1,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42
        }
        
        # Create datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Train model
        model = lgb.train(
            lgb_params,
            train_data,
            valid_sets=[val_data],
            num_boost_round=200,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
        )
        
        # Wrap in custom class
        class LightGBMModel(BaseModel):
            def __init__(self, model):
                super().__init__("lightgbm")
                self.model = model
                self.is_fitted = True
            
            def predict(self, X):
                return self.model.predict(X, num_iteration=self.model.best_iteration)
        
        lgb_model = LightGBMModel(model)
        
        # Evaluate
        val_metrics = lgb_model.evaluate(X_val, y_val)
        self.logger.info(f"LightGBM validation RMSE: {val_metrics.rmse:.4f}")
        
        return lgb_model
    
    def _train_prophet(self, X_train: pd.DataFrame, y_train: pd.Series) -> ProphetModel:
        """Train Prophet model"""
        
        self.logger.info("Training Prophet model")
        
        # Prepare data for Prophet
        prophet_df = X_train[['date']].copy()
        prophet_df['sales'] = y_train.values
        
        # Prophet parameters
        prophet_params = {
            'yearly_seasonality': True,
            'weekly_seasonality': True,
            'daily_seasonality': False,
            'seasonality_mode': 'multiplicative'
        }
        
        # Create and train model
        prophet_model = ProphetModel("prophet", **prophet_params)
        prophet_model.fit(prophet_df)
        
        self.logger.info("Prophet model trained successfully")
        
        return prophet_model
    
    @log_execution_time
    def create_ensemble(self, models: Dict[str, BaseModel], 
                       X_val: pd.DataFrame, y_val: pd.Series) -> EnsembleModel:
        """
        Create an ensemble model from trained models.
        
        Args:
            models: Dictionary of trained models
            X_val: Validation features for weight optimization
            y_val: Validation target for weight optimization
            
        Returns:
            Ensemble model
        """
        with log_operation("ensemble_creation", self.logger) as op_data:
            
            # Calculate weights based on validation performance
            model_scores = {}
            
            for name, model in models.items():
                try:
                    metrics = model.evaluate(X_val, y_val)
                    # Use inverse RMSE as weight (better models get higher weights)
                    model_scores[name] = 1.0 / (metrics.rmse + 1e-8)
                except Exception as e:
                    self.logger.warning(f"Could not evaluate model {name}: {e}")
                    model_scores[name] = 0.0
            
            # Normalize weights
            total_score = sum(model_scores.values())
            if total_score > 0:
                weights = [model_scores[name] / total_score for name in models.keys()]
            else:
                weights = [1.0 / len(models)] * len(models)
            
            # Create ensemble
            ensemble = EnsembleModel("ensemble", list(models.values()), weights)
            
            # Log ensemble composition
            for (name, model), weight in zip(models.items(), weights):
                self.logger.info(f"Ensemble component: {name} (weight: {weight:.3f})")
            
            op_data['ensemble_components'] = len(models)
            
            return ensemble
    
    @log_execution_time
    def evaluate_models(self, models: Dict[str, BaseModel], 
                       X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, ModelMetrics]:
        """
        Evaluate all models on test set.
        
        Args:
            models: Dictionary of models to evaluate
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary of model metrics
        """
        with log_operation("model_evaluation", self.logger) as op_data:
            
            results = {}
            
            for name, model in models.items():
                try:
                    metrics = model.evaluate(X_test, y_test)
                    results[name] = metrics
                    
                    self.logger.info(
                        f"{name} - RMSE: {metrics.rmse:.4f}, "
                        f"MAE: {metrics.mae:.4f}, "
                        f"MAPE: {metrics.mape:.2f}%, "
                        f"R²: {metrics.r2:.4f}"
                    )
                    
                except Exception as e:
                    self.logger.error(f"Failed to evaluate model {name}: {e}")
            
            op_data['models_evaluated'] = len(results)
            
            return results
    
    @log_execution_time
    def register_best_model(self, models: Dict[str, BaseModel], 
                           model_metrics: Dict[str, ModelMetrics],
                           model_name: str = "favorita_sales_forecasting") -> str:
        """
        Register the best performing model in MLflow Model Registry.
        
        Args:
            models: Dictionary of trained models
            model_metrics: Dictionary of model metrics
            model_name: Name for the registered model
            
        Returns:
            Model URI of the registered model
        """
        with log_operation("model_registration", self.logger) as op_data:
            
            # Find best model based on RMSE
            best_model_name = min(model_metrics.keys(), key=lambda k: model_metrics[k].rmse)
            best_model = models[best_model_name]
            best_metrics = model_metrics[best_model_name]
            
            self.logger.info(f"Registering best model: {best_model_name} (RMSE: {best_metrics.rmse:.4f})")
            
            # Start MLflow run
            with mlflow.start_run(run_name=f"best_model_{best_model_name}") as run:
                
                # Log metrics
                mlflow.log_metrics({
                    'rmse': best_metrics.rmse,
                    'mae': best_metrics.mae,
                    'mape': best_metrics.mape,
                    'r2': best_metrics.r2
                })
                
                # Log model parameters if available
                if hasattr(best_model, 'model_params'):
                    mlflow.log_params(best_model.model_params)
                
                # Create a custom MLflow model
                class FavoritaForecastingModel(mlflow.pyfunc.PythonModel):
                    def __init__(self, model):
                        self.model = model
                    
                    def predict(self, context, model_input):
                        return self.model.predict(model_input)
                
                # Log the model
                mlflow.pyfunc.log_model(
                    artifact_path="model",
                    python_model=FavoritaForecastingModel(best_model),
                    registered_model_name=model_name
                )
                
                model_uri = f"runs:/{run.info.run_id}/model"
                
                op_data.update({
                    'best_model': best_model_name,
                    'best_rmse': best_metrics.rmse,
                    'model_uri': model_uri
                })
                
                self.logger.info(f"Model registered successfully: {model_uri}")
                
                return model_uri
    
    def get_training_summary(self, model_metrics: Dict[str, ModelMetrics]) -> Dict[str, Any]:
        """Generate a training summary report"""
        
        if not model_metrics:
            return {'status': 'no_models', 'message': 'No models were trained'}
        
        # Find best model
        best_model = min(model_metrics.keys(), key=lambda k: model_metrics[k].rmse)
        best_metrics = model_metrics[best_model]
        
        # Calculate summary statistics
        rmse_values = [m.rmse for m in model_metrics.values()]
        mae_values = [m.mae for m in model_metrics.values()]
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'models_trained': len(model_metrics),
            'best_model': {
                'name': best_model,
                'metrics': best_metrics.to_dict()
            },
            'performance_summary': {
                'best_rmse': min(rmse_values),
                'worst_rmse': max(rmse_values),
                'avg_rmse': np.mean(rmse_values),
                'best_mae': min(mae_values),
                'worst_mae': max(mae_values),
                'avg_mae': np.mean(mae_values)
            },
            'model_rankings': [
                {
                    'rank': i + 1,
                    'model': name,
                    'rmse': metrics.rmse,
                    'mae': metrics.mae,
                    'mape': metrics.mape,
                    'r2': metrics.r2
                }
                for i, (name, metrics) in enumerate(
                    sorted(model_metrics.items(), key=lambda x: x[1].rmse)
                )
            ]
        }
        
        return summary