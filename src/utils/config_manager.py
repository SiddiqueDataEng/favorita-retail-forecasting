"""
Configuration Management Utilities for Favorita Retail Forecasting Platform

This module provides centralized configuration management with environment-specific
settings, secret handling, and validation.
"""

import os
import yaml
import logging
from typing import Dict, Any, Optional, Union
from pathlib import Path
from dataclasses import dataclass
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import SecurableType


@dataclass
class DatabaseConfig:
    """Database configuration settings"""
    catalog: str
    schema: str
    volumes: Dict[str, str]


@dataclass
class ModelConfig:
    """Model configuration settings"""
    automl_timeout: int
    max_trials: int
    primary_metric: str
    validation_method: str
    n_splits: int


@dataclass
class MonitoringConfig:
    """Monitoring configuration settings"""
    data_quality_enabled: bool
    model_performance_enabled: bool
    alert_thresholds: Dict[str, float]


class ConfigManager:
    """
    Centralized configuration management for the Favorita forecasting platform.
    
    Handles loading configuration from YAML files, environment variables,
    and Databricks secrets with proper validation and type conversion.
    """
    
    def __init__(self, config_path: Optional[str] = None, environment: str = "prod"):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to the configuration file
            environment: Environment name (dev, staging, prod)
        """
        self.environment = environment
        self.config_path = config_path or self._get_default_config_path()
        self.logger = self._setup_logging()
        self._config = None
        self._secrets_cache = {}
        
        # Initialize Databricks client
        try:
            self.workspace_client = WorkspaceClient()
        except Exception as e:
            self.logger.warning(f"Could not initialize Databricks client: {e}")
            self.workspace_client = None
    
    def _get_default_config_path(self) -> str:
        """Get the default configuration file path"""
        current_dir = Path(__file__).parent.parent.parent
        return str(current_dir / "config" / "environment.yaml")
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for the configuration manager"""
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file with environment variable substitution.
        
        Returns:
            Dictionary containing the full configuration
        """
        if self._config is not None:
            return self._config
            
        try:
            with open(self.config_path, 'r') as file:
                config_content = file.read()
                
            # Substitute environment variables
            config_content = self._substitute_env_vars(config_content)
            
            # Parse YAML
            self._config = yaml.safe_load(config_content)
            
            # Validate configuration
            self._validate_config(self._config)
            
            self.logger.info(f"Configuration loaded successfully from {self.config_path}")
            return self._config
            
        except FileNotFoundError:
            self.logger.error(f"Configuration file not found: {self.config_path}")
            raise
        except yaml.YAMLError as e:
            self.logger.error(f"Error parsing YAML configuration: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Unexpected error loading configuration: {e}")
            raise
    
    def _substitute_env_vars(self, content: str) -> str:
        """
        Substitute environment variables in configuration content.
        
        Args:
            content: Raw configuration content
            
        Returns:
            Configuration content with environment variables substituted
        """
        import re
        
        def replace_env_var(match):
            var_name = match.group(1)
            default_value = match.group(2) if match.group(2) else ""
            return os.getenv(var_name, default_value)
        
        # Pattern to match ${VAR_NAME} or ${VAR_NAME:default_value}
        pattern = r'\$\{([^}:]+)(?::([^}]*))?\}'
        return re.sub(pattern, replace_env_var, content)
    
    def _validate_config(self, config: Dict[str, Any]) -> None:
        """
        Validate the loaded configuration.
        
        Args:
            config: Configuration dictionary to validate
        """
        required_sections = [
            'environment', 'databricks', 'data_sources', 
            'feature_engineering', 'models', 'inference', 'monitoring'
        ]
        
        for section in required_sections:
            if section not in config:
                raise ValueError(f"Required configuration section '{section}' is missing")
        
        # Validate specific settings
        if not config['environment'].get('name'):
            raise ValueError("Environment name is required")
            
        if not config['databricks'].get('catalog'):
            raise ValueError("Databricks catalog is required")
            
        self.logger.info("Configuration validation passed")
    
    def get_database_config(self) -> DatabaseConfig:
        """Get database configuration settings"""
        config = self.load_config()
        db_config = config['databricks']
        
        return DatabaseConfig(
            catalog=db_config['catalog'],
            schema=db_config['schema'],
            volumes=db_config['volumes']
        )
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration settings"""
        config = self.load_config()
        model_config = config['models']
        
        return ModelConfig(
            automl_timeout=model_config['automl']['timeout_minutes'],
            max_trials=model_config['automl']['max_trials'],
            primary_metric=model_config['automl']['primary_metric'],
            validation_method=model_config['validation']['method'],
            n_splits=model_config['validation']['n_splits']
        )
    
    def get_monitoring_config(self) -> MonitoringConfig:
        """Get monitoring configuration settings"""
        config = self.load_config()
        monitoring_config = config['monitoring']
        
        return MonitoringConfig(
            data_quality_enabled=monitoring_config['data_quality']['enabled'],
            model_performance_enabled=monitoring_config['model_performance']['enabled'],
            alert_thresholds=monitoring_config['data_quality']['alert_thresholds']
        )
    
    def get_secret(self, key: str, scope: Optional[str] = None) -> str:
        """
        Retrieve a secret from Databricks secrets or environment variables.
        
        Args:
            key: Secret key name
            scope: Databricks secret scope (optional)
            
        Returns:
            Secret value
        """
        # Check cache first
        cache_key = f"{scope}:{key}" if scope else key
        if cache_key in self._secrets_cache:
            return self._secrets_cache[cache_key]
        
        # Try Databricks secrets first
        if self.workspace_client and scope:
            try:
                secret_value = self.workspace_client.secrets.get_secret(scope, key).value
                self._secrets_cache[cache_key] = secret_value
                return secret_value
            except Exception as e:
                self.logger.warning(f"Could not retrieve secret {key} from scope {scope}: {e}")
        
        # Fall back to environment variables
        env_key = key.upper().replace('-', '_')
        secret_value = os.getenv(env_key)
        
        if secret_value is None:
            raise ValueError(f"Secret '{key}' not found in Databricks secrets or environment variables")
        
        self._secrets_cache[cache_key] = secret_value
        return secret_value
    
    def get_kaggle_credentials(self) -> tuple[str, str]:
        """Get Kaggle API credentials"""
        config = self.load_config()
        scope = config['security']['secrets']['scope']
        
        username = self.get_secret('kaggle-username', scope)
        key = self.get_secret('kaggle-key', scope)
        
        return username, key
    
    def get_volume_path(self, volume_name: str) -> str:
        """
        Get the full path for a Unity Catalog volume.
        
        Args:
            volume_name: Name of the volume (e.g., 'raw_data', 'models')
            
        Returns:
            Full volume path
        """
        config = self.load_config()
        volumes = config['databricks']['volumes']
        
        if volume_name not in volumes:
            raise ValueError(f"Volume '{volume_name}' not found in configuration")
        
        return volumes[volume_name]
    
    def get_table_name(self, table_name: str) -> str:
        """
        Get the fully qualified table name.
        
        Args:
            table_name: Base table name
            
        Returns:
            Fully qualified table name (catalog.schema.table)
        """
        db_config = self.get_database_config()
        return f"{db_config.catalog}.{db_config.schema}.{table_name}"
    
    def get_feature_config(self, feature_type: str) -> Dict[str, Any]:
        """
        Get feature engineering configuration for a specific feature type.
        
        Args:
            feature_type: Type of feature (e.g., 'time_features', 'holidays')
            
        Returns:
            Feature configuration dictionary
        """
        config = self.load_config()
        feature_config = config['feature_engineering']
        
        if feature_type not in feature_config:
            raise ValueError(f"Feature type '{feature_type}' not found in configuration")
        
        return feature_config[feature_type]
    
    def is_development_mode(self) -> bool:
        """Check if running in development mode"""
        config = self.load_config()
        return config.get('development', {}).get('debug', False)
    
    def get_sample_data_percentage(self) -> int:
        """Get the percentage of data to use for sampling"""
        config = self.load_config()
        return config.get('development', {}).get('sample_data_pct', 100)
    
    def update_config(self, updates: Dict[str, Any]) -> None:
        """
        Update configuration values dynamically.
        
        Args:
            updates: Dictionary of configuration updates
        """
        if self._config is None:
            self.load_config()
        
        def deep_update(base_dict, update_dict):
            for key, value in update_dict.items():
                if isinstance(value, dict) and key in base_dict:
                    deep_update(base_dict[key], value)
                else:
                    base_dict[key] = value
        
        deep_update(self._config, updates)
        self.logger.info("Configuration updated dynamically")
    
    def export_config(self, output_path: str) -> None:
        """
        Export current configuration to a file.
        
        Args:
            output_path: Path to save the configuration
        """
        config = self.load_config()
        
        with open(output_path, 'w') as file:
            yaml.dump(config, file, default_flow_style=False, indent=2)
        
        self.logger.info(f"Configuration exported to {output_path}")


# Global configuration manager instance
config_manager = ConfigManager()


def get_config() -> ConfigManager:
    """Get the global configuration manager instance"""
    return config_manager


# Convenience functions for common configuration access
def get_table_name(table_name: str) -> str:
    """Get fully qualified table name"""
    return config_manager.get_table_name(table_name)


def get_volume_path(volume_name: str) -> str:
    """Get volume path"""
    return config_manager.get_volume_path(volume_name)


def get_secret(key: str, scope: Optional[str] = None) -> str:
    """Get secret value"""
    return config_manager.get_secret(key, scope)