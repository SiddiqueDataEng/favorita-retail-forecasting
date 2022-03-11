# Databricks notebook source
# MAGIC %md
# MAGIC # Favorita Retail Forecasting Platform - Environment Setup
# MAGIC 
# MAGIC This notebook sets up the complete environment for the Favorita retail forecasting platform,
# MAGIC including database creation, volume setup, permissions, and initial configuration validation.
# MAGIC 
# MAGIC ## What this notebook does:
# MAGIC 1. Creates Unity Catalog database and volumes
# MAGIC 2. Sets up proper permissions
# MAGIC 3. Installs required packages
# MAGIC 4. Validates configuration
# MAGIC 5. Initializes logging and monitoring

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Install Required Packages

# COMMAND ----------

# MAGIC %pip install kaggle opendatasets prophet xgboost lightgbm optuna great-expectations pyyaml

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Import Required Libraries

# COMMAND ----------

import os
import sys
import yaml
from pathlib import Path
from datetime import datetime

# Add src directory to Python path
sys.path.append('/Workspace/favorita-retail-forecasting/src')

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, current_timestamp

# Import our custom modules
from utils.config_manager import ConfigManager, get_config
from utils.logging_utils import LoggerManager, get_logger

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Initialize Configuration and Logging

# COMMAND ----------

# Initialize configuration manager
config_manager = ConfigManager(
    config_path='/Workspace/favorita-retail-forecasting/config/environment.yaml',
    environment='prod'
)

# Setup logging
LoggerManager.setup_logging(config_manager)
logger = get_logger(__name__)

logger.info("Starting Favorita Retail Forecasting Platform setup")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Load and Validate Configuration

# COMMAND ----------

try:
    # Load configuration
    config = config_manager.load_config()
    
    print("✅ Configuration loaded successfully")
    print(f"Environment: {config['environment']['name']}")
    print(f"Version: {config['environment']['version']}")
    print(f"Catalog: {config['databricks']['catalog']}")
    print(f"Schema: {config['databricks']['schema']}")
    
    # Display key configuration sections
    print("\n📊 Key Configuration Sections:")
    for section in ['databricks', 'feature_engineering', 'models', 'monitoring']:
        if section in config:
            print(f"  ✅ {section}")
        else:
            print(f"  ❌ {section} - MISSING")
            
except Exception as e:
    print(f"❌ Configuration loading failed: {e}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Create Unity Catalog Database and Schema

# COMMAND ----------

# Get database configuration
db_config = config_manager.get_database_config()

print(f"Creating catalog: {db_config.catalog}")
print(f"Creating schema: {db_config.schema}")

try:
    # Create catalog
    spark.sql(f"CREATE CATALOG IF NOT EXISTS `{db_config.catalog}`")
    print(f"✅ Catalog '{db_config.catalog}' created/verified")
    
    # Use catalog
    spark.sql(f"USE CATALOG `{db_config.catalog}`")
    
    # Create schema
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{db_config.schema}`")
    print(f"✅ Schema '{db_config.schema}' created/verified")
    
    # Use schema
    spark.sql(f"USE SCHEMA `{db_config.schema}`")
    
    logger.info(f"Database setup completed: {db_config.catalog}.{db_config.schema}")
    
except Exception as e:
    print(f"❌ Database setup failed: {e}")
    logger.error(f"Database setup failed: {e}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Create Unity Catalog Volumes

# COMMAND ----------

print("Creating Unity Catalog volumes...")

volumes_created = []
volumes_failed = []

for volume_name, volume_path in db_config.volumes.items():
    try:
        # Extract volume name from path
        volume_name_only = volume_path.split('/')[-1]
        
        # Create volume
        spark.sql(f"""
            CREATE VOLUME IF NOT EXISTS `{db_config.catalog}`.`{db_config.schema}`.`{volume_name_only}`
        """)
        
        volumes_created.append(volume_name)
        print(f"✅ Volume '{volume_name}' created: {volume_path}")
        
    except Exception as e:
        volumes_failed.append((volume_name, str(e)))
        print(f"❌ Volume '{volume_name}' failed: {e}")

print(f"\n📊 Volume Creation Summary:")
print(f"  ✅ Created: {len(volumes_created)}")
print(f"  ❌ Failed: {len(volumes_failed)}")

if volumes_failed:
    logger.warning(f"Some volumes failed to create: {volumes_failed}")
else:
    logger.info("All volumes created successfully")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Set Up Permissions

# COMMAND ----------

print("Setting up permissions...")

try:
    # Grant permissions to account users (adjust as needed for your organization)
    permissions_sql = f"""
        GRANT CREATE, SELECT, MODIFY, USAGE 
        ON SCHEMA `{db_config.catalog}`.`{db_config.schema}` 
        TO `account users`
    """
    
    spark.sql(permissions_sql)
    print("✅ Schema permissions granted to account users")
    
    # Grant volume permissions
    for volume_name, volume_path in db_config.volumes.items():
        volume_name_only = volume_path.split('/')[-1]
        try:
            volume_permissions_sql = f"""
                GRANT READ_VOLUME, WRITE_VOLUME 
                ON VOLUME `{db_config.catalog}`.`{db_config.schema}`.`{volume_name_only}` 
                TO `account users`
            """
            spark.sql(volume_permissions_sql)
            print(f"✅ Volume permissions granted for '{volume_name}'")
        except Exception as e:
            print(f"⚠️  Volume permissions warning for '{volume_name}': {e}")
    
    logger.info("Permissions setup completed")
    
except Exception as e:
    print(f"⚠️  Permissions setup warning: {e}")
    logger.warning(f"Permissions setup had issues: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Validate Environment Setup

# COMMAND ----------

print("Validating environment setup...")

validation_results = {
    'catalog_access': False,
    'schema_access': False,
    'volume_access': {},
    'configuration_valid': False,
    'logging_working': False
}

# Test catalog and schema access
try:
    tables = spark.sql(f"SHOW TABLES IN `{db_config.catalog}`.`{db_config.schema}`").collect()
    validation_results['catalog_access'] = True
    validation_results['schema_access'] = True
    print(f"✅ Catalog and schema access verified ({len(tables)} tables found)")
except Exception as e:
    print(f"❌ Catalog/schema access failed: {e}")

# Test volume access
for volume_name, volume_path in db_config.volumes.items():
    try:
        # Try to list volume contents
        files = dbutils.fs.ls(volume_path)
        validation_results['volume_access'][volume_name] = True
        print(f"✅ Volume '{volume_name}' access verified")
    except Exception as e:
        validation_results['volume_access'][volume_name] = False
        print(f"❌ Volume '{volume_name}' access failed: {e}")

# Test configuration
try:
    test_table_name = config_manager.get_table_name("test_table")
    test_volume_path = config_manager.get_volume_path("raw_data")
    validation_results['configuration_valid'] = True
    print("✅ Configuration methods working")
except Exception as e:
    print(f"❌ Configuration validation failed: {e}")

# Test logging
try:
    logger.info("Testing logging functionality")
    validation_results['logging_working'] = True
    print("✅ Logging system working")
except Exception as e:
    print(f"❌ Logging validation failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Create Initial Monitoring Tables

# COMMAND ----------

print("Creating initial monitoring and metadata tables...")

try:
    # Create data quality results table
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS `{db_config.catalog}`.`{db_config.schema}`.data_quality_results (
            check_name STRING,
            table_name STRING,
            column_name STRING,
            severity STRING,
            status STRING,
            message STRING,
            metric_value DOUBLE,
            threshold DOUBLE,
            timestamp TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP()
        ) USING DELTA
        TBLPROPERTIES ('delta.autoOptimize.optimizeWrite' = 'true')
    """)
    print("✅ Data quality results table created")
    
    # Create model metrics table
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS `{db_config.catalog}`.`{db_config.schema}`.model_metrics (
            model_name STRING,
            model_version STRING,
            metric_name STRING,
            metric_value DOUBLE,
            dataset_type STRING,
            timestamp TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP()
        ) USING DELTA
        TBLPROPERTIES ('delta.autoOptimize.optimizeWrite' = 'true')
    """)
    print("✅ Model metrics table created")
    
    # Create feature metadata table
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS `{db_config.catalog}`.`{db_config.schema}`.feature_metadata (
            feature_name STRING,
            feature_type STRING,
            description STRING,
            source_table STRING,
            computation_logic STRING,
            tags ARRAY<STRING>,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP(),
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP()
        ) USING DELTA
        TBLPROPERTIES ('delta.autoOptimize.optimizeWrite' = 'true')
    """)
    print("✅ Feature metadata table created")
    
    logger.info("Monitoring tables created successfully")
    
except Exception as e:
    print(f"❌ Monitoring tables creation failed: {e}")
    logger.error(f"Monitoring tables creation failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Environment Setup Summary

# COMMAND ----------

print("=" * 60)
print("🎯 FAVORITA RETAIL FORECASTING PLATFORM SETUP SUMMARY")
print("=" * 60)

print(f"\n📅 Setup completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

print(f"\n🗄️  Database Configuration:")
print(f"   Catalog: {db_config.catalog}")
print(f"   Schema: {db_config.schema}")
print(f"   Full name: {db_config.catalog}.{db_config.schema}")

print(f"\n📁 Volumes Created:")
for volume_name, volume_path in db_config.volumes.items():
    status = "✅" if validation_results['volume_access'].get(volume_name, False) else "❌"
    print(f"   {status} {volume_name}: {volume_path}")

print(f"\n✅ Validation Results:")
print(f"   Catalog Access: {'✅' if validation_results['catalog_access'] else '❌'}")
print(f"   Schema Access: {'✅' if validation_results['schema_access'] else '❌'}")
print(f"   Configuration: {'✅' if validation_results['configuration_valid'] else '❌'}")
print(f"   Logging: {'✅' if validation_results['logging_working'] else '❌'}")

volume_success_count = sum(1 for v in validation_results['volume_access'].values() if v)
print(f"   Volume Access: {volume_success_count}/{len(db_config.volumes)} volumes accessible")

print(f"\n🚀 Next Steps:")
print("   1. Run notebook 01_data_ingestion to download and load data")
print("   2. Run notebook 02_data_quality to validate data quality")
print("   3. Run notebook 03_feature_engineering to create features")
print("   4. Run notebook 04_model_training to train models")

# Check if setup was successful
all_critical_checks = [
    validation_results['catalog_access'],
    validation_results['schema_access'],
    validation_results['configuration_valid'],
    validation_results['logging_working']
]

if all(all_critical_checks) and volume_success_count > 0:
    print(f"\n🎉 SETUP COMPLETED SUCCESSFULLY!")
    print("   The Favorita Retail Forecasting Platform is ready to use.")
    logger.info("Environment setup completed successfully")
else:
    print(f"\n⚠️  SETUP COMPLETED WITH WARNINGS")
    print("   Some components may not work correctly. Please review the errors above.")
    logger.warning("Environment setup completed with warnings")

print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Save Setup Information

# COMMAND ----------

# Create setup information for future reference
setup_info = {
    'setup_timestamp': datetime.now().isoformat(),
    'environment': config['environment']['name'],
    'version': config['environment']['version'],
    'catalog': db_config.catalog,
    'schema': db_config.schema,
    'volumes': db_config.volumes,
    'validation_results': validation_results,
    'setup_successful': all(all_critical_checks) and volume_success_count > 0
}

# Save to a volume for future reference
try:
    setup_info_path = f"{db_config.volumes['artifacts']}/setup_info.json"
    
    # Convert to JSON and save
    import json
    with open(setup_info_path.replace('/Volumes/', '/dbfs/Volumes/'), 'w') as f:
        json.dump(setup_info, f, indent=2, default=str)
    
    print(f"✅ Setup information saved to: {setup_info_path}")
    logger.info(f"Setup information saved to: {setup_info_path}")
    
except Exception as e:
    print(f"⚠️  Could not save setup information: {e}")
    logger.warning(f"Could not save setup information: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Setup Complete!
# MAGIC 
# MAGIC The Favorita Retail Forecasting Platform environment has been set up. 
# MAGIC 
# MAGIC **What was created:**
# MAGIC - Unity Catalog database and schema
# MAGIC - Data volumes for raw data, processed data, models, and artifacts
# MAGIC - Monitoring and metadata tables
# MAGIC - Proper permissions and access controls
# MAGIC - Logging and configuration systems
# MAGIC 
# MAGIC **Next steps:**
# MAGIC 1. **Data Ingestion**: Run `01_data_ingestion` to download and load the Favorita dataset
# MAGIC 2. **Data Quality**: Run `02_data_quality` to validate data integrity
# MAGIC 3. **Feature Engineering**: Run `03_feature_engineering` to create ML features
# MAGIC 4. **Model Training**: Run `04_model_training` to train forecasting models
# MAGIC 5. **Model Deployment**: Run `05_model_deployment` to deploy the best model
# MAGIC 
# MAGIC The platform is now ready for production-scale retail sales forecasting! 🚀