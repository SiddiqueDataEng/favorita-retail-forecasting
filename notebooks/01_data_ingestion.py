# Databricks notebook source
# MAGIC %md
# MAGIC # Favorita Retail Forecasting - Data Ingestion Pipeline
# MAGIC 
# MAGIC This notebook implements the complete data ingestion pipeline for the Favorita retail forecasting platform.
# MAGIC It downloads data from Kaggle, validates file integrity, and loads everything into Delta tables with proper
# MAGIC data quality checks and monitoring.
# MAGIC 
# MAGIC ## Pipeline Steps:
# MAGIC 1. Download Kaggle competition data
# MAGIC 2. Validate downloaded files
# MAGIC 3. Load CSV files into Delta tables
# MAGIC 4. Run initial data quality checks
# MAGIC 5. Generate ingestion summary report

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup and Imports

# COMMAND ----------

import sys
import os
from datetime import datetime, timedelta
import pandas as pd

# Add src directory to Python path
sys.path.append('/Workspace/favorita-retail-forecasting/src')

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, sum as spark_sum, avg, max as spark_max, min as spark_min

# Import our custom modules
from utils.config_manager import get_config
from utils.logging_utils import get_logger, log_operation
from data_engineering.data_ingestion import DataIngestionPipeline
from data_engineering.data_quality import DataQualityValidator

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Initialize Configuration and Logging

# COMMAND ----------

# Initialize configuration and logging
config = get_config()
logger = get_logger(__name__)

logger.info("Starting Favorita data ingestion pipeline")

# Get database configuration
db_config = config.get_database_config()
print(f"Target database: {db_config.catalog}.{db_config.schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Initialize Data Ingestion Pipeline

# COMMAND ----------

# Initialize the data ingestion pipeline
ingestion_pipeline = DataIngestionPipeline(spark)

print("✅ Data ingestion pipeline initialized")
print(f"📁 Raw data will be stored in: {config.get_volume_path('raw_data')}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set Up Kaggle Credentials
# MAGIC 
# MAGIC **Note**: Make sure you have set up your Kaggle credentials in Databricks secrets.
# MAGIC The secrets should be stored in the scope defined in your configuration.

# COMMAND ----------

try:
    # Test Kaggle credentials
    username, api_key = config.get_kaggle_credentials()
    print("✅ Kaggle credentials loaded successfully")
    print(f"Username: {username[:3]}***")  # Show only first 3 characters for security
    
except Exception as e:
    print(f"❌ Failed to load Kaggle credentials: {e}")
    print("\n🔧 To fix this:")
    print("1. Go to Databricks Secrets in your workspace")
    print("2. Create a secret scope (e.g., 'favorita-forecasting')")
    print("3. Add secrets: 'kaggle-username' and 'kaggle-key'")
    print("4. Update the configuration file with the correct scope name")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Download Kaggle Competition Data

# COMMAND ----------

print("🔄 Starting Kaggle data download...")
print("This may take several minutes depending on your internet connection.")

try:
    with log_operation("kaggle_data_download", logger) as op_data:
        
        # Run the data download (set force_refresh=True to re-download)
        force_refresh = dbutils.widgets.get("force_refresh") if "force_refresh" in [w.name for w in dbutils.widgets.getAll()] else "false"
        force_refresh = force_refresh.lower() == "true"
        
        print(f"Force refresh: {force_refresh}")
        
        # Download the data
        data_path = ingestion_pipeline.kaggle_ingestion.download_competition_data(
            "store-sales-time-series-forecasting",
            force_refresh=force_refresh
        )
        
        print(f"✅ Data downloaded successfully to: {data_path}")
        
        # List downloaded files
        files = dbutils.fs.ls(data_path)
        print(f"\n📁 Downloaded files ({len(files)} total):")
        for file_info in files:
            if file_info.name.endswith('.csv'):
                size_mb = file_info.size / (1024 * 1024)
                print(f"   📄 {file_info.name} ({size_mb:.2f} MB)")
        
        op_data['download_path'] = data_path
        op_data['files_downloaded'] = len(files)

except Exception as e:
    print(f"❌ Data download failed: {e}")
    logger.error(f"Data download failed: {e}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Validate Downloaded Files

# COMMAND ----------

print("🔍 Validating downloaded files...")

# Expected files from the Kaggle competition
expected_files = [
    'train.csv',
    'test.csv', 
    'stores.csv',
    'oil.csv',
    'holidays_events.csv',
    'transactions.csv'
]

try:
    validation_success = ingestion_pipeline.kaggle_ingestion.validate_competition_files(
        data_path, expected_files
    )
    
    if validation_success:
        print("✅ All expected files are present")
        
        # Show file details
        print("\n📊 File Details:")
        for file_name in expected_files:
            file_path = f"{data_path}/{file_name}"
            try:
                # Read first few rows to get basic info
                sample_df = spark.read.csv(file_path, header=True, inferSchema=True)
                row_count = sample_df.count()
                col_count = len(sample_df.columns)
                print(f"   📄 {file_name}: {row_count:,} rows, {col_count} columns")
            except Exception as e:
                print(f"   ❌ {file_name}: Could not read file - {e}")
    else:
        print("❌ File validation failed - some expected files are missing")
        raise ValueError("File validation failed")
        
except Exception as e:
    print(f"❌ File validation error: {e}")
    logger.error(f"File validation error: {e}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Load Data into Delta Tables

# COMMAND ----------

print("🔄 Loading CSV files into Delta tables...")
print("This process will create Delta tables with proper schemas and metadata.")

try:
    with log_operation("csv_to_delta_loading", logger) as op_data:
        
        # Load all competition files into Delta tables
        loaded_tables = ingestion_pipeline.data_loader.load_all_competition_files(data_path)
        
        print(f"✅ Successfully loaded {len(loaded_tables)} tables")
        
        # Display table information
        print("\n📊 Loaded Tables Summary:")
        total_rows = 0
        
        for table_name, df in loaded_tables.items():
            row_count = df.count()
            col_count = len(df.columns)
            total_rows += row_count
            
            print(f"   📋 {table_name}:")
            print(f"      Rows: {row_count:,}")
            print(f"      Columns: {col_count}")
            print(f"      Full name: {config.get_table_name(table_name)}")
        
        print(f"\n📈 Total rows loaded: {total_rows:,}")
        
        op_data.update({
            'tables_loaded': len(loaded_tables),
            'total_rows': total_rows
        })

except Exception as e:
    print(f"❌ Data loading failed: {e}")
    logger.error(f"Data loading failed: {e}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Run Initial Data Quality Checks

# COMMAND ----------

print("🔍 Running initial data quality validation...")

try:
    # Initialize data quality validator
    dq_validator = DataQualityValidator(spark)
    
    with log_operation("initial_data_quality_check", logger) as op_data:
        
        # Run validation on all loaded tables
        validation_results = dq_validator.validate_all_tables()
        
        # Generate quality report
        quality_report = dq_validator.generate_quality_report(validation_results)
        
        # Display summary
        summary = quality_report['summary']
        print(f"✅ Data quality validation completed")
        print(f"\n📊 Quality Check Summary:")
        print(f"   Tables validated: {summary['tables_validated']}")
        print(f"   Total checks: {summary['total_checks']}")
        print(f"   ✅ Passed: {summary['passed']}")
        print(f"   ⚠️  Warnings: {summary['warnings']}")
        print(f"   ❌ Failed: {summary['failed']}")
        print(f"   🚨 Critical issues: {summary['critical_issues']}")
        
        # Show critical issues if any
        if quality_report['critical_issues']:
            print(f"\n🚨 Critical Issues Found:")
            for issue in quality_report['critical_issues']:
                print(f"   ❌ {issue['table']}.{issue['check']}: {issue['message']}")
        
        # Show table-level details
        print(f"\n📋 Table-Level Quality Results:")
        for table_name, table_details in quality_report['table_details'].items():
            status_icon = "✅" if table_details['critical_issues'] == 0 and table_details['failed'] == 0 else "⚠️" if table_details['critical_issues'] == 0 else "❌"
            print(f"   {status_icon} {table_name}: {table_details['passed']}/{table_details['total_checks']} checks passed")
        
        # Save quality report
        report_path = f"{config.get_volume_path('artifacts')}/data_quality_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        try:
            dq_validator.save_quality_report(quality_report, report_path.replace('/Volumes/', '/dbfs/Volumes/'))
            print(f"\n💾 Quality report saved to: {report_path}")
        except Exception as e:
            print(f"⚠️  Could not save quality report: {e}")
        
        op_data.update({
            'tables_validated': summary['tables_validated'],
            'total_checks': summary['total_checks'],
            'critical_issues': summary['critical_issues']
        })

except Exception as e:
    print(f"❌ Data quality validation failed: {e}")
    logger.error(f"Data quality validation failed: {e}")
    # Don't raise here - data quality issues shouldn't stop the pipeline

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Verify Table Creation and Access

# COMMAND ----------

print("🔍 Verifying table creation and access...")

try:
    # List all tables in our schema
    tables_df = spark.sql(f"SHOW TABLES IN `{db_config.catalog}`.`{db_config.schema}`")
    tables_list = [row['tableName'] for row in tables_df.collect()]
    
    print(f"✅ Found {len(tables_list)} tables in {db_config.catalog}.{db_config.schema}")
    
    # Verify each expected table
    expected_tables = ['train_set', 'test_set', 'stores', 'oil_prices', 'holidays_events', 'transactions']
    
    print(f"\n📋 Table Verification:")
    for table_name in expected_tables:
        if table_name in tables_list:
            try:
                # Test table access and get basic stats
                full_table_name = config.get_table_name(table_name)
                df = spark.table(full_table_name)
                row_count = df.count()
                col_count = len(df.columns)
                
                print(f"   ✅ {table_name}: {row_count:,} rows, {col_count} columns")
                
                # Show sample data for verification
                if table_name == 'train_set':
                    print(f"      Sample data preview:")
                    sample_data = df.limit(3).toPandas()
                    for _, row in sample_data.iterrows():
                        print(f"        Date: {row['date']}, Store: {row['store_nbr']}, Family: {row['family']}, Sales: {row['sales']}")
                
            except Exception as e:
                print(f"   ❌ {table_name}: Access failed - {e}")
        else:
            print(f"   ❌ {table_name}: Table not found")
    
    # Check for any unexpected tables
    unexpected_tables = [t for t in tables_list if t not in expected_tables and not t.startswith('data_quality') and not t.startswith('model_') and not t.startswith('feature_')]
    if unexpected_tables:
        print(f"\n📋 Additional tables found: {unexpected_tables}")

except Exception as e:
    print(f"❌ Table verification failed: {e}")
    logger.error(f"Table verification failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Generate Ingestion Summary Report

# COMMAND ----------

print("📊 Generating ingestion summary report...")

try:
    # Get ingestion status
    ingestion_status = ingestion_pipeline.get_ingestion_status()
    
    # Create comprehensive summary
    summary_report = {
        'ingestion_timestamp': datetime.now().isoformat(),
        'pipeline_status': 'success' if ingestion_status['status'] == 'success' else 'completed_with_warnings',
        'data_source': 'Kaggle - Store Sales Time Series Forecasting Competition',
        'download_location': data_path,
        'target_database': f"{db_config.catalog}.{db_config.schema}",
        'tables_created': len(expected_tables),
        'ingestion_status': ingestion_status,
        'data_summary': {}
    }
    
    # Add data summary for each table
    for table_name in expected_tables:
        try:
            full_table_name = config.get_table_name(table_name)
            df = spark.table(full_table_name)
            
            # Basic statistics
            row_count = df.count()
            col_count = len(df.columns)
            
            # Date range for tables with date columns
            date_range = None
            if 'date' in df.columns:
                date_stats = df.agg(
                    spark_min('date').alias('min_date'),
                    spark_max('date').alias('max_date')
                ).collect()[0]
                date_range = {
                    'start_date': str(date_stats['min_date']),
                    'end_date': str(date_stats['max_date'])
                }
            
            summary_report['data_summary'][table_name] = {
                'row_count': row_count,
                'column_count': col_count,
                'date_range': date_range,
                'full_table_name': full_table_name
            }
            
        except Exception as e:
            summary_report['data_summary'][table_name] = {
                'error': str(e)
            }
    
    # Display summary
    print("=" * 60)
    print("🎯 FAVORITA DATA INGESTION SUMMARY")
    print("=" * 60)
    
    print(f"\n📅 Completed: {summary_report['ingestion_timestamp']}")
    print(f"🎯 Status: {summary_report['pipeline_status'].upper()}")
    print(f"🗄️  Database: {summary_report['target_database']}")
    print(f"📁 Source: {summary_report['data_source']}")
    
    print(f"\n📊 Data Summary:")
    total_rows = 0
    for table_name, table_info in summary_report['data_summary'].items():
        if 'error' not in table_info:
            total_rows += table_info['row_count']
            date_info = ""
            if table_info['date_range']:
                date_info = f" ({table_info['date_range']['start_date']} to {table_info['date_range']['end_date']})"
            print(f"   📋 {table_name}: {table_info['row_count']:,} rows, {table_info['column_count']} columns{date_info}")
        else:
            print(f"   ❌ {table_name}: {table_info['error']}")
    
    print(f"\n📈 Total Records: {total_rows:,}")
    
    # Save summary report
    try:
        import json
        report_path = f"{config.get_volume_path('artifacts')}/ingestion_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path.replace('/Volumes/', '/dbfs/Volumes/'), 'w') as f:
            json.dump(summary_report, f, indent=2, default=str)
        print(f"\n💾 Summary report saved to: {report_path}")
    except Exception as e:
        print(f"⚠️  Could not save summary report: {e}")
    
    print(f"\n🚀 Next Steps:")
    print("   1. Run notebook 02_data_quality for comprehensive data validation")
    print("   2. Run notebook 03_feature_engineering to create ML features")
    print("   3. Explore the data using SQL queries or additional notebooks")
    
    print("=" * 60)
    
    logger.info("Data ingestion pipeline completed successfully")

except Exception as e:
    print(f"❌ Summary report generation failed: {e}")
    logger.error(f"Summary report generation failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Quick Data Exploration

# COMMAND ----------

print("🔍 Quick data exploration...")

try:
    # Show some interesting statistics about the data
    train_df = spark.table(config.get_table_name('train_set'))
    
    print(f"\n📊 Training Data Insights:")
    
    # Date range
    date_range = train_df.agg(
        spark_min('date').alias('min_date'),
        spark_max('date').alias('max_date')
    ).collect()[0]
    print(f"   📅 Date range: {date_range['min_date']} to {date_range['max_date']}")
    
    # Number of stores and product families
    store_count = train_df.select('store_nbr').distinct().count()
    family_count = train_df.select('family').distinct().count()
    print(f"   🏪 Stores: {store_count}")
    print(f"   📦 Product families: {family_count}")
    
    # Sales statistics
    sales_stats = train_df.agg(
        spark_sum('sales').alias('total_sales'),
        avg('sales').alias('avg_sales'),
        spark_max('sales').alias('max_sales')
    ).collect()[0]
    
    print(f"   💰 Total sales: ${sales_stats['total_sales']:,.2f}")
    print(f"   💰 Average daily sales: ${sales_stats['avg_sales']:.2f}")
    print(f"   💰 Maximum daily sales: ${sales_stats['max_sales']:,.2f}")
    
    # Top product families by sales
    print(f"\n🏆 Top 5 Product Families by Total Sales:")
    top_families = train_df.groupBy('family').agg(
        spark_sum('sales').alias('total_sales')
    ).orderBy(col('total_sales').desc()).limit(5).collect()
    
    for i, row in enumerate(top_families, 1):
        print(f"   {i}. {row['family']}: ${row['total_sales']:,.2f}")
    
    # Store performance
    print(f"\n🏪 Top 5 Stores by Total Sales:")
    top_stores = train_df.groupBy('store_nbr').agg(
        spark_sum('sales').alias('total_sales')
    ).orderBy(col('total_sales').desc()).limit(5).collect()
    
    for i, row in enumerate(top_stores, 1):
        print(f"   {i}. Store {row['store_nbr']}: ${row['total_sales']:,.2f}")

except Exception as e:
    print(f"⚠️  Data exploration failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎉 Data Ingestion Complete!
# MAGIC 
# MAGIC The Favorita retail forecasting data has been successfully ingested into your Databricks environment.
# MAGIC 
# MAGIC **What was accomplished:**
# MAGIC - ✅ Downloaded Kaggle competition data (6 CSV files)
# MAGIC - ✅ Validated file integrity and completeness  
# MAGIC - ✅ Loaded data into Delta tables with proper schemas
# MAGIC - ✅ Ran initial data quality validation
# MAGIC - ✅ Created monitoring and summary reports
# MAGIC - ✅ Verified table access and basic data exploration
# MAGIC 
# MAGIC **Data Available:**
# MAGIC - `train_set`: Historical sales data for model training
# MAGIC - `test_set`: Test data for predictions
# MAGIC - `stores`: Store metadata (location, type, cluster)
# MAGIC - `oil_prices`: Daily oil prices (economic indicator)
# MAGIC - `holidays_events`: Holiday and event information
# MAGIC - `transactions`: Transaction counts by store and date
# MAGIC 
# MAGIC **Next Steps:**
# MAGIC 1. **Data Quality**: Run `02_data_quality` for comprehensive validation
# MAGIC 2. **Feature Engineering**: Run `03_feature_engineering` to create ML features
# MAGIC 3. **Exploratory Analysis**: Use SQL or additional notebooks to explore the data
# MAGIC 4. **Model Training**: Proceed to model development once features are ready
# MAGIC 
# MAGIC The foundation for your retail forecasting platform is now in place! 🚀