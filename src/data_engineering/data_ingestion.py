"""
Data Ingestion Module for Favorita Retail Forecasting Platform

This module handles automated data ingestion from various sources including
Kaggle API, external APIs, and file uploads with comprehensive error handling,
validation, and monitoring.
"""

import os
import shutil
import requests
import pandas as pd
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from datetime import datetime, timedelta
import zipfile
import tempfile

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, current_timestamp, lit
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, DateType

from ..utils.config_manager import get_config
from ..utils.logging_utils import get_logger, log_execution_time, log_operation, log_dataframe_info


class DataIngestionError(Exception):
    """Custom exception for data ingestion errors"""
    pass


class KaggleDataIngestion:
    """
    Handles data ingestion from Kaggle competitions and datasets.
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.config = get_config()
        self.logger = get_logger(__name__)
        self.db_config = self.config.get_database_config()
        
    @log_execution_time
    def download_competition_data(self, competition_name: str, force_refresh: bool = False) -> str:
        """
        Download data from a Kaggle competition.
        
        Args:
            competition_name: Name of the Kaggle competition
            force_refresh: Whether to force re-download even if data exists
            
        Returns:
            Path to the downloaded data directory
        """
        with log_operation("kaggle_data_download", self.logger, 
                          competition=competition_name) as op_data:
            
            # Get Kaggle credentials
            username, api_key = self.config.get_kaggle_credentials()
            
            # Setup Kaggle API
            os.environ['KAGGLE_USERNAME'] = username
            os.environ['KAGGLE_KEY'] = api_key
            
            try:
                import kaggle
                from kaggle.api.kaggle_api_extended import KaggleApi
                
                api = KaggleApi()
                api.authenticate()
                
                # Determine download path
                raw_data_path = self.config.get_volume_path('raw_data')
                competition_path = Path(raw_data_path) / competition_name
                
                # Check if data already exists
                if competition_path.exists() and not force_refresh:
                    self.logger.info(f"Data already exists at {competition_path}, skipping download")
                    op_data['status'] = 'skipped'
                    return str(competition_path)
                
                # Create temporary download directory
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_path = Path(temp_dir)
                    
                    # Download competition files
                    self.logger.info(f"Downloading competition data: {competition_name}")
                    api.competition_download_files(
                        competition_name, 
                        path=str(temp_path),
                        quiet=False
                    )
                    
                    # Extract zip files
                    for zip_file in temp_path.glob("*.zip"):
                        self.logger.info(f"Extracting {zip_file.name}")
                        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                            zip_ref.extractall(temp_path)
                        zip_file.unlink()  # Remove zip file after extraction
                    
                    # Move to final location
                    competition_path.parent.mkdir(parents=True, exist_ok=True)
                    if competition_path.exists():
                        shutil.rmtree(competition_path)
                    shutil.move(str(temp_path), str(competition_path))
                
                # Log download statistics
                file_count = len(list(competition_path.rglob("*")))
                total_size = sum(f.stat().st_size for f in competition_path.rglob("*") if f.is_file())
                
                op_data.update({
                    'file_count': file_count,
                    'total_size_mb': total_size / (1024 * 1024),
                    'download_path': str(competition_path)
                })
                
                self.logger.info(f"Successfully downloaded {file_count} files ({total_size / (1024*1024):.2f} MB)")
                return str(competition_path)
                
            except ImportError:
                raise DataIngestionError("Kaggle package not installed. Run: pip install kaggle")
            except Exception as e:
                self.logger.error(f"Failed to download Kaggle data: {e}")
                raise DataIngestionError(f"Kaggle download failed: {e}")
    
    @log_execution_time
    def validate_competition_files(self, data_path: str, expected_files: List[str]) -> bool:
        """
        Validate that all expected files are present in the downloaded data.
        
        Args:
            data_path: Path to the downloaded data directory
            expected_files: List of expected file names
            
        Returns:
            True if all files are present, False otherwise
        """
        data_dir = Path(data_path)
        missing_files = []
        
        for expected_file in expected_files:
            file_path = data_dir / expected_file
            if not file_path.exists():
                missing_files.append(expected_file)
        
        if missing_files:
            self.logger.error(f"Missing expected files: {missing_files}")
            return False
        
        self.logger.info("All expected files are present")
        return True


class DataLoader:
    """
    Handles loading data from various file formats into Delta tables.
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.config = get_config()
        self.logger = get_logger(__name__)
        self.db_config = self.config.get_database_config()
        
        # Expected schemas for validation
        self.schemas = self._define_schemas()
    
    def _define_schemas(self) -> Dict[str, StructType]:
        """Define expected schemas for each data file"""
        return {
            'train': StructType([
                StructField("id", IntegerType(), True),
                StructField("date", DateType(), True),
                StructField("store_nbr", IntegerType(), True),
                StructField("family", StringType(), True),
                StructField("sales", DoubleType(), True),
                StructField("onpromotion", IntegerType(), True)
            ]),
            'test': StructType([
                StructField("id", IntegerType(), True),
                StructField("date", DateType(), True),
                StructField("store_nbr", IntegerType(), True),
                StructField("family", StringType(), True),
                StructField("onpromotion", IntegerType(), True)
            ]),
            'stores': StructType([
                StructField("store_nbr", IntegerType(), True),
                StructField("city", StringType(), True),
                StructField("state", StringType(), True),
                StructField("type", StringType(), True),
                StructField("cluster", IntegerType(), True)
            ]),
            'oil': StructType([
                StructField("date", DateType(), True),
                StructField("dcoilwtico", DoubleType(), True)
            ]),
            'holidays_events': StructType([
                StructField("date", DateType(), True),
                StructField("type", StringType(), True),
                StructField("locale", StringType(), True),
                StructField("locale_name", StringType(), True),
                StructField("description", StringType(), True),
                StructField("transferred", StringType(), True)
            ]),
            'transactions': StructType([
                StructField("date", DateType(), True),
                StructField("store_nbr", IntegerType(), True),
                StructField("transactions", IntegerType(), True)
            ])
        }
    
    @log_execution_time
    def load_csv_to_delta(self, file_path: str, table_name: str, 
                         schema_name: Optional[str] = None,
                         write_mode: str = "overwrite") -> DataFrame:
        """
        Load a CSV file into a Delta table with schema validation.
        
        Args:
            file_path: Path to the CSV file
            table_name: Name of the target Delta table
            schema_name: Name of the schema to use for validation
            write_mode: Write mode (overwrite, append, etc.)
            
        Returns:
            Loaded DataFrame
        """
        with log_operation("csv_to_delta_load", self.logger,
                          file_path=file_path, table_name=table_name) as op_data:
            
            try:
                # Read CSV file
                self.logger.info(f"Reading CSV file: {file_path}")
                
                # Use schema if provided
                if schema_name and schema_name in self.schemas:
                    df = self.spark.read.schema(self.schemas[schema_name]).csv(
                        file_path, header=True, inferSchema=False
                    )
                else:
                    df = self.spark.read.csv(file_path, header=True, inferSchema=True)
                
                # Add metadata columns
                df = df.withColumn("ingestion_timestamp", current_timestamp()) \
                      .withColumn("source_file", lit(file_path))
                
                # Log DataFrame info
                log_dataframe_info(df, f"loaded_{table_name}", self.logger)
                
                # Validate data quality
                self._validate_dataframe(df, schema_name)
                
                # Get full table name
                full_table_name = self.config.get_table_name(table_name)
                
                # Write to Delta table
                self.logger.info(f"Writing to Delta table: {full_table_name}")
                df.write.mode(write_mode).saveAsTable(full_table_name)
                
                # Update operation data
                op_data.update({
                    'row_count': df.count(),
                    'column_count': len(df.columns),
                    'table_name': full_table_name
                })
                
                self.logger.info(f"Successfully loaded {table_name} with {df.count()} rows")
                return df
                
            except Exception as e:
                self.logger.error(f"Failed to load CSV to Delta: {e}")
                raise DataIngestionError(f"CSV loading failed: {e}")
    
    def _validate_dataframe(self, df: DataFrame, schema_name: Optional[str] = None):
        """
        Validate DataFrame for data quality issues.
        
        Args:
            df: DataFrame to validate
            schema_name: Name of the expected schema
        """
        # Check for empty DataFrame
        if df.count() == 0:
            raise DataIngestionError("DataFrame is empty")
        
        # Check for null values in critical columns
        if schema_name:
            critical_columns = self._get_critical_columns(schema_name)
            for col_name in critical_columns:
                if col_name in df.columns:
                    null_count = df.filter(col(col_name).isNull()).count()
                    if null_count > 0:
                        self.logger.warning(f"Found {null_count} null values in critical column: {col_name}")
        
        # Log validation results
        self.logger.info("DataFrame validation completed")
    
    def _get_critical_columns(self, schema_name: str) -> List[str]:
        """Get list of critical columns that should not have null values"""
        critical_columns_map = {
            'train': ['date', 'store_nbr', 'family', 'sales'],
            'test': ['date', 'store_nbr', 'family'],
            'stores': ['store_nbr', 'city', 'state', 'type'],
            'oil': ['date'],
            'holidays_events': ['date', 'type', 'locale'],
            'transactions': ['date', 'store_nbr', 'transactions']
        }
        return critical_columns_map.get(schema_name, [])
    
    @log_execution_time
    def load_all_competition_files(self, data_path: str) -> Dict[str, DataFrame]:
        """
        Load all competition files into Delta tables.
        
        Args:
            data_path: Path to the directory containing competition files
            
        Returns:
            Dictionary mapping table names to DataFrames
        """
        file_mappings = {
            'train.csv': ('train_set', 'train'),
            'test.csv': ('test_set', 'test'),
            'stores.csv': ('stores', 'stores'),
            'oil.csv': ('oil_prices', 'oil'),
            'holidays_events.csv': ('holidays_events', 'holidays_events'),
            'transactions.csv': ('transactions', 'transactions')
        }
        
        loaded_tables = {}
        data_dir = Path(data_path)
        
        for file_name, (table_name, schema_name) in file_mappings.items():
            file_path = data_dir / file_name
            
            if file_path.exists():
                self.logger.info(f"Loading {file_name} -> {table_name}")
                df = self.load_csv_to_delta(str(file_path), table_name, schema_name)
                loaded_tables[table_name] = df
            else:
                self.logger.warning(f"File not found: {file_path}")
        
        self.logger.info(f"Successfully loaded {len(loaded_tables)} tables")
        return loaded_tables


class ExternalDataIngestion:
    """
    Handles ingestion of external data sources like economic indicators,
    weather data, and other supplementary datasets.
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.config = get_config()
        self.logger = get_logger(__name__)
    
    @log_execution_time
    def fetch_economic_indicators(self, start_date: str, end_date: str) -> Optional[DataFrame]:
        """
        Fetch economic indicators from external APIs.
        
        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            DataFrame with economic indicators or None if disabled
        """
        config = self.config.load_config()
        economic_config = config['data_sources'].get('external_apis', {}).get('economic_indicators', {})
        
        if not economic_config.get('enabled', False):
            self.logger.info("Economic indicators ingestion is disabled")
            return None
        
        # Placeholder for actual API integration
        # This would integrate with APIs like FRED, World Bank, etc.
        self.logger.info("Economic indicators ingestion not yet implemented")
        return None
    
    @log_execution_time
    def fetch_weather_data(self, locations: List[str], start_date: str, end_date: str) -> Optional[DataFrame]:
        """
        Fetch weather data for store locations.
        
        Args:
            locations: List of location names
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            DataFrame with weather data or None if disabled
        """
        config = self.config.load_config()
        weather_config = config['data_sources'].get('external_apis', {}).get('weather_data', {})
        
        if not weather_config.get('enabled', False):
            self.logger.info("Weather data ingestion is disabled")
            return None
        
        # Placeholder for actual weather API integration
        self.logger.info("Weather data ingestion not yet implemented")
        return None


class DataIngestionPipeline:
    """
    Main data ingestion pipeline that orchestrates all data ingestion processes.
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        # Initialize ingestion components
        self.kaggle_ingestion = KaggleDataIngestion(spark)
        self.data_loader = DataLoader(spark)
        self.external_ingestion = ExternalDataIngestion(spark)
    
    @log_execution_time
    def run_full_ingestion(self, force_refresh: bool = False) -> Dict[str, DataFrame]:
        """
        Run the complete data ingestion pipeline.
        
        Args:
            force_refresh: Whether to force re-download of all data
            
        Returns:
            Dictionary of loaded DataFrames
        """
        with log_operation("full_data_ingestion", self.logger) as op_data:
            
            results = {}
            
            try:
                # Step 1: Download Kaggle competition data
                self.logger.info("Step 1: Downloading Kaggle competition data")
                competition_name = self.config.load_config()['data_sources']['kaggle']['competition']
                data_path = self.kaggle_ingestion.download_competition_data(
                    competition_name, force_refresh
                )
                
                # Step 2: Validate downloaded files
                self.logger.info("Step 2: Validating downloaded files")
                expected_files = [
                    'train.csv', 'test.csv', 'stores.csv', 
                    'oil.csv', 'holidays_events.csv', 'transactions.csv'
                ]
                
                if not self.kaggle_ingestion.validate_competition_files(data_path, expected_files):
                    raise DataIngestionError("File validation failed")
                
                # Step 3: Load files into Delta tables
                self.logger.info("Step 3: Loading files into Delta tables")
                loaded_tables = self.data_loader.load_all_competition_files(data_path)
                results.update(loaded_tables)
                
                # Step 4: Ingest external data (if enabled)
                self.logger.info("Step 4: Ingesting external data sources")
                
                # Get date range from train data for external data
                if 'train_set' in loaded_tables:
                    train_df = loaded_tables['train_set']
                    date_range = train_df.select("date").agg(
                        {"date": "min"}, {"date": "max"}
                    ).collect()[0]
                    
                    start_date = date_range[0].strftime('%Y-%m-%d')
                    end_date = date_range[1].strftime('%Y-%m-%d')
                    
                    # Fetch economic indicators
                    economic_df = self.external_ingestion.fetch_economic_indicators(
                        start_date, end_date
                    )
                    if economic_df:
                        results['economic_indicators'] = economic_df
                
                # Update operation data
                op_data.update({
                    'tables_loaded': len(results),
                    'total_rows': sum(df.count() for df in results.values())
                })
                
                self.logger.info(f"Data ingestion completed successfully. Loaded {len(results)} tables.")
                return results
                
            except Exception as e:
                self.logger.error(f"Data ingestion pipeline failed: {e}")
                raise DataIngestionError(f"Pipeline failed: {e}")
    
    def get_ingestion_status(self) -> Dict[str, Any]:
        """
        Get the status of data ingestion including table information.
        
        Returns:
            Dictionary with ingestion status information
        """
        try:
            # Get list of tables in the schema
            tables = self.spark.sql(f"SHOW TABLES IN {self.config.get_database_config().catalog}.{self.config.get_database_config().schema}").collect()
            
            table_info = {}
            for table in tables:
                table_name = table['tableName']
                try:
                    # Get table statistics
                    df = self.spark.table(f"{self.config.get_database_config().catalog}.{self.config.get_database_config().schema}.{table_name}")
                    row_count = df.count()
                    column_count = len(df.columns)
                    
                    # Get last modified time if available
                    try:
                        describe_result = self.spark.sql(f"DESCRIBE DETAIL {self.config.get_database_config().catalog}.{self.config.get_database_config().schema}.{table_name}").collect()
                        last_modified = describe_result[0]['lastModified'] if describe_result else None
                    except:
                        last_modified = None
                    
                    table_info[table_name] = {
                        'row_count': row_count,
                        'column_count': column_count,
                        'last_modified': last_modified
                    }
                except Exception as e:
                    table_info[table_name] = {'error': str(e)}
            
            return {
                'status': 'success',
                'timestamp': datetime.now().isoformat(),
                'tables': table_info
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'timestamp': datetime.now().isoformat(),
                'error': str(e)
            }