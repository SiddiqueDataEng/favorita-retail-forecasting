"""
Feature Store Management for Favorita Retail Forecasting Platform

This module provides comprehensive feature engineering and feature store management
capabilities, including automated feature generation, validation, and serving.
"""

import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime, timedelta
from dataclasses import dataclass
import numpy as np

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, lag, lead, avg, sum as spark_sum, count, max as spark_max, min as spark_min,
    stddev, when, isnan, isnull, datediff, dayofweek, dayofmonth, month, year,
    quarter, weekofyear, date_format, regexp_replace, split, size, array_contains,
    window, desc, asc, row_number, rank, dense_rank, percent_rank,
    first, last, collect_list, collect_set, concat_ws, lit, coalesce
)
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType, IntegerType, StringType, BooleanType

from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup

from ..utils.config_manager import get_config
from ..utils.logging_utils import get_logger, log_execution_time, log_operation, log_dataframe_info


@dataclass
class FeatureMetadata:
    """Metadata for a feature"""
    name: str
    description: str
    data_type: str
    source_table: str
    computation_logic: str
    created_at: datetime
    updated_at: datetime
    tags: List[str] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []


class BaseFeatureGenerator:
    """Base class for feature generators"""
    
    def __init__(self, spark: SparkSession, feature_name: str):
        self.spark = spark
        self.feature_name = feature_name
        self.config = get_config()
        self.logger = get_logger(__name__)
    
    def generate(self, df: DataFrame, **kwargs) -> DataFrame:
        """Generate features and return DataFrame with new columns"""
        raise NotImplementedError("Subclasses must implement generate method")
    
    def get_feature_metadata(self) -> List[FeatureMetadata]:
        """Return metadata for generated features"""
        raise NotImplementedError("Subclasses must implement get_feature_metadata method")


class TimeSeriesFeatureGenerator(BaseFeatureGenerator):
    """Generate time series features like lags, rolling windows, and seasonal patterns"""
    
    def __init__(self, spark: SparkSession):
        super().__init__(spark, "time_series_features")
        self.time_config = self.config.get_feature_config('time_features')
    
    @log_execution_time
    def generate(self, df: DataFrame, date_col: str = "date", 
                value_col: str = "sales", partition_cols: List[str] = None) -> DataFrame:
        """
        Generate comprehensive time series features.
        
        Args:
            df: Input DataFrame
            date_col: Name of the date column
            value_col: Name of the value column to generate features for
            partition_cols: Columns to partition by (e.g., store_nbr, family)
            
        Returns:
            DataFrame with time series features
        """
        with log_operation("time_series_feature_generation", self.logger) as op_data:
            
            if partition_cols is None:
                partition_cols = ["store_nbr", "family"]
            
            # Define window specifications
            window_spec = Window.partitionBy(*partition_cols).orderBy(date_col)
            
            result_df = df
            
            # Generate lag features
            lag_periods = self.time_config.get('lag_periods', [1, 7, 14, 28])
            for lag_period in lag_periods:
                lag_col_name = f"{value_col}_lag_{lag_period}"
                result_df = result_df.withColumn(
                    lag_col_name,
                    lag(col(value_col), lag_period).over(window_spec)
                )
            
            # Generate rolling window features
            rolling_windows = self.time_config.get('rolling_windows', [7, 14, 28])
            for window_size in rolling_windows:
                window_spec_rolling = Window.partitionBy(*partition_cols).orderBy(date_col).rowsBetween(-window_size + 1, 0)
                
                # Rolling mean
                result_df = result_df.withColumn(
                    f"{value_col}_rolling_mean_{window_size}",
                    avg(col(value_col)).over(window_spec_rolling)
                )
                
                # Rolling sum
                result_df = result_df.withColumn(
                    f"{value_col}_rolling_sum_{window_size}",
                    spark_sum(col(value_col)).over(window_spec_rolling)
                )
                
                # Rolling std
                result_df = result_df.withColumn(
                    f"{value_col}_rolling_std_{window_size}",
                    stddev(col(value_col)).over(window_spec_rolling)
                )
                
                # Rolling min/max
                result_df = result_df.withColumn(
                    f"{value_col}_rolling_min_{window_size}",
                    spark_min(col(value_col)).over(window_spec_rolling)
                )
                
                result_df = result_df.withColumn(
                    f"{value_col}_rolling_max_{window_size}",
                    spark_max(col(value_col)).over(window_spec_rolling)
                )
            
            # Generate seasonal features
            result_df = self._add_seasonal_features(result_df, date_col)
            
            # Generate trend features
            result_df = self._add_trend_features(result_df, date_col, value_col, partition_cols)
            
            log_dataframe_info(result_df, "time_series_features_generated", self.logger)
            
            return result_df
    
    def _add_seasonal_features(self, df: DataFrame, date_col: str) -> DataFrame:
        """Add seasonal and calendar features"""
        
        result_df = df
        
        # Basic calendar features
        result_df = result_df.withColumn("day_of_week", dayofweek(col(date_col))) \
                           .withColumn("day_of_month", dayofmonth(col(date_col))) \
                           .withColumn("month", month(col(date_col))) \
                           .withColumn("quarter", quarter(col(date_col))) \
                           .withColumn("year", year(col(date_col))) \
                           .withColumn("week_of_year", weekofyear(col(date_col)))
        
        # Weekend indicator
        result_df = result_df.withColumn(
            "is_weekend",
            when(col("day_of_week").isin([1, 7]), 1).otherwise(0)
        )
        
        # Month end indicator
        result_df = result_df.withColumn(
            "is_month_end",
            when(dayofmonth(col(date_col) + 1) == 1, 1).otherwise(0)
        )
        
        # Cyclical encoding for seasonal features
        result_df = result_df.withColumn(
            "day_of_week_sin",
            (col("day_of_week") * 2 * np.pi / 7).cast(DoubleType())
        ).withColumn(
            "day_of_week_cos",
            (col("day_of_week") * 2 * np.pi / 7).cast(DoubleType())
        )
        
        result_df = result_df.withColumn(
            "month_sin",
            (col("month") * 2 * np.pi / 12).cast(DoubleType())
        ).withColumn(
            "month_cos",
            (col("month") * 2 * np.pi / 12).cast(DoubleType())
        )
        
        return result_df
    
    def _add_trend_features(self, df: DataFrame, date_col: str, value_col: str, 
                           partition_cols: List[str]) -> DataFrame:
        """Add trend-based features"""
        
        # Calculate days since first observation
        window_spec = Window.partitionBy(*partition_cols).orderBy(date_col)
        
        result_df = df.withColumn(
            "days_since_start",
            datediff(col(date_col), first(col(date_col)).over(window_spec))
        )
        
        # Calculate growth rates
        result_df = result_df.withColumn(
            f"{value_col}_growth_rate",
            (col(value_col) - lag(col(value_col), 1).over(window_spec)) / 
            (lag(col(value_col), 1).over(window_spec) + 1)
        )
        
        # Calculate relative position in time series
        total_count_window = Window.partitionBy(*partition_cols)
        result_df = result_df.withColumn(
            "relative_position",
            row_number().over(window_spec) / count("*").over(total_count_window)
        )
        
        return result_df
    
    def get_feature_metadata(self) -> List[FeatureMetadata]:
        """Return metadata for time series features"""
        features = []
        
        # Lag features
        for lag_period in self.time_config.get('lag_periods', [1, 7, 14, 28]):
            features.append(FeatureMetadata(
                name=f"sales_lag_{lag_period}",
                description=f"Sales value {lag_period} days ago",
                data_type="double",
                source_table="train_set",
                computation_logic=f"LAG(sales, {lag_period})",
                created_at=datetime.now(),
                updated_at=datetime.now(),
                tags=["time_series", "lag", "sales"]
            ))
        
        # Rolling features
        for window_size in self.time_config.get('rolling_windows', [7, 14, 28]):
            for stat in ["mean", "sum", "std", "min", "max"]:
                features.append(FeatureMetadata(
                    name=f"sales_rolling_{stat}_{window_size}",
                    description=f"Rolling {stat} of sales over {window_size} days",
                    data_type="double",
                    source_table="train_set",
                    computation_logic=f"ROLLING_{stat.upper()}(sales, {window_size})",
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                    tags=["time_series", "rolling", "sales", stat]
                ))
        
        return features


class HolidayFeatureGenerator(BaseFeatureGenerator):
    """Generate holiday and event-based features"""
    
    def __init__(self, spark: SparkSession):
        super().__init__(spark, "holiday_features")
        self.holiday_config = self.config.get_feature_config('holidays')
    
    @log_execution_time
    def generate(self, df: DataFrame, date_col: str = "date") -> DataFrame:
        """
        Generate holiday features including lead/lag effects.
        
        Args:
            df: Input DataFrame
            date_col: Name of the date column
            
        Returns:
            DataFrame with holiday features
        """
        with log_operation("holiday_feature_generation", self.logger) as op_data:
            
            # Load holidays data
            holidays_table = self.config.get_table_name("holidays_events")
            holidays_df = self.spark.table(holidays_table)
            
            # Process different holiday levels
            result_df = df
            
            for level in self.holiday_config.get('levels', ['national', 'regional', 'local']):
                level_holidays = holidays_df.filter(col("locale") == level.title())
                result_df = self._add_holiday_features(result_df, level_holidays, level, date_col)
            
            # Add interaction features if enabled
            if self.holiday_config.get('interaction_terms', False):
                result_df = self._add_holiday_interactions(result_df)
            
            log_dataframe_info(result_df, "holiday_features_generated", self.logger)
            
            return result_df
    
    def _add_holiday_features(self, df: DataFrame, holidays_df: DataFrame, 
                             level: str, date_col: str) -> DataFrame:
        """Add holiday features for a specific level"""
        
        # Create holiday indicator
        holiday_dates = holidays_df.select("date").distinct()
        
        result_df = df.join(
            holiday_dates.withColumn(f"is_{level}_holiday", lit(1)),
            on="date",
            how="left"
        ).fillna({f"is_{level}_holiday": 0})
        
        # Add lead/lag holiday effects
        lead_lag_days = self.holiday_config.get('lead_lag_days', 3)
        
        for days in range(1, lead_lag_days + 1):
            # Days before holiday
            result_df = result_df.withColumn(
                f"days_to_{level}_holiday_{days}",
                when(
                    result_df.join(
                        holiday_dates.withColumn("holiday_date_plus", col("date") + days),
                        result_df[date_col] == col("holiday_date_plus"),
                        "left"
                    ).select("holiday_date_plus").isNotNull(),
                    1
                ).otherwise(0)
            )
            
            # Days after holiday
            result_df = result_df.withColumn(
                f"days_after_{level}_holiday_{days}",
                when(
                    result_df.join(
                        holiday_dates.withColumn("holiday_date_minus", col("date") - days),
                        result_df[date_col] == col("holiday_date_minus"),
                        "left"
                    ).select("holiday_date_minus").isNotNull(),
                    1
                ).otherwise(0)
            )
        
        # Add holiday type features
        holiday_types = holidays_df.select("date", "type").distinct()
        
        # One-hot encode holiday types
        unique_types = [row["type"] for row in holidays_df.select("type").distinct().collect()]
        
        for holiday_type in unique_types:
            type_holidays = holiday_types.filter(col("type") == holiday_type).select("date")
            
            result_df = result_df.join(
                type_holidays.withColumn(f"is_{level}_{holiday_type.lower()}_holiday", lit(1)),
                on="date",
                how="left"
            ).fillna({f"is_{level}_{holiday_type.lower()}_holiday": 0})
        
        return result_df
    
    def _add_holiday_interactions(self, df: DataFrame) -> DataFrame:
        """Add interaction features between different holiday levels"""
        
        # National + Regional holiday interaction
        if "is_national_holiday" in df.columns and "is_regional_holiday" in df.columns:
            df = df.withColumn(
                "national_regional_holiday_interaction",
                col("is_national_holiday") * col("is_regional_holiday")
            )
        
        # Weekend + Holiday interactions
        if "is_weekend" in df.columns:
            for level in ["national", "regional", "local"]:
                holiday_col = f"is_{level}_holiday"
                if holiday_col in df.columns:
                    df = df.withColumn(
                        f"weekend_{level}_holiday_interaction",
                        col("is_weekend") * col(holiday_col)
                    )
        
        return df
    
    def get_feature_metadata(self) -> List[FeatureMetadata]:
        """Return metadata for holiday features"""
        features = []
        
        for level in self.holiday_config.get('levels', ['national', 'regional', 'local']):
            features.append(FeatureMetadata(
                name=f"is_{level}_holiday",
                description=f"Binary indicator for {level} holidays",
                data_type="integer",
                source_table="holidays_events",
                computation_logic=f"CASE WHEN locale = '{level.title()}' THEN 1 ELSE 0 END",
                created_at=datetime.now(),
                updated_at=datetime.now(),
                tags=["holiday", level, "binary"]
            ))
        
        return features


class EconomicFeatureGenerator(BaseFeatureGenerator):
    """Generate economic indicator features"""
    
    def __init__(self, spark: SparkSession):
        super().__init__(spark, "economic_features")
        self.economic_config = self.config.get_feature_config('economic')
    
    @log_execution_time
    def generate(self, df: DataFrame, date_col: str = "date") -> DataFrame:
        """
        Generate economic indicator features.
        
        Args:
            df: Input DataFrame
            date_col: Name of the date column
            
        Returns:
            DataFrame with economic features
        """
        with log_operation("economic_feature_generation", self.logger) as op_data:
            
            # Load oil prices data
            oil_table = self.config.get_table_name("oil_prices")
            oil_df = self.spark.table(oil_table)
            
            # Forward fill missing oil prices
            oil_df = self._forward_fill_oil_prices(oil_df)
            
            # Generate oil price features
            result_df = self._add_oil_price_features(df, oil_df, date_col)
            
            log_dataframe_info(result_df, "economic_features_generated", self.logger)
            
            return result_df
    
    def _forward_fill_oil_prices(self, oil_df: DataFrame) -> DataFrame:
        """Forward fill missing oil prices"""
        
        # Create a complete date range
        date_range = oil_df.agg(
            spark_min("date").alias("min_date"),
            spark_max("date").alias("max_date")
        ).collect()[0]
        
        # Generate complete date range (this is simplified - in practice you'd use a more robust method)
        window_spec = Window.orderBy("date")
        
        # Forward fill using last observation carried forward
        filled_df = oil_df.withColumn(
            "dcoilwtico_filled",
            last("dcoilwtico", ignorenulls=True).over(
                window_spec.rowsBetween(Window.unboundedPreceding, Window.currentRow)
            )
        )
        
        return filled_df.select("date", col("dcoilwtico_filled").alias("dcoilwtico"))
    
    def _add_oil_price_features(self, df: DataFrame, oil_df: DataFrame, date_col: str) -> DataFrame:
        """Add oil price-based features"""
        
        # Join with oil prices
        result_df = df.join(oil_df, on=date_col, how="left")
        
        # Generate lag features
        window_spec = Window.orderBy(date_col)
        
        for lag_period in self.economic_config.get('oil_price_lags', [1, 7, 14, 30]):
            result_df = result_df.withColumn(
                f"oil_price_lag_{lag_period}",
                lag(col("dcoilwtico"), lag_period).over(window_spec)
            )
        
        # Generate transformed features
        transforms = self.economic_config.get('oil_price_transforms', ['log', 'diff', 'pct_change'])
        
        if 'log' in transforms:
            result_df = result_df.withColumn(
                "oil_price_log",
                when(col("dcoilwtico") > 0, log(col("dcoilwtico"))).otherwise(None)
            )
        
        if 'diff' in transforms:
            result_df = result_df.withColumn(
                "oil_price_diff",
                col("dcoilwtico") - lag(col("dcoilwtico"), 1).over(window_spec)
            )
        
        if 'pct_change' in transforms:
            result_df = result_df.withColumn(
                "oil_price_pct_change",
                (col("dcoilwtico") - lag(col("dcoilwtico"), 1).over(window_spec)) / 
                (lag(col("dcoilwtico"), 1).over(window_spec) + 0.001)  # Add small constant to avoid division by zero
            )
        
        # Rolling statistics for oil prices
        for window_size in [7, 14, 30]:
            rolling_window = Window.orderBy(date_col).rowsBetween(-window_size + 1, 0)
            
            result_df = result_df.withColumn(
                f"oil_price_rolling_mean_{window_size}",
                avg(col("dcoilwtico")).over(rolling_window)
            )
            
            result_df = result_df.withColumn(
                f"oil_price_rolling_std_{window_size}",
                stddev(col("dcoilwtico")).over(rolling_window)
            )
        
        return result_df
    
    def get_feature_metadata(self) -> List[FeatureMetadata]:
        """Return metadata for economic features"""
        features = []
        
        # Oil price lag features
        for lag_period in self.economic_config.get('oil_price_lags', [1, 7, 14, 30]):
            features.append(FeatureMetadata(
                name=f"oil_price_lag_{lag_period}",
                description=f"Oil price {lag_period} days ago",
                data_type="double",
                source_table="oil_prices",
                computation_logic=f"LAG(dcoilwtico, {lag_period})",
                created_at=datetime.now(),
                updated_at=datetime.now(),
                tags=["economic", "oil_price", "lag"]
            ))
        
        return features


class StoreFeatureGenerator(BaseFeatureGenerator):
    """Generate store-specific features including clustering and segmentation"""
    
    def __init__(self, spark: SparkSession):
        super().__init__(spark, "store_features")
        self.store_config = self.config.get_feature_config('store_clustering')
    
    @log_execution_time
    def generate(self, df: DataFrame) -> DataFrame:
        """
        Generate store features including dynamic clustering.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with store features
        """
        with log_operation("store_feature_generation", self.logger) as op_data:
            
            # Load stores data
            stores_table = self.config.get_table_name("stores")
            stores_df = self.spark.table(stores_table)
            
            # Add basic store features
            result_df = df.join(stores_df, on="store_nbr", how="left")
            
            # Generate store performance features
            result_df = self._add_store_performance_features(result_df)
            
            # Add store clustering features
            result_df = self._add_store_clustering_features(result_df)
            
            log_dataframe_info(result_df, "store_features_generated", self.logger)
            
            return result_df
    
    def _add_store_performance_features(self, df: DataFrame) -> DataFrame:
        """Add store performance-based features"""
        
        # Calculate store-level aggregations
        store_stats = df.groupBy("store_nbr").agg(
            avg("sales").alias("store_avg_sales"),
            stddev("sales").alias("store_sales_std"),
            spark_sum("sales").alias("store_total_sales"),
            count("sales").alias("store_sales_count"),
            (stddev("sales") / avg("sales")).alias("store_sales_cv")
        )
        
        # Join back to main DataFrame
        result_df = df.join(store_stats, on="store_nbr", how="left")
        
        # Calculate relative performance metrics
        overall_avg = df.agg(avg("sales").alias("overall_avg")).collect()[0]["overall_avg"]
        
        result_df = result_df.withColumn(
            "store_performance_ratio",
            col("store_avg_sales") / lit(overall_avg)
        )
        
        return result_df
    
    def _add_store_clustering_features(self, df: DataFrame) -> DataFrame:
        """Add store clustering features"""
        
        # For now, use the existing cluster column from stores table
        # In a more advanced implementation, you could use ML clustering algorithms
        
        # Add cluster-based features
        cluster_stats = df.groupBy("cluster").agg(
            avg("sales").alias("cluster_avg_sales"),
            stddev("sales").alias("cluster_sales_std"),
            count("sales").alias("cluster_sales_count")
        )
        
        result_df = df.join(cluster_stats, on="cluster", how="left")
        
        # Add relative position within cluster
        window_spec = Window.partitionBy("cluster").orderBy(desc("store_avg_sales"))
        
        result_df = result_df.withColumn(
            "rank_in_cluster",
            rank().over(window_spec)
        )
        
        return result_df
    
    def get_feature_metadata(self) -> List[FeatureMetadata]:
        """Return metadata for store features"""
        features = [
            FeatureMetadata(
                name="store_avg_sales",
                description="Average sales for the store",
                data_type="double",
                source_table="train_set",
                computation_logic="AVG(sales) GROUP BY store_nbr",
                created_at=datetime.now(),
                updated_at=datetime.now(),
                tags=["store", "performance", "average"]
            ),
            FeatureMetadata(
                name="store_performance_ratio",
                description="Store performance relative to overall average",
                data_type="double",
                source_table="train_set",
                computation_logic="store_avg_sales / overall_avg_sales",
                created_at=datetime.now(),
                updated_at=datetime.now(),
                tags=["store", "performance", "ratio"]
            )
        ]
        
        return features


class FeatureStore:
    """
    Main feature store class that orchestrates feature generation and management.
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.config = get_config()
        self.logger = get_logger(__name__)
        self.fe_client = FeatureEngineeringClient()
        
        # Initialize feature generators
        self.generators = {
            'time_series': TimeSeriesFeatureGenerator(spark),
            'holiday': HolidayFeatureGenerator(spark),
            'economic': EconomicFeatureGenerator(spark),
            'store': StoreFeatureGenerator(spark)
        }
    
    @log_execution_time
    def create_feature_tables(self, force_recreate: bool = False) -> Dict[str, str]:
        """
        Create all feature tables in the feature store.
        
        Args:
            force_recreate: Whether to recreate existing tables
            
        Returns:
            Dictionary mapping feature table names to their full names
        """
        with log_operation("feature_table_creation", self.logger) as op_data:
            
            created_tables = {}
            
            # Load base training data
            train_table = self.config.get_table_name("train_set")
            train_df = self.spark.table(train_table)
            
            # Create time series feature table
            ts_features_df = self.generators['time_series'].generate(train_df)
            ts_table_name = self._create_feature_table(
                ts_features_df, "time_series_features", 
                primary_keys=["date", "store_nbr", "family"],
                description="Time series features including lags, rolling statistics, and seasonal patterns"
            )
            created_tables['time_series'] = ts_table_name
            
            # Create holiday feature table
            holiday_features_df = self.generators['holiday'].generate(train_df)
            holiday_table_name = self._create_feature_table(
                holiday_features_df.select("date", "store_nbr", *[c for c in holiday_features_df.columns if "holiday" in c]),
                "holiday_features",
                primary_keys=["date", "store_nbr"],
                description="Holiday and event-based features with lead/lag effects"
            )
            created_tables['holiday'] = holiday_table_name
            
            # Create economic feature table
            economic_features_df = self.generators['economic'].generate(train_df)
            economic_table_name = self._create_feature_table(
                economic_features_df.select("date", *[c for c in economic_features_df.columns if "oil" in c]),
                "economic_features",
                primary_keys=["date"],
                description="Economic indicator features including oil prices and transformations"
            )
            created_tables['economic'] = economic_table_name
            
            # Create store feature table
            store_features_df = self.generators['store'].generate(train_df)
            store_table_name = self._create_feature_table(
                store_features_df.select("store_nbr", "city", "state", "type", "cluster", 
                                       *[c for c in store_features_df.columns if "store" in c or "cluster" in c]).distinct(),
                "store_features",
                primary_keys=["store_nbr"],
                description="Store-specific features including performance metrics and clustering"
            )
            created_tables['store'] = store_table_name
            
            op_data['tables_created'] = len(created_tables)
            
            self.logger.info(f"Created {len(created_tables)} feature tables")
            return created_tables
    
    def _create_feature_table(self, df: DataFrame, table_name: str, 
                             primary_keys: List[str], description: str) -> str:
        """Create a feature table in the feature store"""
        
        full_table_name = self.config.get_table_name(table_name)
        
        try:
            # Create the feature table
            self.fe_client.create_table(
                name=full_table_name,
                primary_keys=primary_keys,
                df=df,
                description=description
            )
            
            self.logger.info(f"Created feature table: {full_table_name}")
            
        except Exception as e:
            if "already exists" in str(e).lower():
                self.logger.info(f"Feature table {full_table_name} already exists")
                # Write to existing table
                self.fe_client.write_table(
                    name=full_table_name,
                    df=df,
                    mode="overwrite"
                )
            else:
                self.logger.error(f"Failed to create feature table {full_table_name}: {e}")
                raise
        
        return full_table_name
    
    def get_feature_lookups(self, feature_types: List[str] = None) -> List[FeatureLookup]:
        """
        Get feature lookups for model training.
        
        Args:
            feature_types: List of feature types to include
            
        Returns:
            List of FeatureLookup objects
        """
        if feature_types is None:
            feature_types = ['time_series', 'holiday', 'economic', 'store']
        
        lookups = []
        
        if 'time_series' in feature_types:
            ts_table = self.config.get_table_name("time_series_features")
            lookups.append(FeatureLookup(
                table_name=ts_table,
                lookup_key=["date", "store_nbr", "family"]
            ))
        
        if 'holiday' in feature_types:
            holiday_table = self.config.get_table_name("holiday_features")
            lookups.append(FeatureLookup(
                table_name=holiday_table,
                lookup_key=["date", "store_nbr"]
            ))
        
        if 'economic' in feature_types:
            economic_table = self.config.get_table_name("economic_features")
            lookups.append(FeatureLookup(
                table_name=economic_table,
                lookup_key=["date"]
            ))
        
        if 'store' in feature_types:
            store_table = self.config.get_table_name("store_features")
            lookups.append(FeatureLookup(
                table_name=store_table,
                lookup_key=["store_nbr"]
            ))
        
        return lookups
    
    def create_training_dataset(self, start_date: str = None, end_date: str = None,
                               feature_types: List[str] = None) -> DataFrame:
        """
        Create a training dataset with all features.
        
        Args:
            start_date: Start date for training data
            end_date: End date for training data
            feature_types: List of feature types to include
            
        Returns:
            Training dataset with features
        """
        with log_operation("training_dataset_creation", self.logger) as op_data:
            
            # Load base training data
            train_table = self.config.get_table_name("train_set")
            train_df = self.spark.table(train_table)
            
            # Filter by date range if specified
            if start_date:
                train_df = train_df.filter(col("date") >= start_date)
            if end_date:
                train_df = train_df.filter(col("date") <= end_date)
            
            # Get feature lookups
            feature_lookups = self.get_feature_lookups(feature_types)
            
            # Create training set with features
            training_set = self.fe_client.create_training_set(
                df=train_df,
                feature_lookups=feature_lookups,
                label="sales",
                exclude_columns=["id"]
            )
            
            training_df = training_set.load_df()
            
            op_data.update({
                'row_count': training_df.count(),
                'feature_count': len(training_df.columns),
                'date_range': f"{start_date} to {end_date}"
            })
            
            log_dataframe_info(training_df, "training_dataset_created", self.logger)
            
            return training_df
    
    def get_feature_metadata_summary(self) -> Dict[str, Any]:
        """Get a summary of all feature metadata"""
        
        all_metadata = {}
        
        for generator_name, generator in self.generators.items():
            metadata_list = generator.get_feature_metadata()
            all_metadata[generator_name] = [
                {
                    'name': meta.name,
                    'description': meta.description,
                    'data_type': meta.data_type,
                    'tags': meta.tags
                }
                for meta in metadata_list
            ]
        
        return all_metadata