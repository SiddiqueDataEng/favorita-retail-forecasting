"""
Unit Tests for Data Quality Module

This module contains comprehensive unit tests for the data quality validation
framework, including tests for individual checks, validators, and drift detection.
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, DateType
from pyspark.sql.functions import col, lit

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_engineering.data_quality import (
    CompletenessCheck, UniquenessCheck, RangeCheck, FreshnessCheck,
    ConsistencyCheck, DataQualityValidator, DataDriftDetector,
    ValidationSeverity, ValidationResult
)


class TestValidationResult:
    """Test ValidationResult dataclass"""
    
    def test_validation_result_creation(self):
        """Test creating a ValidationResult"""
        result = ValidationResult(
            check_name="test_check",
            table_name="test_table",
            column_name="test_column",
            severity=ValidationSeverity.ERROR,
            status="failed",
            message="Test message",
            metric_value=0.5,
            threshold=0.1
        )
        
        assert result.check_name == "test_check"
        assert result.table_name == "test_table"
        assert result.column_name == "test_column"
        assert result.severity == ValidationSeverity.ERROR
        assert result.status == "failed"
        assert result.message == "Test message"
        assert result.metric_value == 0.5
        assert result.threshold == 0.1
        assert isinstance(result.timestamp, datetime)
    
    def test_validation_result_default_timestamp(self):
        """Test that timestamp is set automatically"""
        result = ValidationResult(
            check_name="test",
            table_name="test",
            column_name=None,
            severity=ValidationSeverity.INFO,
            status="passed",
            message="Test"
        )
        
        assert result.timestamp is not None
        assert isinstance(result.timestamp, datetime)


class TestCompletenessCheck:
    """Test CompletenessCheck class"""
    
    @pytest.fixture
    def spark_session(self):
        """Create a Spark session for testing"""
        return SparkSession.builder.appName("test").getOrCreate()
    
    @pytest.fixture
    def sample_data(self, spark_session):
        """Create sample data for testing"""
        schema = StructType([
            StructField("id", IntegerType(), True),
            StructField("name", StringType(), True),
            StructField("value", DoubleType(), True)
        ])
        
        data = [
            (1, "Alice", 10.0),
            (2, "Bob", 20.0),
            (3, None, 30.0),  # Null name
            (4, "David", None),  # Null value
            (5, "Eve", 50.0)
        ]
        
        return spark_session.createDataFrame(data, schema)
    
    def test_completeness_check_no_nulls(self, sample_data):
        """Test completeness check with no null values allowed"""
        check = CompletenessCheck("id", max_null_percentage=0.0)
        result = check.validate(sample_data, "test_table")
        
        assert result.status == "passed"
        assert result.metric_value == 0.0
        assert result.check_name == "completeness_id"
    
    def test_completeness_check_with_nulls_within_threshold(self, sample_data):
        """Test completeness check with nulls within acceptable threshold"""
        check = CompletenessCheck("name", max_null_percentage=25.0)
        result = check.validate(sample_data, "test_table")
        
        assert result.status == "passed"
        assert result.metric_value == 20.0  # 1 null out of 5 records = 20%
    
    def test_completeness_check_with_nulls_exceeding_threshold(self, sample_data):
        """Test completeness check with nulls exceeding threshold"""
        check = CompletenessCheck("name", max_null_percentage=10.0)
        result = check.validate(sample_data, "test_table")
        
        assert result.status == "failed"
        assert result.metric_value == 20.0
        assert result.threshold == 10.0
    
    def test_completeness_check_empty_dataframe(self, spark_session):
        """Test completeness check with empty DataFrame"""
        schema = StructType([StructField("test_col", StringType(), True)])
        empty_df = spark_session.createDataFrame([], schema)
        
        check = CompletenessCheck("test_col", max_null_percentage=0.0)
        result = check.validate(empty_df, "empty_table")
        
        assert result.status == "failed"
        assert result.metric_value == 100.0
        assert "empty" in result.message.lower()


class TestUniquenessCheck:
    """Test UniquenessCheck class"""
    
    @pytest.fixture
    def spark_session(self):
        return SparkSession.builder.appName("test").getOrCreate()
    
    @pytest.fixture
    def sample_data_with_duplicates(self, spark_session):
        """Create sample data with duplicates"""
        schema = StructType([
            StructField("id", IntegerType(), True),
            StructField("category", StringType(), True)
        ])
        
        data = [
            (1, "A"),
            (2, "B"),
            (3, "A"),  # Duplicate category
            (4, "C"),
            (1, "D")   # Duplicate id
        ]
        
        return spark_session.createDataFrame(data, schema)
    
    def test_uniqueness_check_single_column_with_duplicates(self, sample_data_with_duplicates):
        """Test uniqueness check on single column with duplicates"""
        check = UniquenessCheck(["id"])
        result = check.validate(sample_data_with_duplicates, "test_table")
        
        assert result.status == "warning"
        assert result.metric_value == 20.0  # 1 duplicate out of 5 records = 20%
        assert "1 duplicates" in result.message
    
    def test_uniqueness_check_multiple_columns(self, sample_data_with_duplicates):
        """Test uniqueness check on multiple columns"""
        check = UniquenessCheck(["id", "category"])
        result = check.validate(sample_data_with_duplicates, "test_table")
        
        assert result.status == "passed"  # No duplicate combinations
        assert result.metric_value == 0.0
    
    def test_uniqueness_check_no_duplicates(self, spark_session):
        """Test uniqueness check with no duplicates"""
        schema = StructType([StructField("unique_id", IntegerType(), True)])
        data = [(1,), (2,), (3,), (4,), (5,)]
        df = spark_session.createDataFrame(data, schema)
        
        check = UniquenessCheck(["unique_id"])
        result = check.validate(df, "test_table")
        
        assert result.status == "passed"
        assert result.metric_value == 0.0


class TestRangeCheck:
    """Test RangeCheck class"""
    
    @pytest.fixture
    def spark_session(self):
        return SparkSession.builder.appName("test").getOrCreate()
    
    @pytest.fixture
    def sample_numeric_data(self, spark_session):
        """Create sample numeric data"""
        schema = StructType([
            StructField("score", DoubleType(), True),
            StructField("age", IntegerType(), True)
        ])
        
        data = [
            (85.5, 25),
            (92.0, 30),
            (78.5, 22),
            (105.0, 35),  # Score out of range
            (88.0, -5),   # Age out of range
            (90.0, 28)
        ]
        
        return spark_session.createDataFrame(data, schema)
    
    def test_range_check_within_bounds(self, sample_numeric_data):
        """Test range check with values within bounds"""
        check = RangeCheck("age", min_value=18, max_value=65)
        result = check.validate(sample_numeric_data, "test_table")
        
        assert result.status == "warning"  # One value (-5) is out of range
        assert result.metric_value > 0
    
    def test_range_check_min_only(self, sample_numeric_data):
        """Test range check with minimum value only"""
        check = RangeCheck("score", min_value=80.0)
        result = check.validate(sample_numeric_data, "test_table")
        
        assert result.status == "warning"  # One value (78.5) is below minimum
    
    def test_range_check_max_only(self, sample_numeric_data):
        """Test range check with maximum value only"""
        check = RangeCheck("score", max_value=100.0)
        result = check.validate(sample_numeric_data, "test_table")
        
        assert result.status == "warning"  # One value (105.0) is above maximum
    
    def test_range_check_all_within_range(self, spark_session):
        """Test range check with all values within range"""
        schema = StructType([StructField("value", DoubleType(), True)])
        data = [(1.0,), (2.0,), (3.0,), (4.0,), (5.0,)]
        df = spark_session.createDataFrame(data, schema)
        
        check = RangeCheck("value", min_value=0.0, max_value=10.0)
        result = check.validate(df, "test_table")
        
        assert result.status == "passed"
        assert result.metric_value == 0.0


class TestFreshnessCheck:
    """Test FreshnessCheck class"""
    
    @pytest.fixture
    def spark_session(self):
        return SparkSession.builder.appName("test").getOrCreate()
    
    def test_freshness_check_recent_data(self, spark_session):
        """Test freshness check with recent data"""
        schema = StructType([StructField("date", DateType(), True)])
        today = datetime.now().date()
        data = [(today,), (today - timedelta(days=1),)]
        df = spark_session.createDataFrame(data, schema)
        
        check = FreshnessCheck("date", max_age_days=2)
        result = check.validate(df, "test_table")
        
        assert result.status == "passed"
        assert result.metric_value <= 2
    
    def test_freshness_check_stale_data(self, spark_session):
        """Test freshness check with stale data"""
        schema = StructType([StructField("date", DateType(), True)])
        old_date = datetime.now().date() - timedelta(days=10)
        data = [(old_date,)]
        df = spark_session.createDataFrame(data, schema)
        
        check = FreshnessCheck("date", max_age_days=5)
        result = check.validate(df, "test_table")
        
        assert result.status == "warning"
        assert result.metric_value > 5
    
    def test_freshness_check_no_dates(self, spark_session):
        """Test freshness check with no valid dates"""
        schema = StructType([StructField("date", DateType(), True)])
        data = [(None,), (None,)]
        df = spark_session.createDataFrame(data, schema)
        
        check = FreshnessCheck("date", max_age_days=1)
        result = check.validate(df, "test_table")
        
        assert result.status == "failed"
        assert "no valid dates" in result.message.lower()


class TestConsistencyCheck:
    """Test ConsistencyCheck class"""
    
    @pytest.fixture
    def spark_session(self):
        return SparkSession.builder.appName("test").getOrCreate()
    
    def test_consistency_check_passing(self, spark_session):
        """Test consistency check that passes"""
        def validation_func(df):
            # Check that all values are positive
            negative_count = df.filter(col("value") < 0).count()
            total_count = df.count()
            is_valid = negative_count == 0
            message = f"Found {negative_count} negative values"
            metric = (negative_count / total_count) * 100 if total_count > 0 else 0
            return is_valid, message, metric
        
        schema = StructType([StructField("value", DoubleType(), True)])
        data = [(1.0,), (2.0,), (3.0,)]
        df = spark_session.createDataFrame(data, schema)
        
        check = ConsistencyCheck("positive_values", validation_func)
        result = check.validate(df, "test_table")
        
        assert result.status == "passed"
        assert result.metric_value == 0.0
    
    def test_consistency_check_failing(self, spark_session):
        """Test consistency check that fails"""
        def validation_func(df):
            negative_count = df.filter(col("value") < 0).count()
            total_count = df.count()
            is_valid = negative_count == 0
            message = f"Found {negative_count} negative values"
            metric = (negative_count / total_count) * 100 if total_count > 0 else 0
            return is_valid, message, metric
        
        schema = StructType([StructField("value", DoubleType(), True)])
        data = [(1.0,), (-2.0,), (3.0,)]  # One negative value
        df = spark_session.createDataFrame(data, schema)
        
        check = ConsistencyCheck("positive_values", validation_func)
        result = check.validate(df, "test_table")
        
        assert result.status == "warning"
        assert result.metric_value > 0
        assert "1 negative values" in result.message
    
    def test_consistency_check_exception(self, spark_session):
        """Test consistency check that raises an exception"""
        def failing_validation_func(df):
            raise ValueError("Test exception")
        
        schema = StructType([StructField("value", DoubleType(), True)])
        data = [(1.0,)]
        df = spark_session.createDataFrame(data, schema)
        
        check = ConsistencyCheck("failing_check", failing_validation_func)
        result = check.validate(df, "test_table")
        
        assert result.status == "failed"
        assert result.severity == ValidationSeverity.ERROR
        assert "Test exception" in result.message


class TestDataQualityValidator:
    """Test DataQualityValidator class"""
    
    @pytest.fixture
    def mock_spark(self):
        """Create a mock Spark session"""
        return Mock(spec=SparkSession)
    
    @pytest.fixture
    def mock_config(self):
        """Create a mock configuration"""
        config = Mock()
        config.get_table_name.return_value = "catalog.schema.table"
        return config
    
    @patch('data_engineering.data_quality.get_config')
    @patch('data_engineering.data_quality.get_logger')
    def test_validator_initialization(self, mock_get_logger, mock_get_config, mock_spark):
        """Test DataQualityValidator initialization"""
        mock_get_config.return_value = Mock()
        mock_get_logger.return_value = Mock()
        
        validator = DataQualityValidator(mock_spark)
        
        assert validator.spark == mock_spark
        assert validator.checks is not None
        assert isinstance(validator.checks, dict)
    
    @patch('data_engineering.data_quality.get_config')
    @patch('data_engineering.data_quality.get_logger')
    def test_add_custom_check(self, mock_get_logger, mock_get_config, mock_spark):
        """Test adding a custom check"""
        mock_get_config.return_value = Mock()
        mock_get_logger.return_value = Mock()
        
        validator = DataQualityValidator(mock_spark)
        custom_check = CompletenessCheck("custom_column")
        
        validator.add_check("test_table", custom_check)
        
        assert "test_table" in validator.checks
        assert custom_check in validator.checks["test_table"]
    
    def test_generate_quality_report_empty_results(self):
        """Test generating quality report with empty results"""
        with patch('data_engineering.data_quality.get_config'), \
             patch('data_engineering.data_quality.get_logger'):
            
            validator = DataQualityValidator(Mock())
            report = validator.generate_quality_report({})
            
            assert report['summary']['tables_validated'] == 0
            assert report['summary']['total_checks'] == 0
            assert report['summary']['passed'] == 0
            assert report['summary']['failed'] == 0
            assert report['summary']['warnings'] == 0
            assert report['summary']['critical_issues'] == 0
    
    def test_generate_quality_report_with_results(self):
        """Test generating quality report with actual results"""
        with patch('data_engineering.data_quality.get_config'), \
             patch('data_engineering.data_quality.get_logger'):
            
            validator = DataQualityValidator(Mock())
            
            # Create mock validation results
            results = {
                'table1': [
                    ValidationResult(
                        check_name="check1",
                        table_name="table1",
                        column_name="col1",
                        severity=ValidationSeverity.ERROR,
                        status="passed",
                        message="Test passed"
                    ),
                    ValidationResult(
                        check_name="check2",
                        table_name="table1",
                        column_name="col2",
                        severity=ValidationSeverity.WARNING,
                        status="failed",
                        message="Test failed"
                    )
                ]
            }
            
            report = validator.generate_quality_report(results)
            
            assert report['summary']['tables_validated'] == 1
            assert report['summary']['total_checks'] == 2
            assert report['summary']['passed'] == 1
            assert report['summary']['failed'] == 1
            assert report['summary']['warnings'] == 0
            assert 'table1' in report['table_details']


class TestDataDriftDetector:
    """Test DataDriftDetector class"""
    
    @pytest.fixture
    def mock_spark(self):
        return Mock(spec=SparkSession)
    
    @pytest.fixture
    def sample_dataframes(self, mock_spark):
        """Create sample DataFrames for drift testing"""
        # Mock DataFrames with different distributions
        reference_df = Mock(spec=DataFrame)
        current_df = Mock(spec=DataFrame)
        
        # Mock the agg operations for statistical calculations
        reference_stats = Mock()
        reference_stats.collect.return_value = [
            Mock(mean=10.0, std=2.0, min=5.0, max=15.0)
        ]
        reference_df.select.return_value.collect.return_value = [reference_stats]
        
        current_stats = Mock()
        current_stats.collect.return_value = [
            Mock(mean=12.0, std=3.0, min=6.0, max=18.0)
        ]
        current_df.select.return_value.collect.return_value = [current_stats]
        
        return reference_df, current_df
    
    @patch('data_engineering.data_quality.get_config')
    @patch('data_engineering.data_quality.get_logger')
    def test_drift_detector_initialization(self, mock_get_logger, mock_get_config, mock_spark):
        """Test DataDriftDetector initialization"""
        mock_get_config.return_value = Mock()
        mock_get_logger.return_value = Mock()
        
        detector = DataDriftDetector(mock_spark)
        
        assert detector.spark == mock_spark
        assert detector.config is not None
        assert detector.logger is not None


# Integration Tests
class TestDataQualityIntegration:
    """Integration tests for the complete data quality pipeline"""
    
    @pytest.fixture
    def spark_session(self):
        return SparkSession.builder.appName("integration_test").getOrCreate()
    
    @pytest.fixture
    def sample_sales_data(self, spark_session):
        """Create sample sales data similar to Favorita dataset"""
        schema = StructType([
            StructField("date", DateType(), True),
            StructField("store_nbr", IntegerType(), True),
            StructField("family", StringType(), True),
            StructField("sales", DoubleType(), True),
            StructField("onpromotion", IntegerType(), True)
        ])
        
        data = [
            (datetime(2023, 1, 1).date(), 1, "GROCERY I", 100.0, 0),
            (datetime(2023, 1, 2).date(), 1, "GROCERY I", 150.0, 1),
            (datetime(2023, 1, 3).date(), 2, "BEVERAGES", 75.0, 0),
            (datetime(2023, 1, 4).date(), 2, "BEVERAGES", None, 0),  # Null sales
            (datetime(2023, 1, 5).date(), 3, "CLEANING", -10.0, 0),  # Negative sales
        ]
        
        return spark_session.createDataFrame(data, schema)
    
    @patch('data_engineering.data_quality.get_config')
    @patch('data_engineering.data_quality.get_logger')
    def test_end_to_end_validation(self, mock_get_logger, mock_get_config, sample_sales_data):
        """Test end-to-end data quality validation"""
        # Setup mocks
        mock_config = Mock()
        mock_config.get_table_name.return_value = "test.schema.train_set"
        mock_get_config.return_value = mock_config
        mock_get_logger.return_value = Mock()
        
        # Create validator
        validator = DataQualityValidator(sample_sales_data.sql_ctx.sparkSession)
        
        # Run validation on the sample data
        results = validator.validate_table("train_set", sample_sales_data)
        
        # Verify results
        assert len(results) > 0
        
        # Check that we have different types of validation results
        statuses = [result.status for result in results]
        assert "passed" in statuses or "failed" in statuses or "warning" in statuses
        
        # Generate report
        report = validator.generate_quality_report({"train_set": results})
        
        assert report['summary']['tables_validated'] == 1
        assert report['summary']['total_checks'] > 0
        assert 'train_set' in report['table_details']


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])