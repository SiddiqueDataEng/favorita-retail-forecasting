"""
Data Quality Framework for Favorita Retail Forecasting Platform

This module provides comprehensive data quality validation, monitoring,
and alerting capabilities for ensuring data integrity throughout the pipeline.
"""

import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import numpy as np

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, count, sum as spark_sum, avg, stddev, min as spark_min, 
    max as spark_max, isnan, isnull, when, desc, asc
)
from pyspark.sql.types import NumericType, StringType, DateType, TimestampType

from ..utils.config_manager import get_config
from ..utils.logging_utils import get_logger, log_execution_time, log_operation


class ValidationSeverity(Enum):
    """Severity levels for data quality issues"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class ValidationResult:
    """Result of a data quality validation check"""
    check_name: str
    table_name: str
    column_name: Optional[str]
    severity: ValidationSeverity
    status: str  # "passed", "failed", "warning"
    message: str
    metric_value: Optional[float] = None
    threshold: Optional[float] = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class DataQualityCheck:
    """Base class for data quality checks"""
    
    def __init__(self, name: str, severity: ValidationSeverity = ValidationSeverity.ERROR):
        self.name = name
        self.severity = severity
    
    def validate(self, df: DataFrame, **kwargs) -> ValidationResult:
        """Execute the validation check"""
        raise NotImplementedError("Subclasses must implement validate method")


class CompletenessCheck(DataQualityCheck):
    """Check for missing/null values in critical columns"""
    
    def __init__(self, column: str, max_null_percentage: float = 0.0, 
                 severity: ValidationSeverity = ValidationSeverity.ERROR):
        super().__init__(f"completeness_{column}", severity)
        self.column = column
        self.max_null_percentage = max_null_percentage
    
    def validate(self, df: DataFrame, table_name: str = "unknown") -> ValidationResult:
        total_count = df.count()
        if total_count == 0:
            return ValidationResult(
                check_name=self.name,
                table_name=table_name,
                column_name=self.column,
                severity=self.severity,
                status="failed",
                message="Table is empty",
                metric_value=100.0,
                threshold=self.max_null_percentage
            )
        
        null_count = df.filter(col(self.column).isNull() | isnan(col(self.column))).count()
        null_percentage = (null_count / total_count) * 100
        
        status = "passed" if null_percentage <= self.max_null_percentage else "failed"
        
        return ValidationResult(
            check_name=self.name,
            table_name=table_name,
            column_name=self.column,
            severity=self.severity,
            status=status,
            message=f"Null percentage: {null_percentage:.2f}% (threshold: {self.max_null_percentage}%)",
            metric_value=null_percentage,
            threshold=self.max_null_percentage
        )


class UniquenessCheck(DataQualityCheck):
    """Check for duplicate values in columns that should be unique"""
    
    def __init__(self, columns: List[str], severity: ValidationSeverity = ValidationSeverity.WARNING):
        column_str = "_".join(columns)
        super().__init__(f"uniqueness_{column_str}", severity)
        self.columns = columns
    
    def validate(self, df: DataFrame, table_name: str = "unknown") -> ValidationResult:
        total_count = df.count()
        distinct_count = df.select(*self.columns).distinct().count()
        
        duplicate_count = total_count - distinct_count
        duplicate_percentage = (duplicate_count / total_count) * 100 if total_count > 0 else 0
        
        status = "passed" if duplicate_count == 0 else "warning"
        
        return ValidationResult(
            check_name=self.name,
            table_name=table_name,
            column_name=",".join(self.columns),
            severity=self.severity,
            status=status,
            message=f"Found {duplicate_count} duplicates ({duplicate_percentage:.2f}%)",
            metric_value=duplicate_percentage
        )


class RangeCheck(DataQualityCheck):
    """Check if numeric values fall within expected ranges"""
    
    def __init__(self, column: str, min_value: Optional[float] = None, 
                 max_value: Optional[float] = None, 
                 severity: ValidationSeverity = ValidationSeverity.WARNING):
        super().__init__(f"range_{column}", severity)
        self.column = column
        self.min_value = min_value
        self.max_value = max_value
    
    def validate(self, df: DataFrame, table_name: str = "unknown") -> ValidationResult:
        total_count = df.count()
        if total_count == 0:
            return ValidationResult(
                check_name=self.name,
                table_name=table_name,
                column_name=self.column,
                severity=self.severity,
                status="failed",
                message="Table is empty"
            )
        
        # Build filter condition
        filter_condition = col(self.column).isNotNull()
        
        if self.min_value is not None:
            filter_condition = filter_condition & (col(self.column) >= self.min_value)
        
        if self.max_value is not None:
            filter_condition = filter_condition & (col(self.column) <= self.max_value)
        
        valid_count = df.filter(filter_condition).count()
        invalid_count = total_count - valid_count
        invalid_percentage = (invalid_count / total_count) * 100
        
        status = "passed" if invalid_count == 0 else "warning"
        
        range_str = f"[{self.min_value}, {self.max_value}]"
        
        return ValidationResult(
            check_name=self.name,
            table_name=table_name,
            column_name=self.column,
            severity=self.severity,
            status=status,
            message=f"{invalid_count} values outside range {range_str} ({invalid_percentage:.2f}%)",
            metric_value=invalid_percentage
        )


class FreshnessCheck(DataQualityCheck):
    """Check if data is fresh (recent) based on a date column"""
    
    def __init__(self, date_column: str, max_age_days: int = 1,
                 severity: ValidationSeverity = ValidationSeverity.WARNING):
        super().__init__(f"freshness_{date_column}", severity)
        self.date_column = date_column
        self.max_age_days = max_age_days
    
    def validate(self, df: DataFrame, table_name: str = "unknown") -> ValidationResult:
        if df.count() == 0:
            return ValidationResult(
                check_name=self.name,
                table_name=table_name,
                column_name=self.date_column,
                severity=self.severity,
                status="failed",
                message="Table is empty"
            )
        
        # Get the maximum date in the dataset
        max_date_row = df.agg(spark_max(col(self.date_column)).alias("max_date")).collect()[0]
        max_date = max_date_row["max_date"]
        
        if max_date is None:
            return ValidationResult(
                check_name=self.name,
                table_name=table_name,
                column_name=self.date_column,
                severity=self.severity,
                status="failed",
                message="No valid dates found"
            )
        
        # Calculate age in days
        current_date = datetime.now().date()
        if hasattr(max_date, 'date'):
            max_date = max_date.date()
        
        age_days = (current_date - max_date).days
        
        status = "passed" if age_days <= self.max_age_days else "warning"
        
        return ValidationResult(
            check_name=self.name,
            table_name=table_name,
            column_name=self.date_column,
            severity=self.severity,
            status=status,
            message=f"Data is {age_days} days old (threshold: {self.max_age_days} days)",
            metric_value=age_days,
            threshold=self.max_age_days
        )


class ConsistencyCheck(DataQualityCheck):
    """Check for consistency between related columns or tables"""
    
    def __init__(self, name: str, validation_func: Callable[[DataFrame], Tuple[bool, str, float]],
                 severity: ValidationSeverity = ValidationSeverity.WARNING):
        super().__init__(f"consistency_{name}", severity)
        self.validation_func = validation_func
    
    def validate(self, df: DataFrame, table_name: str = "unknown") -> ValidationResult:
        try:
            is_valid, message, metric_value = self.validation_func(df)
            status = "passed" if is_valid else "warning"
            
            return ValidationResult(
                check_name=self.name,
                table_name=table_name,
                column_name=None,
                severity=self.severity,
                status=status,
                message=message,
                metric_value=metric_value
            )
        except Exception as e:
            return ValidationResult(
                check_name=self.name,
                table_name=table_name,
                column_name=None,
                severity=ValidationSeverity.ERROR,
                status="failed",
                message=f"Consistency check failed: {str(e)}"
            )


class DataQualityValidator:
    """
    Main data quality validation engine that orchestrates all quality checks.
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.config = get_config()
        self.logger = get_logger(__name__)
        self.checks = {}
        self._setup_default_checks()
    
    def _setup_default_checks(self):
        """Setup default data quality checks for Favorita dataset"""
        
        # Train set checks
        self.checks['train_set'] = [
            CompletenessCheck('date', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            CompletenessCheck('store_nbr', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            CompletenessCheck('family', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            CompletenessCheck('sales', max_null_percentage=0.1, severity=ValidationSeverity.ERROR),
            RangeCheck('sales', min_value=0.0, severity=ValidationSeverity.WARNING),
            RangeCheck('store_nbr', min_value=1, max_value=54, severity=ValidationSeverity.ERROR),
            UniquenessCheck(['date', 'store_nbr', 'family'], severity=ValidationSeverity.ERROR),
            FreshnessCheck('date', max_age_days=365, severity=ValidationSeverity.INFO)
        ]
        
        # Test set checks
        self.checks['test_set'] = [
            CompletenessCheck('date', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            CompletenessCheck('store_nbr', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            CompletenessCheck('family', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            RangeCheck('store_nbr', min_value=1, max_value=54, severity=ValidationSeverity.ERROR),
            UniquenessCheck(['date', 'store_nbr', 'family'], severity=ValidationSeverity.ERROR)
        ]
        
        # Stores checks
        self.checks['stores'] = [
            CompletenessCheck('store_nbr', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            CompletenessCheck('city', max_null_percentage=0.0, severity=ValidationSeverity.ERROR),
            CompletenessCheck('state', max_null_percentage=0.0, severity=ValidationSeverity.ERROR),
            CompletenessCheck('type', max_null_percentage=0.0, severity=ValidationSeverity.ERROR),
            UniquenessCheck(['store_nbr'], severity=ValidationSeverity.CRITICAL),
            RangeCheck('store_nbr', min_value=1, max_value=54, severity=ValidationSeverity.ERROR)
        ]
        
        # Oil prices checks
        self.checks['oil_prices'] = [
            CompletenessCheck('date', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            RangeCheck('dcoilwtico', min_value=0.0, max_value=200.0, severity=ValidationSeverity.WARNING),
            UniquenessCheck(['date'], severity=ValidationSeverity.ERROR),
            FreshnessCheck('date', max_age_days=30, severity=ValidationSeverity.WARNING)
        ]
        
        # Holidays events checks
        self.checks['holidays_events'] = [
            CompletenessCheck('date', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            CompletenessCheck('type', max_null_percentage=0.0, severity=ValidationSeverity.ERROR),
            CompletenessCheck('locale', max_null_percentage=0.0, severity=ValidationSeverity.ERROR),
            FreshnessCheck('date', max_age_days=365, severity=ValidationSeverity.INFO)
        ]
        
        # Transactions checks
        self.checks['transactions'] = [
            CompletenessCheck('date', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            CompletenessCheck('store_nbr', max_null_percentage=0.0, severity=ValidationSeverity.CRITICAL),
            CompletenessCheck('transactions', max_null_percentage=0.1, severity=ValidationSeverity.ERROR),
            RangeCheck('transactions', min_value=0, severity=ValidationSeverity.WARNING),
            RangeCheck('store_nbr', min_value=1, max_value=54, severity=ValidationSeverity.ERROR),
            UniquenessCheck(['date', 'store_nbr'], severity=ValidationSeverity.ERROR)
        ]
    
    def add_check(self, table_name: str, check: DataQualityCheck):
        """Add a custom data quality check for a table"""
        if table_name not in self.checks:
            self.checks[table_name] = []
        self.checks[table_name].append(check)
    
    @log_execution_time
    def validate_table(self, table_name: str, df: Optional[DataFrame] = None) -> List[ValidationResult]:
        """
        Validate a single table against all configured checks.
        
        Args:
            table_name: Name of the table to validate
            df: DataFrame to validate (if None, will load from catalog)
            
        Returns:
            List of validation results
        """
        with log_operation("table_validation", self.logger, table_name=table_name) as op_data:
            
            # Load DataFrame if not provided
            if df is None:
                full_table_name = self.config.get_table_name(table_name)
                try:
                    df = self.spark.table(full_table_name)
                except Exception as e:
                    self.logger.error(f"Could not load table {full_table_name}: {e}")
                    return [ValidationResult(
                        check_name="table_load",
                        table_name=table_name,
                        column_name=None,
                        severity=ValidationSeverity.CRITICAL,
                        status="failed",
                        message=f"Could not load table: {str(e)}"
                    )]
            
            # Get checks for this table
            table_checks = self.checks.get(table_name, [])
            if not table_checks:
                self.logger.warning(f"No quality checks configured for table: {table_name}")
                return []
            
            # Run all checks
            results = []
            for check in table_checks:
                try:
                    result = check.validate(df, table_name)
                    results.append(result)
                    
                    # Log result
                    log_level = {
                        "passed": "info",
                        "warning": "warning", 
                        "failed": "error"
                    }.get(result.status, "info")
                    
                    getattr(self.logger, log_level)(
                        f"Quality check {result.check_name}: {result.status} - {result.message}"
                    )
                    
                except Exception as e:
                    error_result = ValidationResult(
                        check_name=check.name,
                        table_name=table_name,
                        column_name=None,
                        severity=ValidationSeverity.ERROR,
                        status="failed",
                        message=f"Check execution failed: {str(e)}"
                    )
                    results.append(error_result)
                    self.logger.error(f"Quality check {check.name} failed: {e}")
            
            # Update operation data
            op_data.update({
                'checks_run': len(results),
                'checks_passed': len([r for r in results if r.status == "passed"]),
                'checks_failed': len([r for r in results if r.status == "failed"]),
                'checks_warning': len([r for r in results if r.status == "warning"])
            })
            
            return results
    
    @log_execution_time
    def validate_all_tables(self) -> Dict[str, List[ValidationResult]]:
        """
        Validate all configured tables.
        
        Returns:
            Dictionary mapping table names to validation results
        """
        with log_operation("all_tables_validation", self.logger) as op_data:
            
            all_results = {}
            total_checks = 0
            total_passed = 0
            total_failed = 0
            total_warnings = 0
            
            for table_name in self.checks.keys():
                self.logger.info(f"Validating table: {table_name}")
                results = self.validate_table(table_name)
                all_results[table_name] = results
                
                # Aggregate statistics
                total_checks += len(results)
                total_passed += len([r for r in results if r.status == "passed"])
                total_failed += len([r for r in results if r.status == "failed"])
                total_warnings += len([r for r in results if r.status == "warning"])
            
            # Update operation data
            op_data.update({
                'tables_validated': len(all_results),
                'total_checks': total_checks,
                'total_passed': total_passed,
                'total_failed': total_failed,
                'total_warnings': total_warnings
            })
            
            self.logger.info(
                f"Validation completed: {total_checks} checks, "
                f"{total_passed} passed, {total_failed} failed, {total_warnings} warnings"
            )
            
            return all_results
    
    def generate_quality_report(self, results: Dict[str, List[ValidationResult]]) -> Dict[str, Any]:
        """
        Generate a comprehensive data quality report.
        
        Args:
            results: Validation results from validate_all_tables()
            
        Returns:
            Dictionary containing the quality report
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'summary': {
                'tables_validated': len(results),
                'total_checks': 0,
                'passed': 0,
                'failed': 0,
                'warnings': 0,
                'critical_issues': 0
            },
            'table_details': {},
            'critical_issues': [],
            'recommendations': []
        }
        
        for table_name, table_results in results.items():
            table_summary = {
                'total_checks': len(table_results),
                'passed': 0,
                'failed': 0,
                'warnings': 0,
                'critical_issues': 0,
                'checks': []
            }
            
            for result in table_results:
                # Update counters
                report['summary']['total_checks'] += 1
                table_summary['total_checks'] += 1
                
                if result.status == 'passed':
                    report['summary']['passed'] += 1
                    table_summary['passed'] += 1
                elif result.status == 'failed':
                    report['summary']['failed'] += 1
                    table_summary['failed'] += 1
                elif result.status == 'warning':
                    report['summary']['warnings'] += 1
                    table_summary['warnings'] += 1
                
                if result.severity == ValidationSeverity.CRITICAL:
                    report['summary']['critical_issues'] += 1
                    table_summary['critical_issues'] += 1
                    report['critical_issues'].append({
                        'table': table_name,
                        'check': result.check_name,
                        'message': result.message
                    })
                
                # Add check details
                table_summary['checks'].append({
                    'name': result.check_name,
                    'column': result.column_name,
                    'status': result.status,
                    'severity': result.severity.value,
                    'message': result.message,
                    'metric_value': result.metric_value,
                    'threshold': result.threshold
                })
            
            report['table_details'][table_name] = table_summary
        
        # Generate recommendations
        if report['summary']['critical_issues'] > 0:
            report['recommendations'].append(
                "Address critical data quality issues immediately before proceeding with model training"
            )
        
        if report['summary']['failed'] > 0:
            report['recommendations'].append(
                "Review and fix failed data quality checks to improve model performance"
            )
        
        if report['summary']['warnings'] > 0:
            report['recommendations'].append(
                "Consider investigating warning-level issues for potential data improvements"
            )
        
        return report
    
    def save_quality_report(self, report: Dict[str, Any], output_path: str):
        """Save quality report to a file"""
        import json
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"Quality report saved to: {output_path}")


class DataDriftDetector:
    """
    Detect data drift by comparing current data with reference data.
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.config = get_config()
        self.logger = get_logger(__name__)
    
    @log_execution_time
    def detect_statistical_drift(self, current_df: DataFrame, reference_df: DataFrame,
                                numerical_columns: List[str], 
                                categorical_columns: List[str] = None) -> Dict[str, Any]:
        """
        Detect statistical drift in numerical and categorical columns.
        
        Args:
            current_df: Current dataset
            reference_df: Reference dataset (e.g., training data)
            numerical_columns: List of numerical columns to check
            categorical_columns: List of categorical columns to check
            
        Returns:
            Dictionary with drift detection results
        """
        drift_results = {
            'timestamp': datetime.now().isoformat(),
            'numerical_drift': {},
            'categorical_drift': {},
            'overall_drift_score': 0.0
        }
        
        # Detect drift in numerical columns
        for col_name in numerical_columns:
            if col_name in current_df.columns and col_name in reference_df.columns:
                drift_score = self._calculate_numerical_drift(
                    current_df, reference_df, col_name
                )
                drift_results['numerical_drift'][col_name] = drift_score
        
        # Detect drift in categorical columns
        if categorical_columns:
            for col_name in categorical_columns:
                if col_name in current_df.columns and col_name in reference_df.columns:
                    drift_score = self._calculate_categorical_drift(
                        current_df, reference_df, col_name
                    )
                    drift_results['categorical_drift'][col_name] = drift_score
        
        # Calculate overall drift score
        all_scores = list(drift_results['numerical_drift'].values()) + \
                    list(drift_results['categorical_drift'].values())
        
        if all_scores:
            drift_results['overall_drift_score'] = np.mean(all_scores)
        
        return drift_results
    
    def _calculate_numerical_drift(self, current_df: DataFrame, reference_df: DataFrame, 
                                  column: str) -> float:
        """Calculate drift score for numerical columns using statistical tests"""
        
        # Get basic statistics for both datasets
        current_stats = current_df.select(
            avg(col(column)).alias('mean'),
            stddev(col(column)).alias('std'),
            spark_min(col(column)).alias('min'),
            spark_max(col(column)).alias('max')
        ).collect()[0]
        
        reference_stats = reference_df.select(
            avg(col(column)).alias('mean'),
            stddev(col(column)).alias('std'),
            spark_min(col(column)).alias('min'),
            spark_max(col(column)).alias('max')
        ).collect()[0]
        
        # Calculate normalized differences
        mean_diff = abs(current_stats['mean'] - reference_stats['mean']) / reference_stats['std'] if reference_stats['std'] > 0 else 0
        std_diff = abs(current_stats['std'] - reference_stats['std']) / reference_stats['std'] if reference_stats['std'] > 0 else 0
        
        # Simple drift score (can be enhanced with KS test, etc.)
        drift_score = (mean_diff + std_diff) / 2
        
        return min(drift_score, 1.0)  # Cap at 1.0
    
    def _calculate_categorical_drift(self, current_df: DataFrame, reference_df: DataFrame,
                                   column: str) -> float:
        """Calculate drift score for categorical columns using distribution comparison"""
        
        # Get value distributions
        current_dist = current_df.groupBy(column).count().collect()
        reference_dist = reference_df.groupBy(column).count().collect()
        
        # Convert to dictionaries
        current_dict = {row[column]: row['count'] for row in current_dist}
        reference_dict = {row[column]: row['count'] for row in reference_dist}
        
        # Normalize distributions
        current_total = sum(current_dict.values())
        reference_total = sum(reference_dict.values())
        
        current_probs = {k: v/current_total for k, v in current_dict.items()}
        reference_probs = {k: v/reference_total for k, v in reference_dict.items()}
        
        # Calculate Jensen-Shannon divergence (simplified)
        all_keys = set(current_probs.keys()) | set(reference_probs.keys())
        
        js_divergence = 0.0
        for key in all_keys:
            p = current_probs.get(key, 0)
            q = reference_probs.get(key, 0)
            
            if p > 0 and q > 0:
                m = (p + q) / 2
                js_divergence += 0.5 * (p * np.log2(p/m) + q * np.log2(q/m))
        
        return min(js_divergence, 1.0)  # Cap at 1.0