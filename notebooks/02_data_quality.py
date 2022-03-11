# Databricks notebook source
# MAGIC %md
# MAGIC # Favorita Retail Forecasting - Comprehensive Data Quality Validation
# MAGIC 
# MAGIC This notebook performs comprehensive data quality validation on the Favorita dataset,
# MAGIC including completeness checks, consistency validation, data drift detection, and
# MAGIC automated quality reporting with recommendations.
# MAGIC 
# MAGIC ## Validation Areas:
# MAGIC 1. Data completeness and null value analysis
# MAGIC 2. Data type and range validation
# MAGIC 3. Referential integrity checks
# MAGIC 4. Business logic validation
# MAGIC 5. Data drift detection
# MAGIC 6. Anomaly detection
# MAGIC 7. Quality scoring and recommendations

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup and Imports

# COMMAND ----------

import sys
import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add src directory to Python path
sys.path.append('/Workspace/favorita-retail-forecasting/src')

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, sum as spark_sum, avg, max as spark_max, min as spark_min,
    stddev, when, isnan, isnull, desc, asc, datediff, dayofweek, month,
    year, size, collect_list, countDistinct, approx_count_distinct
)

# Import our custom modules
from utils.config_manager import get_config
from utils.logging_utils import get_logger, log_operation
from data_engineering.data_quality import (
    DataQualityValidator, CompletenessCheck, UniquenessCheck, 
    RangeCheck, FreshnessCheck, ConsistencyCheck, DataDriftDetector,
    ValidationSeverity
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Initialize Configuration and Logging

# COMMAND ----------

# Initialize configuration and logging
config = get_config()
logger = get_logger(__name__)

logger.info("Starting comprehensive data quality validation")

# Get database configuration
db_config = config.get_database_config()
print(f"Validating data in: {db_config.catalog}.{db_config.schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Load Data Tables

# COMMAND ----------

print("📊 Loading data tables for validation...")

# Load all tables
tables = {}
table_names = ['train_set', 'test_set', 'stores', 'oil_prices', 'holidays_events', 'transactions']

for table_name in table_names:
    try:
        full_table_name = config.get_table_name(table_name)
        df = spark.table(full_table_name)
        tables[table_name] = df
        
        row_count = df.count()
        col_count = len(df.columns)
        print(f"✅ {table_name}: {row_count:,} rows, {col_count} columns")
        
    except Exception as e:
        print(f"❌ Failed to load {table_name}: {e}")
        logger.error(f"Failed to load table {table_name}: {e}")

print(f"\n📋 Loaded {len(tables)} tables for validation")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Basic Data Profiling

# COMMAND ----------

print("🔍 Performing basic data profiling...")

def profile_table(df, table_name):
    """Generate basic profile for a table"""
    print(f"\n📊 Profile for {table_name}:")
    
    # Basic statistics
    row_count = df.count()
    col_count = len(df.columns)
    print(f"   Dimensions: {row_count:,} rows × {col_count} columns")
    
    # Column information
    print(f"   Columns: {', '.join(df.columns)}")
    
    # Null counts
    null_counts = {}
    for col_name in df.columns:
        null_count = df.filter(col(col_name).isNull() | isnan(col(col_name))).count()
        null_pct = (null_count / row_count) * 100 if row_count > 0 else 0
        null_counts[col_name] = {'count': null_count, 'percentage': null_pct}
        
        if null_pct > 0:
            print(f"   ⚠️  {col_name}: {null_count:,} nulls ({null_pct:.2f}%)")
    
    # Date range for tables with date columns
    if 'date' in df.columns:
        date_range = df.agg(
            spark_min('date').alias('min_date'),
            spark_max('date').alias('max_date')
        ).collect()[0]
        print(f"   📅 Date range: {date_range['min_date']} to {date_range['max_date']}")
    
    return {
        'row_count': row_count,
        'column_count': col_count,
        'null_counts': null_counts
    }

# Profile all tables
table_profiles = {}
for table_name, df in tables.items():
    table_profiles[table_name] = profile_table(df, table_name)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Run Standard Data Quality Checks

# COMMAND ----------

print("🔍 Running standard data quality validation...")

# Initialize data quality validator
dq_validator = DataQualityValidator(spark)

try:
    with log_operation("comprehensive_data_quality_validation", logger) as op_data:
        
        # Run validation on all tables
        validation_results = dq_validator.validate_all_tables()
        
        # Generate quality report
        quality_report = dq_validator.generate_quality_report(validation_results)
        
        # Display detailed results
        summary = quality_report['summary']
        print(f"✅ Data quality validation completed")
        print(f"\n📊 Overall Quality Summary:")
        print(f"   Tables validated: {summary['tables_validated']}")
        print(f"   Total checks: {summary['total_checks']}")
        print(f"   ✅ Passed: {summary['passed']} ({summary['passed']/summary['total_checks']*100:.1f}%)")
        print(f"   ⚠️  Warnings: {summary['warnings']} ({summary['warnings']/summary['total_checks']*100:.1f}%)")
        print(f"   ❌ Failed: {summary['failed']} ({summary['failed']/summary['total_checks']*100:.1f}%)")
        print(f"   🚨 Critical issues: {summary['critical_issues']}")
        
        op_data.update({
            'tables_validated': summary['tables_validated'],
            'total_checks': summary['total_checks'],
            'pass_rate': summary['passed']/summary['total_checks']*100
        })

except Exception as e:
    print(f"❌ Standard validation failed: {e}")
    logger.error(f"Standard validation failed: {e}")
    quality_report = None

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Detailed Table-Level Analysis

# COMMAND ----------

if quality_report:
    print("📋 Detailed table-level quality analysis:")
    
    for table_name, table_details in quality_report['table_details'].items():
        print(f"\n🔍 {table_name.upper()}:")
        print(f"   Overall: {table_details['passed']}/{table_details['total_checks']} checks passed")
        
        if table_details['critical_issues'] > 0:
            print(f"   🚨 {table_details['critical_issues']} critical issues")
        if table_details['failed'] > 0:
            print(f"   ❌ {table_details['failed']} failed checks")
        if table_details['warnings'] > 0:
            print(f"   ⚠️  {table_details['warnings']} warnings")
        
        # Show specific issues
        failed_checks = [check for check in table_details['checks'] if check['status'] in ['failed', 'warning']]
        if failed_checks:
            print(f"   Issues found:")
            for check in failed_checks[:3]:  # Show top 3 issues
                status_icon = "🚨" if check['severity'] == 'critical' else "❌" if check['status'] == 'failed' else "⚠️"
                print(f"     {status_icon} {check['name']}: {check['message']}")
            
            if len(failed_checks) > 3:
                print(f"     ... and {len(failed_checks) - 3} more issues")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Business Logic Validation

# COMMAND ----------

print("🏢 Running business logic validation...")

def validate_business_logic():
    """Custom business logic validation for Favorita dataset"""
    
    business_issues = []
    
    try:
        # 1. Sales should not be negative (except for returns)
        train_df = tables['train_set']
        negative_sales = train_df.filter(col('sales') < 0).count()
        total_sales_records = train_df.count()
        
        if negative_sales > 0:
            negative_pct = (negative_sales / total_sales_records) * 100
            business_issues.append({
                'check': 'negative_sales',
                'severity': 'warning' if negative_pct < 1 else 'error',
                'message': f"Found {negative_sales:,} negative sales values ({negative_pct:.2f}%)",
                'table': 'train_set'
            })
        
        # 2. Store numbers should be consistent across tables
        train_stores = set([row['store_nbr'] for row in train_df.select('store_nbr').distinct().collect()])
        stores_df = tables['stores']
        master_stores = set([row['store_nbr'] for row in stores_df.select('store_nbr').distinct().collect()])
        
        missing_stores = train_stores - master_stores
        if missing_stores:
            business_issues.append({
                'check': 'store_consistency',
                'severity': 'error',
                'message': f"Found {len(missing_stores)} stores in training data not in stores table: {sorted(list(missing_stores))[:5]}",
                'table': 'train_set'
            })
        
        # 3. Date consistency between train and test
        train_dates = train_df.agg(spark_max('date').alias('max_date')).collect()[0]['max_date']
        test_df = tables['test_set']
        test_dates = test_df.agg(spark_min('date').alias('min_date')).collect()[0]['min_date']
        
        if train_dates >= test_dates:
            business_issues.append({
                'check': 'date_sequence',
                'severity': 'error',
                'message': f"Test data starts ({test_dates}) before or at training data end ({train_dates})",
                'table': 'test_set'
            })
        
        # 4. Oil price data coverage
        oil_df = tables['oil_prices']
        oil_date_range = oil_df.agg(
            spark_min('date').alias('min_date'),
            spark_max('date').alias('max_date')
        ).collect()[0]
        
        train_date_range = train_df.agg(
            spark_min('date').alias('min_date'),
            spark_max('date').alias('max_date')
        ).collect()[0]
        
        if oil_date_range['min_date'] > train_date_range['min_date'] or oil_date_range['max_date'] < train_date_range['max_date']:
            business_issues.append({
                'check': 'oil_data_coverage',
                'severity': 'warning',
                'message': f"Oil price data ({oil_date_range['min_date']} to {oil_date_range['max_date']}) doesn't fully cover training period ({train_date_range['min_date']} to {train_date_range['max_date']})",
                'table': 'oil_prices'
            })
        
        # 5. Transaction data consistency
        transactions_df = tables['transactions']
        zero_transactions = transactions_df.filter(col('transactions') == 0).count()
        total_transaction_records = transactions_df.count()
        
        if zero_transactions > 0:
            zero_pct = (zero_transactions / total_transaction_records) * 100
            if zero_pct > 5:  # More than 5% zero transactions might be suspicious
                business_issues.append({
                    'check': 'zero_transactions',
                    'severity': 'warning',
                    'message': f"Found {zero_transactions:,} records with zero transactions ({zero_pct:.2f}%)",
                    'table': 'transactions'
                })
        
        return business_issues
        
    except Exception as e:
        logger.error(f"Business logic validation failed: {e}")
        return [{'check': 'business_validation_error', 'severity': 'error', 'message': str(e), 'table': 'unknown'}]

# Run business logic validation
business_issues = validate_business_logic()

print(f"📊 Business Logic Validation Results:")
if not business_issues:
    print("   ✅ All business logic checks passed")
else:
    print(f"   Found {len(business_issues)} business logic issues:")
    for issue in business_issues:
        severity_icon = "🚨" if issue['severity'] == 'critical' else "❌" if issue['severity'] == 'error' else "⚠️"
        print(f"   {severity_icon} {issue['check']} ({issue['table']}): {issue['message']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Data Distribution Analysis

# COMMAND ----------

print("📈 Analyzing data distributions...")

def analyze_distributions():
    """Analyze key data distributions"""
    
    distributions = {}
    
    try:
        # Sales distribution analysis
        train_df = tables['train_set']
        
        # Sales statistics
        sales_stats = train_df.agg(
            avg('sales').alias('mean'),
            stddev('sales').alias('std'),
            spark_min('sales').alias('min'),
            spark_max('sales').alias('max')
        ).collect()[0]
        
        distributions['sales'] = {
            'mean': float(sales_stats['mean']),
            'std': float(sales_stats['std']),
            'min': float(sales_stats['min']),
            'max': float(sales_stats['max']),
            'cv': float(sales_stats['std'] / sales_stats['mean']) if sales_stats['mean'] > 0 else 0
        }
        
        # Zero sales analysis
        zero_sales = train_df.filter(col('sales') == 0).count()
        total_records = train_df.count()
        distributions['zero_sales_pct'] = (zero_sales / total_records) * 100
        
        # Sales by day of week
        dow_sales = train_df.withColumn('dow', dayofweek('date')).groupBy('dow').agg(
            avg('sales').alias('avg_sales')
        ).orderBy('dow').collect()
        
        distributions['sales_by_dow'] = {row['dow']: float(row['avg_sales']) for row in dow_sales}
        
        # Sales by month
        month_sales = train_df.withColumn('month', month('date')).groupBy('month').agg(
            avg('sales').alias('avg_sales')
        ).orderBy('month').collect()
        
        distributions['sales_by_month'] = {row['month']: float(row['avg_sales']) for row in month_sales}
        
        # Store performance distribution
        store_performance = train_df.groupBy('store_nbr').agg(
            avg('sales').alias('avg_sales'),
            spark_sum('sales').alias('total_sales')
        ).collect()
        
        store_avg_sales = [float(row['avg_sales']) for row in store_performance]
        distributions['store_performance'] = {
            'min_avg_sales': min(store_avg_sales),
            'max_avg_sales': max(store_avg_sales),
            'mean_avg_sales': np.mean(store_avg_sales),
            'std_avg_sales': np.std(store_avg_sales)
        }
        
        return distributions
        
    except Exception as e:
        logger.error(f"Distribution analysis failed: {e}")
        return {}

distributions = analyze_distributions()

if distributions:
    print("📊 Key Distribution Insights:")
    
    if 'sales' in distributions:
        sales = distributions['sales']
        print(f"   💰 Sales Distribution:")
        print(f"      Mean: ${sales['mean']:.2f}")
        print(f"      Std Dev: ${sales['std']:.2f}")
        print(f"      Range: ${sales['min']:.2f} to ${sales['max']:.2f}")
        print(f"      Coefficient of Variation: {sales['cv']:.2f}")
    
    if 'zero_sales_pct' in distributions:
        print(f"   📉 Zero Sales: {distributions['zero_sales_pct']:.2f}% of records")
    
    if 'store_performance' in distributions:
        store_perf = distributions['store_performance']
        print(f"   🏪 Store Performance Variation:")
        print(f"      Best store avg: ${store_perf['max_avg_sales']:.2f}")
        print(f"      Worst store avg: ${store_perf['min_avg_sales']:.2f}")
        print(f"      Performance ratio: {store_perf['max_avg_sales']/store_perf['min_avg_sales']:.1f}x")
    
    if 'sales_by_dow' in distributions:
        dow_names = {1: 'Sun', 2: 'Mon', 3: 'Tue', 4: 'Wed', 5: 'Thu', 6: 'Fri', 7: 'Sat'}
        print(f"   📅 Sales by Day of Week:")
        for dow, avg_sales in distributions['sales_by_dow'].items():
            print(f"      {dow_names.get(dow, dow)}: ${avg_sales:.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Data Drift Detection

# COMMAND ----------

print("🔄 Performing data drift detection...")

try:
    # Initialize drift detector
    drift_detector = DataDriftDetector(spark)
    
    # Compare train vs test data for overlapping features
    train_df = tables['train_set']
    test_df = tables['test_set']
    
    # Get common columns (excluding target variable)
    common_cols = [col for col in test_df.columns if col in train_df.columns and col != 'sales']
    numerical_cols = ['store_nbr', 'onpromotion']  # Numerical columns to check
    categorical_cols = ['family']  # Categorical columns to check
    
    print(f"Checking drift for columns: {common_cols}")
    
    # Detect drift
    drift_results = drift_detector.detect_statistical_drift(
        current_df=test_df.select(*common_cols),
        reference_df=train_df.select(*common_cols),
        numerical_columns=numerical_cols,
        categorical_columns=categorical_cols
    )
    
    print(f"📊 Data Drift Analysis Results:")
    print(f"   Overall drift score: {drift_results['overall_drift_score']:.3f}")
    
    # Numerical drift
    if drift_results['numerical_drift']:
        print(f"   📈 Numerical Feature Drift:")
        for feature, score in drift_results['numerical_drift'].items():
            status = "🚨" if score > 0.5 else "⚠️" if score > 0.2 else "✅"
            print(f"      {status} {feature}: {score:.3f}")
    
    # Categorical drift
    if drift_results['categorical_drift']:
        print(f"   📊 Categorical Feature Drift:")
        for feature, score in drift_results['categorical_drift'].items():
            status = "🚨" if score > 0.5 else "⚠️" if score > 0.2 else "✅"
            print(f"      {status} {feature}: {score:.3f}")
    
    # Interpretation
    if drift_results['overall_drift_score'] > 0.3:
        print(f"   ⚠️  Significant drift detected - model retraining may be needed")
    elif drift_results['overall_drift_score'] > 0.1:
        print(f"   ⚠️  Moderate drift detected - monitor model performance")
    else:
        print(f"   ✅ Low drift detected - data distributions are stable")

except Exception as e:
    print(f"❌ Drift detection failed: {e}")
    logger.error(f"Drift detection failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Anomaly Detection

# COMMAND ----------

print("🔍 Detecting data anomalies...")

def detect_anomalies():
    """Detect various types of anomalies in the data"""
    
    anomalies = []
    
    try:
        train_df = tables['train_set']
        
        # 1. Sales outliers using IQR method
        sales_stats = train_df.agg(
            avg('sales').alias('mean'),
            stddev('sales').alias('std')
        ).collect()[0]
        
        # Define outliers as values > 3 standard deviations from mean
        outlier_threshold = sales_stats['mean'] + 3 * sales_stats['std']
        outliers = train_df.filter(col('sales') > outlier_threshold)
        outlier_count = outliers.count()
        
        if outlier_count > 0:
            anomalies.append({
                'type': 'sales_outliers',
                'count': outlier_count,
                'description': f"Sales values > ${outlier_threshold:.2f} (3σ from mean)",
                'severity': 'warning'
            })
            
            # Show some examples
            outlier_examples = outliers.select('date', 'store_nbr', 'family', 'sales').limit(5).collect()
            anomalies[-1]['examples'] = [
                f"Store {row['store_nbr']}, {row['family']}, {row['date']}: ${row['sales']:.2f}"
                for row in outlier_examples
            ]
        
        # 2. Unusual date patterns
        # Check for missing dates in sequence
        date_counts = train_df.groupBy('date').agg(count('*').alias('record_count')).collect()
        date_count_values = [row['record_count'] for row in date_counts]
        
        if date_count_values:
            expected_records_per_date = np.median(date_count_values)
            unusual_dates = [
                row for row in date_counts 
                if row['record_count'] < expected_records_per_date * 0.5
            ]
            
            if unusual_dates:
                anomalies.append({
                    'type': 'unusual_date_patterns',
                    'count': len(unusual_dates),
                    'description': f"Dates with unusually few records (< {expected_records_per_date * 0.5:.0f})",
                    'severity': 'warning',
                    'examples': [f"{row['date']}: {row['record_count']} records" for row in unusual_dates[:5]]
                })
        
        # 3. Store-family combinations with very low sales
        avg_sales_by_combo = train_df.groupBy('store_nbr', 'family').agg(
            avg('sales').alias('avg_sales'),
            count('sales').alias('record_count')
        ).filter(col('record_count') >= 30)  # Only consider combinations with enough data
        
        low_sales_combos = avg_sales_by_combo.filter(col('avg_sales') < 1.0).collect()
        
        if low_sales_combos:
            anomalies.append({
                'type': 'low_sales_combinations',
                'count': len(low_sales_combos),
                'description': "Store-family combinations with very low average sales (< $1.00)",
                'severity': 'info',
                'examples': [
                    f"Store {row['store_nbr']}, {row['family']}: ${row['avg_sales']:.2f}"
                    for row in low_sales_combos[:5]
                ]
            })
        
        # 4. Oil price anomalies
        oil_df = tables['oil_prices']
        oil_stats = oil_df.agg(
            avg('dcoilwtico').alias('mean'),
            stddev('dcoilwtico').alias('std')
        ).collect()[0]
        
        if oil_stats['mean'] and oil_stats['std']:
            oil_outlier_threshold_high = oil_stats['mean'] + 2 * oil_stats['std']
            oil_outlier_threshold_low = oil_stats['mean'] - 2 * oil_stats['std']
            
            oil_outliers = oil_df.filter(
                (col('dcoilwtico') > oil_outlier_threshold_high) |
                (col('dcoilwtico') < oil_outlier_threshold_low)
            ).collect()
            
            if oil_outliers:
                anomalies.append({
                    'type': 'oil_price_outliers',
                    'count': len(oil_outliers),
                    'description': f"Oil prices outside normal range (${oil_outlier_threshold_low:.2f} - ${oil_outlier_threshold_high:.2f})",
                    'severity': 'info',
                    'examples': [
                        f"{row['date']}: ${row['dcoilwtico']:.2f}"
                        for row in oil_outliers[:5]
                    ]
                })
        
        return anomalies
        
    except Exception as e:
        logger.error(f"Anomaly detection failed: {e}")
        return [{'type': 'anomaly_detection_error', 'description': str(e), 'severity': 'error'}]

anomalies = detect_anomalies()

print(f"📊 Anomaly Detection Results:")
if not anomalies:
    print("   ✅ No significant anomalies detected")
else:
    print(f"   Found {len(anomalies)} types of anomalies:")
    for anomaly in anomalies:
        severity_icon = "🚨" if anomaly['severity'] == 'error' else "⚠️" if anomaly['severity'] == 'warning' else "ℹ️"
        print(f"   {severity_icon} {anomaly['type']}: {anomaly['description']}")
        if 'count' in anomaly:
            print(f"      Count: {anomaly['count']}")
        if 'examples' in anomaly and anomaly['examples']:
            print(f"      Examples: {anomaly['examples'][0]}")
            if len(anomaly['examples']) > 1:
                print(f"                {anomaly['examples'][1]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Generate Comprehensive Quality Report

# COMMAND ----------

print("📋 Generating comprehensive quality report...")

try:
    # Combine all validation results
    comprehensive_report = {
        'report_timestamp': datetime.now().isoformat(),
        'database': f"{db_config.catalog}.{db_config.schema}",
        'tables_analyzed': list(tables.keys()),
        'standard_quality_checks': quality_report if quality_report else {},
        'business_logic_validation': {
            'issues_found': len(business_issues),
            'issues': business_issues
        },
        'data_distributions': distributions,
        'drift_analysis': drift_results if 'drift_results' in locals() else {},
        'anomaly_detection': {
            'anomalies_found': len(anomalies),
            'anomalies': anomalies
        },
        'table_profiles': table_profiles,
        'overall_assessment': {}
    }
    
    # Calculate overall quality score
    total_issues = 0
    critical_issues = 0
    
    if quality_report:
        total_issues += quality_report['summary']['failed'] + quality_report['summary']['warnings']
        critical_issues += quality_report['summary']['critical_issues']
    
    total_issues += len([issue for issue in business_issues if issue['severity'] in ['error', 'critical']])
    critical_issues += len([issue for issue in business_issues if issue['severity'] == 'critical'])
    
    total_issues += len([anomaly for anomaly in anomalies if anomaly['severity'] in ['error', 'warning']])
    
    # Quality score (0-100)
    base_score = 100
    score_deduction = min(total_issues * 5, 50)  # Max 50 points deduction
    critical_deduction = critical_issues * 20  # 20 points per critical issue
    
    quality_score = max(0, base_score - score_deduction - critical_deduction)
    
    # Overall assessment
    if quality_score >= 90:
        assessment = "Excellent"
        recommendation = "Data is ready for production use"
    elif quality_score >= 75:
        assessment = "Good"
        recommendation = "Minor issues should be addressed before production"
    elif quality_score >= 60:
        assessment = "Fair"
        recommendation = "Several issues need attention before production use"
    else:
        assessment = "Poor"
        recommendation = "Significant data quality issues must be resolved"
    
    comprehensive_report['overall_assessment'] = {
        'quality_score': quality_score,
        'assessment': assessment,
        'recommendation': recommendation,
        'total_issues': total_issues,
        'critical_issues': critical_issues
    }
    
    # Display summary
    print("=" * 60)
    print("🎯 COMPREHENSIVE DATA QUALITY REPORT")
    print("=" * 60)
    
    print(f"\n📅 Report Date: {comprehensive_report['report_timestamp']}")
    print(f"🗄️  Database: {comprehensive_report['database']}")
    print(f"📊 Tables Analyzed: {len(comprehensive_report['tables_analyzed'])}")
    
    print(f"\n🏆 Overall Quality Assessment:")
    print(f"   Quality Score: {quality_score}/100")
    print(f"   Assessment: {assessment}")
    print(f"   Recommendation: {recommendation}")
    
    print(f"\n📊 Issue Summary:")
    print(f"   Total Issues: {total_issues}")
    print(f"   Critical Issues: {critical_issues}")
    
    if quality_report:
        print(f"   Standard Checks: {quality_report['summary']['failed']} failed, {quality_report['summary']['warnings']} warnings")
    print(f"   Business Logic: {len(business_issues)} issues")
    print(f"   Anomalies: {len(anomalies)} detected")
    
    # Key recommendations
    print(f"\n💡 Key Recommendations:")
    
    if critical_issues > 0:
        print("   🚨 Address critical issues immediately before proceeding")
    
    if quality_report and quality_report['summary']['failed'] > 0:
        print("   ❌ Fix failed data quality checks")
    
    if len(business_issues) > 0:
        print("   🏢 Review business logic validation issues")
    
    if 'drift_results' in locals() and drift_results['overall_drift_score'] > 0.3:
        print("   🔄 High data drift detected - consider model retraining")
    
    if len([a for a in anomalies if a['severity'] == 'warning']) > 0:
        print("   🔍 Investigate detected anomalies")
    
    print("   📈 Monitor data quality metrics regularly")
    print("   🔄 Set up automated quality checks in production")
    
    # Save comprehensive report
    try:
        import json
        report_path = f"{config.get_volume_path('artifacts')}/comprehensive_quality_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path.replace('/Volumes/', '/dbfs/Volumes/'), 'w') as f:
            json.dump(comprehensive_report, f, indent=2, default=str)
        print(f"\n💾 Comprehensive report saved to: {report_path}")
    except Exception as e:
        print(f"⚠️  Could not save comprehensive report: {e}")
    
    print("=" * 60)
    
    logger.info(f"Comprehensive data quality validation completed. Quality score: {quality_score}/100")

except Exception as e:
    print(f"❌ Report generation failed: {e}")
    logger.error(f"Report generation failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Data Quality Monitoring Setup

# COMMAND ----------

print("📊 Setting up data quality monitoring...")

try:
    # Save quality metrics to monitoring table
    if quality_report:
        quality_metrics = []
        
        for table_name, table_details in quality_report['table_details'].items():
            for check in table_details['checks']:
                quality_metrics.append({
                    'check_name': check['name'],
                    'table_name': table_name,
                    'column_name': check.get('column'),
                    'severity': check['severity'],
                    'status': check['status'],
                    'message': check['message'],
                    'metric_value': check.get('metric_value'),
                    'threshold': check.get('threshold'),
                    'timestamp': datetime.now()
                })
        
        # Convert to DataFrame and save
        if quality_metrics:
            quality_df = spark.createDataFrame(quality_metrics)
            quality_table = config.get_table_name('data_quality_results')
            
            quality_df.write.mode('append').saveAsTable(quality_table)
            print(f"✅ Saved {len(quality_metrics)} quality metrics to {quality_table}")
    
    # Create quality dashboard queries
    dashboard_queries = {
        'quality_trend': f"""
            SELECT 
                DATE(timestamp) as date,
                status,
                COUNT(*) as check_count
            FROM {config.get_table_name('data_quality_results')}
            WHERE timestamp >= CURRENT_DATE() - INTERVAL 30 DAYS
            GROUP BY DATE(timestamp), status
            ORDER BY date DESC
        """,
        
        'table_quality_summary': f"""
            SELECT 
                table_name,
                status,
                COUNT(*) as check_count,
                MAX(timestamp) as last_check
            FROM {config.get_table_name('data_quality_results')}
            WHERE timestamp >= CURRENT_DATE() - INTERVAL 7 DAYS
            GROUP BY table_name, status
            ORDER BY table_name, status
        """,
        
        'critical_issues': f"""
            SELECT 
                table_name,
                check_name,
                message,
                timestamp
            FROM {config.get_table_name('data_quality_results')}
            WHERE severity = 'critical' 
                AND timestamp >= CURRENT_DATE() - INTERVAL 7 DAYS
            ORDER BY timestamp DESC
        """
    }
    
    print(f"📊 Quality monitoring queries created:")
    for query_name in dashboard_queries.keys():
        print(f"   📈 {query_name}")
    
    # Save queries for future use
    try:
        queries_path = f"{config.get_volume_path('artifacts')}/quality_monitoring_queries.json"
        with open(queries_path.replace('/Volumes/', '/dbfs/Volumes/'), 'w') as f:
            json.dump(dashboard_queries, f, indent=2)
        print(f"💾 Monitoring queries saved to: {queries_path}")
    except Exception as e:
        print(f"⚠️  Could not save monitoring queries: {e}")

except Exception as e:
    print(f"❌ Monitoring setup failed: {e}")
    logger.error(f"Monitoring setup failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎉 Data Quality Validation Complete!
# MAGIC 
# MAGIC Comprehensive data quality validation has been completed for the Favorita retail forecasting dataset.
# MAGIC 
# MAGIC **Validation Areas Covered:**
# MAGIC - ✅ Standard data quality checks (completeness, uniqueness, ranges, freshness)
# MAGIC - ✅ Business logic validation (sales consistency, store references, date sequences)
# MAGIC - ✅ Data distribution analysis (sales patterns, seasonality, store performance)
# MAGIC - ✅ Data drift detection (comparing train vs test distributions)
# MAGIC - ✅ Anomaly detection (outliers, unusual patterns, data inconsistencies)
# MAGIC - ✅ Comprehensive quality scoring and recommendations
# MAGIC 
# MAGIC **Quality Monitoring Setup:**
# MAGIC - ✅ Quality metrics stored in monitoring tables
# MAGIC - ✅ Dashboard queries created for ongoing monitoring
# MAGIC - ✅ Automated quality check framework established
# MAGIC 
# MAGIC **Key Outputs:**
# MAGIC - 📊 Overall quality score and assessment
# MAGIC - 📋 Detailed issue identification and prioritization
# MAGIC - 💡 Actionable recommendations for data improvements
# MAGIC - 📈 Quality monitoring queries for production use
# MAGIC - 💾 Comprehensive quality reports saved for reference
# MAGIC 
# MAGIC **Next Steps:**
# MAGIC 1. **Address Critical Issues**: Fix any critical data quality issues identified
# MAGIC 2. **Feature Engineering**: Proceed to `03_feature_engineering` if quality is acceptable
# MAGIC 3. **Monitoring**: Set up automated quality checks for production data
# MAGIC 4. **Documentation**: Update data documentation based on findings
# MAGIC 
# MAGIC Your data is now thoroughly validated and ready for the next phase of the ML pipeline! 🚀