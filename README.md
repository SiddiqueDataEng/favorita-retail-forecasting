# Favorita Retail Forecasting Platform

A production-ready, end-to-end time series forecasting platform for retail sales prediction, built on Databricks with MLOps best practices.

## 🎯 Project Overview

This platform predicts daily sales for Favorita stores across Ecuador using advanced time series forecasting techniques, feature engineering, and automated ML pipelines. Originally based on the Kaggle Store Sales competition, it's been enhanced for real-world production deployment.

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │    │  Feature Store  │    │   ML Pipeline   │
│                 │    │                 │    │                 │
│ • Sales Data    │───▶│ • Store Features│───▶│ • AutoML        │
│ • Store Info    │    │ • Holiday Flags │    │ • Custom Models │
│ • Oil Prices    │    │ • Economic Ind. │    │ • Ensembles     │
│ • Holidays      │    │ • Lag Features  │    │ • Validation    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Monitoring    │    │   Inference     │    │  Model Registry │
│                 │◀───│                 │◀───│                 │
│ • Data Drift    │    │ • Batch Jobs    │    │ • UC Models     │
│ • Model Perf    │    │ • Real-time API │    │ • A/B Testing   │
│ • Alerts        │    │ • Streaming     │    │ • Governance    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Key Features

### Data Engineering
- **Automated Data Ingestion**: Kaggle API integration with error handling
- **Delta Lake Architecture**: Bronze/Silver/Gold layers with ACID transactions
- **Data Quality Framework**: Comprehensive validation and monitoring
- **Schema Evolution**: Automatic handling of data structure changes

### Feature Engineering
- **Advanced Holiday Features**: Multi-level (national/regional/local) with overlap handling
- **Economic Indicators**: Oil prices with multiple lag periods and transformations
- **Store Clustering**: Dynamic segmentation based on sales patterns
- **Promotional Features**: Campaign impact analysis and feature engineering
- **Time Series Features**: Seasonality, trends, and cyclical patterns

### Machine Learning
- **Multi-Model Ensemble**: AutoML + Statistical models (Prophet, ARIMA) + Custom ML
- **Hyperparameter Optimization**: Automated tuning with Optuna integration
- **Cross-Validation**: Time series aware validation with walk-forward analysis
- **Feature Selection**: Automated importance ranking and selection
- **Model Interpretability**: SHAP values and feature importance analysis

### Production & MLOps
- **Real-time Inference**: FastAPI endpoints with sub-second latency
- **Batch Processing**: Scalable Spark jobs for bulk predictions
- **Model Monitoring**: Drift detection, performance tracking, automated retraining
- **CI/CD Pipeline**: Automated testing, deployment, and rollback capabilities
- **Observability**: Comprehensive logging, metrics, and alerting

### Business Intelligence
- **Interactive Dashboards**: Real-time sales forecasting visualization
- **Natural Language Queries**: LLM-powered SQL chatbot for business users
- **Anomaly Detection**: Automated identification of unusual sales patterns
- **What-If Analysis**: Scenario planning and promotional impact simulation

## 📁 Project Structure

```
favorita-retail-forecasting/
├── config/                     # Configuration files
├── src/                        # Source code
│   ├── data_engineering/       # ETL pipelines
│   ├── feature_engineering/    # Feature creation
│   ├── modeling/              # ML models and training
│   ├── inference/             # Prediction services
│   ├── monitoring/            # Model and data monitoring
│   └── utils/                 # Shared utilities
├── notebooks/                 # Databricks notebooks
├── tests/                     # Unit and integration tests
├── deployment/                # Infrastructure as code
├── docs/                      # Documentation
└── workflows/                 # CI/CD workflows
```

## 🛠️ Technology Stack

- **Platform**: Databricks (Unity Catalog, Feature Store, AutoML)
- **Storage**: Delta Lake, Unity Catalog Volumes
- **Processing**: Apache Spark, Pandas API on Spark
- **ML Frameworks**: MLflow, scikit-learn, Prophet, AutoML
- **APIs**: FastAPI, Databricks Model Serving
- **Monitoring**: MLflow, custom dashboards
- **Orchestration**: Databricks Workflows, Apache Airflow
- **Testing**: pytest, Great Expectations
- **CI/CD**: GitHub Actions, Databricks CLI

## 🚦 Getting Started

### Prerequisites
- Databricks workspace with Unity Catalog enabled
- Kaggle API credentials
- Python 3.9+
- Required permissions for catalog/schema creation

### Quick Start
1. Clone the repository
2. Configure environment variables
3. Run setup notebook: `notebooks/00_setup_environment.py`
4. Execute data pipeline: `notebooks/01_data_ingestion.py`
5. Train baseline model: `notebooks/05_model_training.py`
6. Deploy inference endpoint: `notebooks/08_model_deployment.py`

## 📊 Performance Metrics

- **Accuracy**: RMSLE < 0.45 (Kaggle competition benchmark)
- **Latency**: < 100ms for real-time predictions
- **Throughput**: 10,000+ predictions/second batch processing
- **Uptime**: 99.9% availability SLA
- **Data Freshness**: < 1 hour lag for feature updates

## 🔧 Configuration

Key configuration files:
- `config/environment.yaml`: Environment-specific settings
- `config/model_config.yaml`: Model hyperparameters
- `config/feature_config.yaml`: Feature engineering parameters
- `config/monitoring_config.yaml`: Monitoring thresholds and alerts

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/unit/
pytest tests/integration/
pytest tests/data_quality/
```

## 📈 Monitoring & Observability

- **Data Quality**: Automated validation with Great Expectations
- **Model Performance**: Drift detection and performance degradation alerts
- **System Health**: Infrastructure monitoring and alerting
- **Business Metrics**: Sales forecast accuracy and business impact tracking

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙋‍♂️ Support

For questions and support:
- Create an issue in the repository
- Check the documentation in `/docs`
- Review the troubleshooting guide

---

**Built with ❤️ for production-ready ML at scale**
