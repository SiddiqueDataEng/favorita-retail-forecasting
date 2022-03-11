"""
Logging Utilities for Favorita Retail Forecasting Platform

This module provides centralized logging configuration with structured logging,
performance tracking, and integration with Databricks logging systems.
"""

import logging
import logging.handlers
import json
import time
import functools
from typing import Dict, Any, Optional, Callable
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager

from .config_manager import get_config


class StructuredFormatter(logging.Formatter):
    """
    Custom formatter that outputs structured JSON logs for better parsing
    and analysis in log aggregation systems.
    """
    
    def __init__(self, include_extra_fields: bool = True):
        super().__init__()
        self.include_extra_fields = include_extra_fields
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as structured JSON"""
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
        }
        
        # Add exception information if present
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        
        # Add extra fields if enabled
        if self.include_extra_fields:
            for key, value in record.__dict__.items():
                if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 
                              'pathname', 'filename', 'module', 'lineno', 
                              'funcName', 'created', 'msecs', 'relativeCreated',
                              'thread', 'threadName', 'processName', 'process',
                              'getMessage', 'exc_info', 'exc_text', 'stack_info']:
                    log_entry[key] = value
        
        return json.dumps(log_entry, default=str)


class PerformanceLogger:
    """
    Logger for tracking performance metrics and execution times.
    """
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.metrics = {}
    
    def log_execution_time(self, operation: str, duration: float, **kwargs):
        """Log execution time for an operation"""
        self.logger.info(
            f"Performance metric: {operation}",
            extra={
                'metric_type': 'execution_time',
                'operation': operation,
                'duration_seconds': duration,
                **kwargs
            }
        )
    
    def log_memory_usage(self, operation: str, memory_mb: float, **kwargs):
        """Log memory usage for an operation"""
        self.logger.info(
            f"Memory usage: {operation}",
            extra={
                'metric_type': 'memory_usage',
                'operation': operation,
                'memory_mb': memory_mb,
                **kwargs
            }
        )
    
    def log_data_metrics(self, operation: str, row_count: int, 
                        columns: int = None, size_mb: float = None, **kwargs):
        """Log data processing metrics"""
        extra_data = {
            'metric_type': 'data_processing',
            'operation': operation,
            'row_count': row_count,
            **kwargs
        }
        
        if columns is not None:
            extra_data['column_count'] = columns
        if size_mb is not None:
            extra_data['size_mb'] = size_mb
        
        self.logger.info(
            f"Data processing: {operation}",
            extra=extra_data
        )


class LoggerManager:
    """
    Centralized logger management for the Favorita forecasting platform.
    """
    
    _loggers = {}
    _configured = False
    
    @classmethod
    def setup_logging(cls, config_manager=None):
        """Setup logging configuration for the entire application"""
        if cls._configured:
            return
        
        if config_manager is None:
            config_manager = get_config()
        
        try:
            config = config_manager.load_config()
            logging_config = config.get('logging', {})
            
            # Set root logger level
            root_logger = logging.getLogger()
            root_logger.setLevel(getattr(logging, logging_config.get('level', 'INFO')))
            
            # Clear existing handlers
            root_logger.handlers.clear()
            
            # Setup handlers based on configuration
            handlers = logging_config.get('handlers', [])
            
            for handler_config in handlers:
                handler = cls._create_handler(handler_config)
                if handler:
                    root_logger.addHandler(handler)
            
            # If no handlers configured, add a default console handler
            if not handlers:
                console_handler = logging.StreamHandler()
                console_handler.setFormatter(StructuredFormatter())
                root_logger.addHandler(console_handler)
            
            cls._configured = True
            
        except Exception as e:
            # Fallback to basic logging if configuration fails
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            logging.getLogger(__name__).warning(
                f"Failed to setup logging from config, using basic setup: {e}"
            )
    
    @classmethod
    def _create_handler(cls, handler_config: Dict[str, Any]) -> Optional[logging.Handler]:
        """Create a logging handler based on configuration"""
        handler_type = handler_config.get('type')
        
        if handler_type == 'file':
            filename = handler_config.get('filename')
            if not filename:
                return None
            
            # Ensure directory exists
            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            
            # Create rotating file handler
            handler = logging.handlers.RotatingFileHandler(
                filename=filename,
                maxBytes=handler_config.get('max_bytes', 10485760),  # 10MB
                backupCount=handler_config.get('backup_count', 5)
            )
            
        elif handler_type == 'console':
            handler = logging.StreamHandler()
            
        elif handler_type == 'databricks':
            # For Databricks, use the standard console handler
            # Databricks will capture and forward these logs
            if handler_config.get('enabled', True):
                handler = logging.StreamHandler()
            else:
                return None
        else:
            return None
        
        # Set formatter
        if handler_config.get('structured', True):
            handler.setFormatter(StructuredFormatter())
        else:
            format_string = handler_config.get(
                'format', 
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(logging.Formatter(format_string))
        
        return handler
    
    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """Get a logger instance with the specified name"""
        if not cls._configured:
            cls.setup_logging()
        
        if name not in cls._loggers:
            logger = logging.getLogger(name)
            cls._loggers[name] = logger
        
        return cls._loggers[name]
    
    @classmethod
    def get_performance_logger(cls, name: str) -> PerformanceLogger:
        """Get a performance logger instance"""
        logger = cls.get_logger(name)
        return PerformanceLogger(logger)


def get_logger(name: str = None) -> logging.Logger:
    """
    Get a logger instance for the calling module.
    
    Args:
        name: Logger name (defaults to calling module name)
        
    Returns:
        Configured logger instance
    """
    if name is None:
        import inspect
        frame = inspect.currentframe().f_back
        name = frame.f_globals.get('__name__', 'unknown')
    
    return LoggerManager.get_logger(name)


def get_performance_logger(name: str = None) -> PerformanceLogger:
    """
    Get a performance logger instance for the calling module.
    
    Args:
        name: Logger name (defaults to calling module name)
        
    Returns:
        Performance logger instance
    """
    if name is None:
        import inspect
        frame = inspect.currentframe().f_back
        name = frame.f_globals.get('__name__', 'unknown')
    
    return LoggerManager.get_performance_logger(name)


def log_execution_time(func: Callable = None, *, operation_name: str = None):
    """
    Decorator to log execution time of functions.
    
    Args:
        func: Function to decorate
        operation_name: Custom operation name for logging
        
    Returns:
        Decorated function
    """
    def decorator(f):
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            logger = get_logger(f.__module__)
            op_name = operation_name or f"{f.__module__}.{f.__name__}"
            
            start_time = time.time()
            try:
                result = f(*args, **kwargs)
                duration = time.time() - start_time
                
                logger.info(
                    f"Function executed successfully: {op_name}",
                    extra={
                        'metric_type': 'execution_time',
                        'operation': op_name,
                        'duration_seconds': duration,
                        'status': 'success'
                    }
                )
                return result
                
            except Exception as e:
                duration = time.time() - start_time
                logger.error(
                    f"Function failed: {op_name}",
                    extra={
                        'metric_type': 'execution_time',
                        'operation': op_name,
                        'duration_seconds': duration,
                        'status': 'error',
                        'error_type': type(e).__name__,
                        'error_message': str(e)
                    },
                    exc_info=True
                )
                raise
        
        return wrapper
    
    if func is None:
        return decorator
    else:
        return decorator(func)


@contextmanager
def log_operation(operation_name: str, logger: logging.Logger = None, **extra_fields):
    """
    Context manager to log the start and completion of operations.
    
    Args:
        operation_name: Name of the operation
        logger: Logger instance (defaults to caller's module logger)
        **extra_fields: Additional fields to include in log entries
        
    Yields:
        Dictionary to store operation metrics
    """
    if logger is None:
        import inspect
        frame = inspect.currentframe().f_back
        module_name = frame.f_globals.get('__name__', 'unknown')
        logger = get_logger(module_name)
    
    start_time = time.time()
    operation_data = {'operation': operation_name, **extra_fields}
    
    logger.info(f"Starting operation: {operation_name}", extra=operation_data)
    
    try:
        yield operation_data
        
        duration = time.time() - start_time
        operation_data.update({
            'duration_seconds': duration,
            'status': 'success'
        })
        
        logger.info(f"Completed operation: {operation_name}", extra=operation_data)
        
    except Exception as e:
        duration = time.time() - start_time
        operation_data.update({
            'duration_seconds': duration,
            'status': 'error',
            'error_type': type(e).__name__,
            'error_message': str(e)
        })
        
        logger.error(f"Failed operation: {operation_name}", extra=operation_data, exc_info=True)
        raise


def log_dataframe_info(df, operation: str, logger: logging.Logger = None):
    """
    Log information about a DataFrame or Spark DataFrame.
    
    Args:
        df: DataFrame to log information about
        operation: Operation name for context
        logger: Logger instance
    """
    if logger is None:
        import inspect
        frame = inspect.currentframe().f_back
        module_name = frame.f_globals.get('__name__', 'unknown')
        logger = get_logger(module_name)
    
    try:
        # Handle both pandas and Spark DataFrames
        if hasattr(df, 'count'):  # Spark DataFrame
            row_count = df.count()
            column_count = len(df.columns)
        else:  # Pandas DataFrame
            row_count = len(df)
            column_count = len(df.columns)
        
        logger.info(
            f"DataFrame info: {operation}",
            extra={
                'metric_type': 'dataframe_info',
                'operation': operation,
                'row_count': row_count,
                'column_count': column_count,
                'columns': list(df.columns)
            }
        )
        
    except Exception as e:
        logger.warning(f"Could not log DataFrame info for {operation}: {e}")


# Initialize logging on module import
LoggerManager.setup_logging()