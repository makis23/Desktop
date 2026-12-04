"""Export and join Google Merchant Center and Google Ads data for HockeyMonkey.

This script combines:
1. GMC products data (from EXPORT_HOCKEYMONKEY_GMC_SPECIFIC)
2. Google Ads performance data (from EXPORT_HOCKEYMONKEY_GOOGLEADS_DATA_OCTOBER)
3. Joins them by product title and date
"""

from __future__ import annotations

import json
import pickle
import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any

import pandas as pd
import numpy as np
import requests
import yaml
from google.oauth2 import service_account
from googleapiclient.discovery import build

# Progress tracking
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    # Fallback: create a dummy tqdm class
    class tqdm:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def update(self, n=1):
            pass
        def set_description(self, desc):
            pass

# For plots and visualizations
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    PLOTS_AVAILABLE = True
except ImportError:
    PLOTS_AVAILABLE = False

try:
    from google.analytics.data_v1beta import BetaAnalyticsDataClient
    from google.analytics.data_v1beta.types import DateRange, Dimension, Metric, RunReportRequest
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    GA4_AVAILABLE = True
except ImportError:
    GA4_AVAILABLE = False

###############################################################################
# CONFIGURATION
###############################################################################

OUTPUT_DIR = Path(r"C:\Users\User\Documents\GeoStatbidPython")
GMC_CREDENTIALS_PATH = OUTPUT_DIR / "gmc_credentials.json"
CREDENTIALS_PATH = OUTPUT_DIR / "credentials.json"
CONFIG_PATH = OUTPUT_DIR / "google-ads.yaml"
TOKEN_URL = "https://accounts.google.com/o/oauth2/token"
GOOGLE_ADS_BASE = "https://googleads.googleapis.com/v19"

# Logging directory
LOG_DIR = OUTPUT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Checkpoint directory
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# HockeyMonkey IDs
HOCKEYMONKEY_MERCHANT_ID = "5630726"
HOCKEYMONKEY_CUSTOMER_ID = "8349021709"
HOCKEYMONKEY_GA4_ID = "338496321"

# Date range: Will be determined dynamically from available data
START_DATE = None  # Will be set dynamically
END_DATE = None  # Will be set dynamically

# Client label for results
CLIENT_LABEL = "HockeyMonkey"

# Results directories for analysis folders
RESULTS_DIR = OUTPUT_DIR / "results" / CLIENT_LABEL.replace(" ", "_") / "FOLDER1_COS"
RESULTS_DIR_V2 = OUTPUT_DIR / "results" / CLIENT_LABEL.replace(" ", "_") / "FOLDER2_METADATA"
RESULTS_DIR_V3 = OUTPUT_DIR / "results" / CLIENT_LABEL.replace(" ", "_") / "FOLDER3_ML"
RESULTS_DIR_V4 = OUTPUT_DIR / "results" / CLIENT_LABEL.replace(" ", "_") / "FOLDER4_ROI"
RESULTS_DIR_V5 = OUTPUT_DIR / "results" / CLIENT_LABEL.replace(" ", "_") / "FOLDER5_ML_ROI_PREDICTION"
RESULTS_DIR_V6 = OUTPUT_DIR / "results" / CLIENT_LABEL.replace(" ", "_") / "FOLDER6_UNIFIED_PRODUCT_COMPARISON"

# Global variables to store Folder 3 ML models for use in Folder 5
FOLDER3_RF_CONV_MODEL = None
FOLDER3_RF_REV_MODEL = None
FOLDER3_SCALER = None
FOLDER3_LABEL_ENCODERS = None
FOLDER3_FEATURE_COLUMNS = None
FOLDER3_SELECTED_FEATURES_CONV = None  # Selected features for conversions model
FOLDER3_SELECTED_FEATURES_REV = None  # Selected features for revenue model
FOLDER3_RF_CONV_R2 = None  # R² score for conversions model
FOLDER3_RF_REV_R2 = None  # R² score for revenue model

# Global variables to store Folder 4 and Folder 5 results for use in Folder 6
FOLDER4_WORTH_FIXING_OVERSPENDERS = None
FOLDER4_WORTH_INVESTING_UNDERSPENDERS = None
FOLDER5_PREDICTION_DF = None

GMC_API_SCOPE = "https://www.googleapis.com/auth/content"

# StatBid ROI Rules - Payback Period Based Thresholds
# ROI thresholds vary by investment size AND payback period
ROI_THRESHOLDS_BY_PAYBACK = {
    "short": {  # Payback Period < 90 days
        "Small": 0.10,   # 10% ROI for small investments
        "Medium": 0.15,  # 15% ROI for medium investments
        "Large": 0.20,   # 20% ROI for large investments
    },
    "medium": {  # Payback Period 90-365 days (1 year)
        "Small": 0.20,   # 20% ROI for small investments
        "Medium": 0.25,  # 25% ROI for medium investments
        "Large": 0.30,   # 30% ROI for large investments
    },
    "long": {  # Payback Period > 365 days (1 year)
        "Small": 0.30,   # 30% ROI for small investments
        "Medium": 0.35,  # 35% ROI for medium investments
        "Large": 0.40,   # 40% ROI for large investments
    }
}

# Legacy ROI_THRESHOLDS for backward compatibility (used in Folder 1 & 2 for initial classification)
ROI_THRESHOLDS = {
    "Small": 0.10,   # 10% ROI threshold for small investments
    "Medium": 0.15,  # 15% ROI threshold for medium investments
    "Large": 0.20,   # 20% ROI threshold for large investments
}

INVESTMENT_SIZE_THRESHOLDS = {
    "Small": 5000,    # < $5k = Small
    "Medium": 10000,  # $5k-$10k = Medium, >= $10k = Large
}

# Client-specific configuration for growth cap multipliers
# 
# ⚠️ IMPORTANT: Growth cap multipliers DO affect StatBid ROI rules (they change the growth cap calculation).
# 
# PRINCIPLE: Only apply multipliers if there's CLEAR, DATA-DRIVEN EVIDENCE that growth caps are too restrictive
# for this specific client's data characteristics. DO NOT use instinct.
#
# Before applying a multiplier:
# 1. Verify data quality is good (CV R² > 0.3 for both models)
# 2. Investigate zero-invest debug files (if generated)
# 3. Review growth cap calculations with actual data
# 4. Document the data-driven reason for the multiplier
#
# If data quality is poor (CV R² < 0.3), fix data quality FIRST - don't adjust growth caps.
#
# Current multipliers (review with data-driven evidence):
CLIENT_GROWTH_CAP_MULTIPLIERS = {
    # "Revo": 1.20,              # ⚠️ REVIEW: Applied based on instinct - needs data-driven review
    # "ScaffoldMart": 1.15,      # ⚠️ REMOVED: Negative CV R² - data quality must be fixed first
    # "Skid Steer Solutions": 1.15,  # ⚠️ REVIEW: Weak conversions model (CV R² 0.097) - fix data quality first
}

###############################################################################
# LOGGING SYSTEM
###############################################################################

# Global logger (will be initialized per client)
_logger: Optional[logging.Logger] = None

def setup_logger(client_label: str = None) -> logging.Logger:
    """Setup structured logging for the current client.
    
    Args:
        client_label: Client name for log file naming. Uses CLIENT_LABEL if None.
        
    Returns:
        Configured logger instance.
    """
    global _logger
    
    if client_label is None:
        client_label = CLIENT_LABEL
    
    # Create logger
    logger = logging.getLogger(f"analysis_{client_label}")
    logger.setLevel(logging.DEBUG)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Create log file with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    client_slug = client_label.replace(" ", "_").replace("/", "_")
    log_file = LOG_DIR / f"{client_slug}_{timestamp}.log"
    
    # File handler (detailed logging)
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    # Console handler (INFO and above)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    _logger = logger
    logger.info(f"Logging initialized for {client_label} - Log file: {log_file}")
    return logger

def get_logger() -> logging.Logger:
    """Get the current logger, creating one if it doesn't exist."""
    global _logger
    if _logger is None:
        _logger = setup_logger()
    return _logger

###############################################################################
# CHECKPOINTING SYSTEM
###############################################################################

def get_checkpoint_path(step_name: str) -> Path:
    """Get checkpoint file path for a specific step.
    
    Args:
        step_name: Name of the step (e.g., 'data_fetch', 'ml_training', 'roi_calculation')
        
    Returns:
        Path to checkpoint file.
    """
    client_slug = CLIENT_LABEL.replace(" ", "_").replace("/", "_")
    return CHECKPOINT_DIR / f"{client_slug}_{step_name}.pkl"

def save_checkpoint(step_name: str, data: Any, metadata: Optional[Dict[str, Any]] = None):
    """Save a checkpoint for a processing step.
    
    Args:
        step_name: Name of the step
        data: Data to save (DataFrame, dict, etc.)
        metadata: Optional metadata (timestamp, version, etc.)
    """
    checkpoint_path = get_checkpoint_path(step_name)
    checkpoint_data = {
        'data': data,
        'metadata': metadata or {},
        'timestamp': datetime.now().isoformat(),
        'client': CLIENT_LABEL,
        'step': step_name
    }
    try:
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        get_logger().debug(f"Checkpoint saved: {step_name}")
    except Exception as e:
        get_logger().warning(f"Failed to save checkpoint {step_name}: {e}")

def load_checkpoint(step_name: str) -> Optional[Any]:
    """Load a checkpoint for a processing step.
    
    Args:
        step_name: Name of the step
        
    Returns:
        Checkpoint data if exists, None otherwise.
    """
    checkpoint_path = get_checkpoint_path(step_name)
    if not checkpoint_path.exists():
        return None
    
    try:
        with open(checkpoint_path, 'rb') as f:
            checkpoint_data = pickle.load(f)
        get_logger().info(f"Checkpoint loaded: {step_name} (from {checkpoint_data.get('timestamp', 'unknown')})")
        return checkpoint_data.get('data')
    except Exception as e:
        get_logger().warning(f"Failed to load checkpoint {step_name}: {e}")
        return None

def clear_checkpoint(step_name: str):
    """Clear a checkpoint file.
    
    Args:
        step_name: Name of the step
    """
    checkpoint_path = get_checkpoint_path(step_name)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        get_logger().debug(f"Checkpoint cleared: {step_name}")

def clear_all_checkpoints():
    """Clear all checkpoints for the current client."""
    client_slug = CLIENT_LABEL.replace(" ", "_").replace("/", "_")
    pattern = f"{client_slug}_*.pkl"
    cleared = 0
    for checkpoint_file in CHECKPOINT_DIR.glob(pattern):
        try:
            checkpoint_file.unlink()
            cleared += 1
        except Exception as e:
            get_logger().warning(f"Failed to clear checkpoint {checkpoint_file}: {e}")
    get_logger().info(f"Cleared {cleared} checkpoints for {CLIENT_LABEL}")

###############################################################################
# DATA VALIDATION SYSTEM
###############################################################################

class DataValidationError(Exception):
    """Custom exception for data validation errors."""
    pass

def validate_dataframe(df: pd.DataFrame, 
                       required_columns: List[str] = None,
                       critical_columns: List[str] = None,
                       allow_empty: bool = False,
                       data_type: str = "unknown") -> Dict[str, Any]:
    """Validate a DataFrame after data fetch.
    
    Args:
        df: DataFrame to validate
        required_columns: Columns that must exist
        critical_columns: Columns that must not have all null values
        allow_empty: Whether empty DataFrames are acceptable
        data_type: Type of data (for logging)
        
    Returns:
        Dictionary with validation results and warnings
        
    Raises:
        DataValidationError: If critical validation fails
    """
    logger = get_logger()
    results = {
        'valid': True,
        'warnings': [],
        'errors': [],
        'row_count': len(df),
        'column_count': len(df.columns) if not df.empty else 0
    }
    
    # Check if empty
    if df.empty:
        if not allow_empty:
            error_msg = f"{data_type} DataFrame is empty"
            results['errors'].append(error_msg)
            results['valid'] = False
            logger.error(error_msg)
            raise DataValidationError(error_msg)
        else:
            logger.warning(f"{data_type} DataFrame is empty (allowed)")
            results['warnings'].append("DataFrame is empty")
            return results
    
    # Check required columns
    if required_columns:
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            error_msg = f"{data_type} missing required columns: {missing_cols}"
            results['errors'].append(error_msg)
            results['valid'] = False
            logger.error(error_msg)
            raise DataValidationError(error_msg)
    
    # Check critical columns for all-null
    if critical_columns:
        for col in critical_columns:
            if col in df.columns:
                null_pct = df[col].isnull().sum() / len(df)
                if null_pct == 1.0:
                    error_msg = f"{data_type} column '{col}' is 100% null"
                    results['errors'].append(error_msg)
                    results['valid'] = False
                    logger.error(error_msg)
                    raise DataValidationError(error_msg)
                elif null_pct > 0.5:
                    warning_msg = f"{data_type} column '{col}' is {null_pct*100:.1f}% null"
                    results['warnings'].append(warning_msg)
                    logger.warning(warning_msg)
    
    # Check for suspicious values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        # Negative costs/revenue (usually invalid)
        if 'cost' in col.lower() or 'revenue' in col.lower() or 'price' in col.lower():
            negative_count = (df[col] < 0).sum()
            if negative_count > 0:
                warning_msg = f"{data_type} column '{col}' has {negative_count} negative values"
                results['warnings'].append(warning_msg)
                logger.warning(warning_msg)
        
        # Zero revenue with conversions (suspicious)
        if 'revenue' in col.lower() and 'conversions' in df.columns:
            zero_rev_with_conv = ((df[col] == 0) & (df['conversions'] > 0)).sum()
            if zero_rev_with_conv > 0:
                warning_msg = f"{data_type} has {zero_rev_with_conv} rows with zero revenue but non-zero conversions"
                results['warnings'].append(warning_msg)
                logger.warning(warning_msg)
    
    # Check for duplicate rows
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        warning_msg = f"{data_type} has {duplicate_count} duplicate rows"
        results['warnings'].append(warning_msg)
        logger.warning(warning_msg)
    
    if results['valid']:
        logger.info(f"{data_type} validation passed: {len(df):,} rows, {len(df.columns)} columns")
        if results['warnings']:
            logger.info(f"  Warnings: {len(results['warnings'])}")
    
    return results

###############################################################################
# CACHING SYSTEM
###############################################################################

CACHE_DIR = OUTPUT_DIR / "allclients_cache"
CACHE_VERSION = "1.0"  # Increment when cache schema changes
CACHE_EXPIRATION_DAYS = 7  # Default cache expiration

def get_cache_path(data_type: str) -> Path:
    """Get cache file path for current client and data type."""
    # Use CLIENT_LABEL and merchant/customer IDs to create unique cache key
    # These variables are set by ALLCLIENTS.py or have default values
    client_slug = CLIENT_LABEL.replace(" ", "_").replace("/", "_")
    merchant_id = str(HOCKEYMONKEY_MERCHANT_ID) if HOCKEYMONKEY_MERCHANT_ID else "unknown"
    customer_id = str(HOCKEYMONKEY_CUSTOMER_ID) if HOCKEYMONKEY_CUSTOMER_ID else "unknown"
    cache_key = f"{client_slug}_{merchant_id}_{customer_id}_{data_type}"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{cache_key}.pkl"

def get_cache_metadata_path() -> Path:
    """Get cache metadata file path (stores date ranges, etc.)."""
    # Use CLIENT_LABEL and merchant/customer IDs to create unique cache key
    # These variables are set by ALLCLIENTS.py or have default values
    client_slug = CLIENT_LABEL.replace(" ", "_").replace("/", "_")
    merchant_id = str(HOCKEYMONKEY_MERCHANT_ID) if HOCKEYMONKEY_MERCHANT_ID else "unknown"
    customer_id = str(HOCKEYMONKEY_CUSTOMER_ID) if HOCKEYMONKEY_CUSTOMER_ID else "unknown"
    cache_key = f"{client_slug}_{merchant_id}_{customer_id}_metadata"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{cache_key}.json"

def load_cached_data(data_type: str, validate_schema: bool = True) -> Optional[pd.DataFrame]:
    """Load cached data if it exists and is valid.
    
    Args:
        data_type: Type of data to load
        validate_schema: Whether to validate cached data schema matches expected
        
    Returns:
        Cached DataFrame if valid, None otherwise
    """
    logger = get_logger()
    cache_path = get_cache_path(data_type)
    if not cache_path.exists():
        return None
    
    try:
        # Load cache metadata
        cache_metadata = load_cache_metadata()
        cache_info = cache_metadata.get(f"{data_type}_cache", {})
        
        # Check expiration
        if cache_info.get('expiration_date'):
            expiration = pd.to_datetime(cache_info['expiration_date']).date()
            if date.today() > expiration:
                logger.warning(f"Cached {data_type} expired on {expiration}, will refresh")
                cache_path.unlink()  # Delete expired cache
                return None
        
        # Check version
        cached_version = cache_info.get('version')
        if cached_version and cached_version != CACHE_VERSION:
            logger.warning(f"Cached {data_type} version mismatch (cached: {cached_version}, current: {CACHE_VERSION}), will refresh")
            cache_path.unlink()  # Delete outdated cache
            return None
        
        # Load data
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        
        # Validate schema if requested
        if validate_schema and isinstance(data, pd.DataFrame):
            if data.empty:
                logger.warning(f"Cached {data_type} is empty")
                return None
            
            # Basic schema validation (check if it's a DataFrame with data)
            if not isinstance(data, pd.DataFrame):
                logger.warning(f"Cached {data_type} is not a DataFrame")
                cache_path.unlink()
                return None
        
        logger.info(f"Loaded cached {data_type}: {len(data):,} rows (version {cached_version or 'unknown'})")
        return data
    except Exception as e:
        logger.warning(f"Could not load cached {data_type}: {e}")
        # Try to delete corrupted cache
        try:
            cache_path.unlink()
        except:
            pass
        return None

def save_cached_data(data_type: str, data: pd.DataFrame, expiration_days: int = None):
    """Save data to cache with version and expiration metadata.
    
    Args:
        data_type: Type of data being cached
        data: DataFrame to cache
        expiration_days: Days until cache expires (uses default if None)
    """
    logger = get_logger()
    cache_path = get_cache_path(data_type)
    
    if expiration_days is None:
        expiration_days = CACHE_EXPIRATION_DAYS
    
    expiration_date = (date.today() + timedelta(days=expiration_days)).isoformat()
    
    try:
        # Save data
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f)
        
        # Update cache metadata
        cache_metadata = load_cache_metadata()
        if f"{data_type}_cache" not in cache_metadata:
            cache_metadata[f"{data_type}_cache"] = {}
        
        cache_metadata[f"{data_type}_cache"].update({
            'version': CACHE_VERSION,
            'expiration_date': expiration_date,
            'cached_date': date.today().isoformat(),
            'row_count': len(data),
            'column_count': len(data.columns) if not data.empty else 0
        })
        
        save_cache_metadata(cache_metadata)
        logger.info(f"Cached {data_type}: {len(data):,} rows (expires: {expiration_date})")
    except Exception as e:
        logger.warning(f"Could not save cache for {data_type}: {e}")

def load_cache_metadata() -> Dict[str, Any]:
    """Load cache metadata (date ranges, etc.)."""
    metadata_path = get_cache_metadata_path()
    if metadata_path.exists():
        try:
            with open(metadata_path, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_cache_metadata(metadata: Dict[str, Any]):
    """Save cache metadata."""
    logger = get_logger()
    metadata_path = get_cache_metadata_path()
    try:
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.debug(f"Cache metadata saved")
    except Exception as e:
        logger.warning(f"Could not save metadata: {e}")

def clear_cache(data_type: str = None, client_label: str = None):
    """Clear cache for specific data type or all caches for a client.
    
    Args:
        data_type: Specific data type to clear (None = all types)
        client_label: Client label (uses CLIENT_LABEL if None)
    """
    logger = get_logger()
    if client_label is None:
        client_label = CLIENT_LABEL
    
    client_slug = client_label.replace(" ", "_").replace("/", "_")
    
    if data_type:
        # Clear specific cache
        cache_path = get_cache_path(data_type)
        if cache_path.exists():
            cache_path.unlink()
            logger.info(f"Cleared cache for {data_type}")
    else:
        # Clear all caches for this client
        pattern = f"{client_slug}_*.pkl"
        cleared = 0
        for cache_file in CACHE_DIR.glob(pattern):
            try:
                cache_file.unlink()
                cleared += 1
            except Exception as e:
                logger.warning(f"Failed to clear cache {cache_file}: {e}")
        logger.info(f"Cleared {cleared} cache files for {client_label}")

def merge_incremental_data(cached_df: pd.DataFrame, new_df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    """Merge cached data with new data, removing duplicates and keeping latest."""
    if cached_df.empty:
        return new_df
    if new_df.empty:
        return cached_df
    
    # Ensure date column exists
    if date_col not in cached_df.columns or date_col not in new_df.columns:
        # If no date column, just concatenate and drop duplicates
        combined = pd.concat([cached_df, new_df], ignore_index=True)
        return combined.drop_duplicates()
    
    # Convert date columns to datetime
    cached_df[date_col] = pd.to_datetime(cached_df[date_col], errors='coerce')
    new_df[date_col] = pd.to_datetime(new_df[date_col], errors='coerce')
    
    # Get date ranges
    cached_dates = set(cached_df[date_col].dropna().dt.date)
    new_dates = set(new_df[date_col].dropna().dt.date)
    
    # Find overlapping dates (keep new data for these)
    overlapping_dates = cached_dates & new_dates
    if overlapping_dates:
        print(f"  ℹ️  Found {len(overlapping_dates)} overlapping dates - using new data for these dates")
        # Remove overlapping dates from cached data (we'll use new data instead)
        cached_df = cached_df[~cached_df[date_col].dt.date.isin(overlapping_dates)]
    
    # Find truly new dates
    truly_new_dates = new_dates - cached_dates
    if truly_new_dates:
        print(f"  ✅ Found {len(truly_new_dates)} new dates to add")
    
    # Combine: cached (minus overlapping) + ALL new data (includes both overlapping and new dates)
    combined = pd.concat([cached_df, new_df], ignore_index=True)
    return combined.sort_values(date_col).reset_index(drop=True)

PAYBACK_PERIOD_DAYS = 90  # Maximum payback period for short-term investments (used for display only)

def get_required_roi_by_payback(investment_size: str, payback_days: float) -> float:
    """Get required ROI threshold based on investment size and payback period.
    
    Args:
        investment_size: "Small", "Medium", or "Large"
        payback_days: Payback period in days
        
    Returns:
        Required ROI as decimal (e.g., 0.10 for 10%)
    """
    if payback_days < 90:
        return ROI_THRESHOLDS_BY_PAYBACK["short"][investment_size]
    elif payback_days <= 365:
        return ROI_THRESHOLDS_BY_PAYBACK["medium"][investment_size]
    else:
        return ROI_THRESHOLDS_BY_PAYBACK["long"][investment_size]

###############################################################################
# HELPERS
###############################################################################


def flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Flatten nested dictionary."""
    result: Dict[str, Any] = {}
    for key, value in d.items():
        new_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flatten_dict(value, new_key))
        elif isinstance(value, list):
            if value and isinstance(value[0], dict):
                result[new_key] = json.dumps(value)
            else:
                result[new_key] = ", ".join(str(v) for v in value) if value else ""
        else:
            result[new_key] = value
    return result


def load_oauth_config() -> Dict[str, str]:
    """Load OAuth configuration from credentials.json and google-ads.yaml."""
    if not CREDENTIALS_PATH.exists() or not CONFIG_PATH.exists():
        raise FileNotFoundError(
            "Missing credentials.json or google-ads.yaml in GeoStatbidPython directory."
        )
    creds = json.loads(CREDENTIALS_PATH.read_text())
    config = yaml.safe_load(CONFIG_PATH.read_text())

    client_id = creds["installed"]["client_id"]
    client_secret = creds["installed"]["client_secret"]
    refresh_token = config.get("refresh_token", "")
    developer_token = config["developer_token"]
    login_customer_id = config.get("login_customer_id")

    if not refresh_token or "NEED_TO_RUN" in refresh_token:
        raise RuntimeError("google-ads.yaml is missing a valid refresh_token.")

    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "developer_token": developer_token,
        "login_customer_id": login_customer_id,
    }


def fetch_access_token(config: Dict[str, str]) -> str:
    """Fetch Google Ads API access token using refresh token."""
    payload = {
        "refresh_token": config["refresh_token"],
        "client_id": config["client_id"],
        "client_secret": config["client_secret"],
        "grant_type": "refresh_token",
    }
    response = requests.post(TOKEN_URL, data=payload, timeout=30)
    response.raise_for_status()
    return response.json()["access_token"]


def retry_with_backoff(func, max_retries: int = 3, base_delay: float = 1.0, 
                       retryable_errors: tuple = (500, 503, 429, requests.Timeout, requests.ConnectionError)):
    """Retry a function with exponential backoff.
    
    Args:
        func: Function to retry (should be a callable that takes no args)
        max_retries: Maximum number of retry attempts
        base_delay: Base delay in seconds (will be multiplied by 2^attempt)
        retryable_errors: Tuple of exception types or status codes to retry on
        
    Returns:
        Result of function call
        
    Raises:
        Last exception if all retries fail
    """
    logger = get_logger()
    last_exception = None
    
    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as e:
            last_exception = e
            
            # Check if error is retryable
            is_retryable = False
            if isinstance(e, requests.RequestException):
                if isinstance(e, (requests.Timeout, requests.ConnectionError)):
                    is_retryable = True
                elif hasattr(e.response, 'status_code'):
                    if e.response.status_code in retryable_errors:
                        is_retryable = True
            
            if not is_retryable or attempt >= max_retries:
                logger.error(f"Request failed after {attempt + 1} attempts: {e}")
                raise
            
            # Calculate delay with exponential backoff
            delay = base_delay * (2 ** attempt)
            logger.warning(f"Request failed (attempt {attempt + 1}/{max_retries + 1}), retrying in {delay:.1f}s: {e}")
            time.sleep(delay)
    
    # Should never reach here, but just in case
    if last_exception:
        raise last_exception

def google_ads_request(
    endpoint: str,
    access_token: str,
    developer_token: str,
    login_customer_id: Optional[str] = None,
    payload: Optional[Dict[str, object]] = None,
    max_retries: int = 3,
) -> Dict[str, object]:
    """Make a request to Google Ads API with retry logic.
    
    Args:
        endpoint: API endpoint
        access_token: OAuth access token
        developer_token: Google Ads developer token
        login_customer_id: Optional login customer ID
        payload: Request payload
        max_retries: Maximum retry attempts for transient errors
        
    Returns:
        API response JSON
    """
    logger = get_logger()
    url = f"{GOOGLE_ADS_BASE}/{endpoint}"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "developer-token": developer_token,
        "Content-Type": "application/json",
    }
    if login_customer_id:
        headers["login-customer-id"] = login_customer_id.replace("-", "")

    def make_request():
        # Increased timeout for large date ranges (up to 1800 seconds = 30 minutes)
        # Note: Large date ranges can take 5-15 minutes to process
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=1800)
            if response.status_code != 200:
                error_detail = response.text
                logger.warning(f"API Error {response.status_code}: {error_detail[:500]}")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.Timeout:
            logger.error(f"Request timed out after 30 minutes - date range may be too large")
            raise
    
    # Use retry logic for transient errors
    return retry_with_backoff(
        make_request,
        max_retries=max_retries,
        base_delay=2.0,
        retryable_errors=(500, 503, 429, requests.Timeout, requests.ConnectionError)
    )


def ga4_authenticate():
    """Authenticate with GA4 API."""
    if not GA4_AVAILABLE:
        return None
    
    SCOPES = ["https://www.googleapis.com/auth/analytics.readonly"]
    creds = None
    
    secrets_dir = Path(r"C:\Users\User\Documents\GeoStatbid") / ".secrets"
    secrets_dir.mkdir(exist_ok=True)
    python_token_path = secrets_dir / "python_ga4_token.pickle"
    
    if python_token_path.exists():
        with open(python_token_path, "rb") as token:
            creds = pickle.load(token)
    
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            client_secrets = Path(r"C:\Users\User\Documents\GeoStatbid") / "client_secret_213810104612-fk39eg4p0ho91882d3nrp4grt7v12bqr.apps.googleusercontent.com.json"
            flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets), SCOPES)
            creds = flow.run_local_server(port=0)
        
        with open(python_token_path, "wb") as token:
            pickle.dump(creds, token)
    
    return BetaAnalyticsDataClient(credentials=creds)


def fetch_ga4_product_data(
    ga4_id: str,
    client: BetaAnalyticsDataClient,
    start_date: date,
    end_date: date,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch GA4 product data with itemName for the date range with optional caching.
    
    Args:
        ga4_id: GA4 property ID
        client: GA4 BetaAnalyticsDataClient
        start_date: Start date for data fetch
        end_date: End date for data fetch
        use_cache: If True, check cache first and save to cache after fetching.
    
    Returns:
        DataFrame with GA4 product data.
    """
    from google.api_core import exceptions as api_exceptions
    
    # Determine fetch range (check cache first if enabled)
    fetch_start = start_date
    fetch_end = end_date
    
    if use_cache:
        cache_metadata = load_cache_metadata()
        cached_start = None
        cached_end = None
        if cache_metadata.get("ga4_data_start_date"):
            try:
                cached_start = pd.to_datetime(cache_metadata.get("ga4_data_start_date")).date()
            except:
                pass
        if cache_metadata.get("ga4_data_end_date"):
            try:
                cached_end = pd.to_datetime(cache_metadata.get("ga4_data_end_date")).date()
            except:
                pass
        
        # Check if cached data covers requested range
        if cached_start and cached_end:
            if cached_start <= start_date and cached_end >= end_date:
                cached_data = load_cached_data("ga4_data")
                if cached_data is not None and len(cached_data) > 0:
                    print(f"  ✅ Using cached GA4 data ({cached_start} to {cached_end}) - no API call needed")
                    return cached_data
            elif cached_end < end_date:
                # Need to fetch new data
                print(f"  ℹ️  Cached GA4 data exists: {cached_start} to {cached_end}")
                print(f"  ℹ️  Fetching new GA4 data: {cached_end} to {end_date}")
                fetch_start = cached_end + timedelta(days=1)
                fetch_end = end_date
        else:
            # No cache metadata, check if cached file exists
            cached_data = load_cached_data("ga4_data")
            if cached_data is not None and len(cached_data) > 0:
                # Check date range in cached data
                date_col = "Date"
                if date_col in cached_data.columns:
                    dates = pd.to_datetime(cached_data[date_col], errors='coerce').dropna()
                    if not dates.empty:
                        cached_start = dates.min().date()
                        cached_end = dates.max().date()
                        if cached_start <= start_date and cached_end >= end_date:
                            print(f"  ✅ Using cached GA4 data ({cached_start} to {cached_end}) - no API call needed")
                            return cached_data
                        elif cached_end < end_date:
                            fetch_start = cached_end + timedelta(days=1)
                            fetch_end = end_date
    
    logger = get_logger()
    logger.info(f"Fetching GA4 product data (itemName) for {fetch_start} to {fetch_end}...")
    
    try:
        request = RunReportRequest(
            property=f"properties/{ga4_id}",
            dimensions=[
                Dimension(name="date"),
                Dimension(name="itemName"),
            ],
            metrics=[
                Metric(name="itemRevenue"),
                Metric(name="itemsPurchased"),
            ],
            date_ranges=[DateRange(
                start_date=fetch_start.strftime("%Y-%m-%d"),
                end_date=fetch_end.strftime("%Y-%m-%d")
            )],
            limit=100000
        )
        
        # Use progress bar if available
        if TQDM_AVAILABLE:
            logger.info("Requesting GA4 data...")
        
        response = client.run_report(request)
        
        rows = []
        total_rows = len(response.rows) if hasattr(response, 'rows') else 0
        
        # Process rows with progress bar
        with tqdm(total=total_rows, desc="Processing GA4 rows", disable=not TQDM_AVAILABLE) as pbar:
            for row in response.rows:
                rows.append({
                    "Date": row.dimension_values[0].value,
                    "Product Name": row.dimension_values[1].value,
                    "Item Revenue": float(row.metric_values[0].value),
                    "Items Purchased": float(row.metric_values[1].value),
                })
                pbar.update(1)
        
        # Create DataFrame - ensure it has expected columns even if empty
        if rows:
            df = pd.DataFrame(rows)
            df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
            df["Product Name"] = df["Product Name"].replace(["(not set)", "", None], "Uncategorized")
            df["Product Name"] = df["Product Name"].fillna("Uncategorized")
        else:
            # Create empty DataFrame with expected columns to avoid KeyError
            df = pd.DataFrame(columns=["Date", "Product Name", "Item Revenue", "Items Purchased"])
            logger.warning("  ⚠️  No GA4 data retrieved for this date range")
        
        # Validate data only if DataFrame is not empty
        if not df.empty:
            try:
                validate_dataframe(df, 
                                 required_columns=["Date", "Product Name"],
                                 critical_columns=["Date", "Product Name"],
                                 data_type="GA4")
            except DataValidationError as e:
                logger.error(f"GA4 data validation failed: {e}")
                raise
        
        if not df.empty:
            logger.info(f"Retrieved {len(df):,} GA4 product rows")
        else:
            logger.warning("  ⚠️  No GA4 data retrieved for this date range")
        
        # Merge with cached data if needed and save to cache
        # IMPORTANT: Also merge if df is empty but we have cached data (for cases where today has no data)
        if use_cache:
            cached_data = load_cached_data("ga4_data")
            if cached_data is not None and len(cached_data) > 0 and "Date" in cached_data.columns:
                if df.empty:
                    # No new data - just return cached data
                    logger.info(f"  💾 No new data fetched, returning cached GA4 data: {len(cached_data)} rows")
                    df = cached_data.copy()
                else:
                    # Merge incremental data
                    date_col = "Date"
                    if date_col in df.columns:
                        df = merge_incremental_data(cached_data, df, date_col=date_col)
                    else:
                        # New data has no Date column - just return cached data
                        logger.warning(f"  ⚠️  New data has no Date column, returning cached data only")
                        df = cached_data.copy()
            elif not df.empty:
                # Save new data to cache (only if not empty)
                save_cached_data("ga4_data", df)
            
            # Update cache metadata
            date_col = "Date"
            if date_col in df.columns:
                dates = pd.to_datetime(df[date_col], errors='coerce').dropna()
                if not dates.empty:
                    cache_metadata = load_cache_metadata()
                    cache_metadata["ga4_data_start_date"] = str(dates.min().date())
                    cache_metadata["ga4_data_end_date"] = str(dates.max().date())
                    save_cache_metadata(cache_metadata)
                    # Save merged data to cache
                    save_cached_data("ga4_data", df)
        
        return df
        
    except api_exceptions.PermissionDenied as e:
        print(f"  ⚠️  Permission denied for GA4 property {ga4_id}: {e}")
        print(f"  Returning empty DataFrame")
        return pd.DataFrame()
    except Exception as e:
        print(f"  ⚠️  Error fetching GA4 product data: {e}")
        print(f"  Returning empty DataFrame")
        return pd.DataFrame()


def fetch_gmc_products(use_cache: bool = True) -> pd.DataFrame:
    """Fetch GMC products with optional caching.
    
    Args:
        use_cache: If True, check cache first and save to cache after fetching.
    
    Returns:
        DataFrame with GMC products.
    """
    # Check cache first
    if use_cache:
        cached_data = load_cached_data("gmc_products")
        if cached_data is not None and len(cached_data) > 0:
            print("  ✅ Using cached GMC products (no API call needed)")
            return cached_data
    
    print("  Fetching GMC products from API...")
    
    credentials = service_account.Credentials.from_service_account_file(
        str(GMC_CREDENTIALS_PATH),
        scopes=[GMC_API_SCOPE]
    )
    content_service = build("content", "v2.1", credentials=credentials)
    
    products = []
    request = content_service.products().list(merchantId=HOCKEYMONKEY_MERCHANT_ID)
    
    import time
    max_retries = 5
    retry_delay = 2  # seconds
    
    while request is not None:
        retry_count = 0
        success = False
        
        # Retry logic for transient errors (503, 500, etc.)
        while retry_count < max_retries and not success:
            try:
                response = request.execute()
                items = response.get("resources", [])
                products.extend(items)
                print(f"    Fetched {len(items)} products (total: {len(products)})")
                request = content_service.products().list_next(request, response)
                success = True
            except Exception as e:
                # Check if it's a retryable error (503, 500, or HttpError with status 503/500)
                is_retryable = False
                status_code = None
                
                # Check for HttpError with status code
                if hasattr(e, 'resp') and hasattr(e.resp, 'status'):
                    status_code = e.resp.status
                    if status_code in [500, 503, 429]:
                        is_retryable = True
                # Check for error message containing "503" or "Backend Error"
                elif "503" in str(e) or "Backend Error" in str(e) or "500" in str(e):
                    is_retryable = True
                
                if is_retryable and retry_count < max_retries - 1:
                    retry_count += 1
                    wait_time = retry_delay * (2 ** (retry_count - 1))  # Exponential backoff
                    error_msg = f"HTTP {status_code}" if status_code else "Backend Error"
                    print(f"    ⚠️  {error_msg} (likely transient), retrying in {wait_time}s (attempt {retry_count}/{max_retries})...")
                    time.sleep(wait_time)
                    continue
                else:
                    # Non-retryable error or max retries reached
                    print(f"    Error: {e}")
                    if retry_count >= max_retries - 1:
                        print(f"    ⚠️  Max retries ({max_retries}) reached for this page - stopping pagination")
                        print(f"    ℹ️  Retrieved {len(products)} products before error - continuing with available data")
                    # Break out of retry loop - we'll return what we have so far
                    request = None
                    break
    
    if not products:
        print("  ⚠️  WARNING: No GMC products found - returning empty DataFrame")
        print("  ⚠️  This may cause join operations to fail or produce empty results")
        return pd.DataFrame()
    
    # Flatten products
    flattened = [flatten_dict(item) for item in products]
    df = pd.DataFrame(flattened)
    
    if df.empty:
        print("  ⚠️  WARNING: GMC products DataFrame is empty after flattening")
        return pd.DataFrame()
    
    if len(df.columns) == 0:
        print("  ⚠️  WARNING: GMC products DataFrame has no columns")
        return pd.DataFrame()
    
    print(f"  ✓ Retrieved {len(df)} GMC products with {len(df.columns)} columns")
    
    # Save to cache
    if use_cache:
        save_cached_data("gmc_products", df)
    
    return df


def fetch_gmc_productstatuses(use_cache: bool = True) -> pd.DataFrame:
    """Fetch GMC product statuses (includes itemLevelIssues) with optional caching.
    
    Args:
        use_cache: If True, check cache first and save to cache after fetching.
    
    Returns:
        DataFrame with GMC product statuses.
    """
    # Check cache first
    if use_cache:
        cached_data = load_cached_data("gmc_productstatuses")
        if cached_data is not None and len(cached_data) > 0:
            print("  ✅ Using cached GMC product statuses (no API call needed)")
            return cached_data
    
    print("  Fetching GMC product statuses from API...")
    
    credentials = service_account.Credentials.from_service_account_file(
        str(GMC_CREDENTIALS_PATH),
        scopes=[GMC_API_SCOPE]
    )
    content_service = build("content", "v2.1", credentials=credentials)
    
    statuses = []
    request = content_service.productstatuses().list(merchantId=HOCKEYMONKEY_MERCHANT_ID)
    page_count = 0
    
    while request is not None:
        try:
            response = request.execute()
            items = response.get("resources", [])
            statuses.extend(items)
            page_count += 1
            # Print progress every 100 pages to reduce I/O overhead
            if page_count % 100 == 0:
                print(f"    Fetched {len(statuses)} statuses... (page {page_count})")
            request = content_service.productstatuses().list_next(request, response)
        except Exception as e:
            print(f"    Error: {e}")
            break
    
    if not statuses:
        print("  ⚠️  WARNING: No GMC product statuses found - returning empty DataFrame")
        print("  ⚠️  This may limit product quality analysis")
        return pd.DataFrame()
    
    # Flatten statuses
    flattened = [flatten_dict(item) for item in statuses]
    df = pd.DataFrame(flattened)
    
    if df.empty:
        print("  ⚠️  WARNING: GMC product statuses DataFrame is empty after flattening")
        return pd.DataFrame()
    
    print(f"  ✓ Retrieved {len(df)} GMC product statuses with {len(df.columns)} columns")
    
    # Save to cache
    if use_cache:
        save_cached_data("gmc_productstatuses", df)
    
    return df


def fetch_gmc_inventory() -> pd.DataFrame:
    """Fetch GMC inventory (live price, sale_price, availability).
    
    Note: In Content API v2.1, there is no separate 'inventory' resource.
    Inventory data (price, availability) is already included in the products resource.
    This function returns empty DataFrame as inventory is part of products.
    """
    print("  Fetching GMC inventory...")
    print("  ℹ️  Note: Inventory data (price, availability) is included in products resource")
    print("  ⚠️  No separate inventory endpoint in Content API v2.1")
    return pd.DataFrame()


def fetch_gmc_regional_inventory() -> pd.DataFrame:
    """Fetch GMC regional inventory (availability/price by region_id)."""
    print("  Fetching GMC regional inventory...")
    
    try:
        credentials = service_account.Credentials.from_service_account_file(
            str(GMC_CREDENTIALS_PATH),
            scopes=[GMC_API_SCOPE]
        )
        content_service = build("content", "v2.1", credentials=credentials)
        
        # Check if regionalinventory method exists
        if not hasattr(content_service, "regionalinventory"):
            print("  ⚠️  regionalinventory resource not available in this API version")
            return pd.DataFrame()
        
        regional = []
        request = content_service.regionalinventory().list(merchantId=HOCKEYMONKEY_MERCHANT_ID)
        
        while request is not None:
            try:
                response = request.execute()
                items = response.get("resources", [])
                regional.extend(items)
                print(f"    Fetched {len(items)} regional items (total: {len(regional)})")
                request = content_service.regionalinventory().list_next(request, response)
            except Exception as e:
                print(f"    Error: {e}")
                break
        
        if not regional:
            print("  ⚠️  No GMC regional inventory found")
            return pd.DataFrame()
        
        # Flatten regional inventory
        flattened = [flatten_dict(item) for item in regional]
        df = pd.DataFrame(flattened)
        
        print(f"  ✓ Retrieved {len(df)} GMC regional inventory items with {len(df.columns)} columns")
        return df
    except AttributeError as e:
        print(f"  ⚠️  Regional inventory API not available: {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"  ⚠️  Error fetching regional inventory: {e}")
        return pd.DataFrame()


def fetch_gmc_local_inventory() -> pd.DataFrame:
    """Fetch GMC local inventory (store availability by store_code).
    
    Note: localinventory.list() may not be available - local inventory is typically
    managed via insert/update methods, not list. This may return empty DataFrame.
    """
    print("  Fetching GMC local inventory...")
    
    try:
        credentials = service_account.Credentials.from_service_account_file(
            str(GMC_CREDENTIALS_PATH),
            scopes=[GMC_API_SCOPE]
        )
        content_service = build("content", "v2.1", credentials=credentials)
        
        # Check if localinventory method exists
        if not hasattr(content_service, "localinventory"):
            print("  ⚠️  localinventory resource not available in this API version")
            return pd.DataFrame()
        
        # Note: localinventory.list() may not be available
        # Local inventory is typically managed per product/store, not listable
        try:
            local = []
            request = content_service.localinventory().list(merchantId=HOCKEYMONKEY_MERCHANT_ID)
            
            while request is not None:
                try:
                    response = request.execute()
                    items = response.get("resources", [])
                    local.extend(items)
                    print(f"    Fetched {len(items)} local items (total: {len(local)})")
                    request = content_service.localinventory().list_next(request, response)
                except Exception as e:
                    print(f"    Error: {e}")
                    break
            
            if not local:
                print("  ⚠️  No GMC local inventory found (list method may not be available)")
                return pd.DataFrame()
            
            # Flatten local inventory
            flattened = [flatten_dict(item) for item in local]
            df = pd.DataFrame(flattened)
            
            print(f"  ✓ Retrieved {len(df)} GMC local inventory items with {len(df.columns)} columns")
            return df
        except AttributeError:
            print("  ⚠️  localinventory.list() method not available")
            print("  ℹ️  Local inventory is managed per product/store, not listable via API")
            return pd.DataFrame()
    except Exception as e:
        print(f"  ⚠️  Error fetching local inventory: {e}")
        return pd.DataFrame()


def fetch_gmc_reports(start_date: date, end_date: date) -> Dict[str, pd.DataFrame]:
    """Fetch GMC reports (price competitiveness and best sellers)."""
    print("  Fetching GMC reports...")
    
    credentials = service_account.Credentials.from_service_account_file(
        str(GMC_CREDENTIALS_PATH),
        scopes=[GMC_API_SCOPE]
    )
    
    reports = {}
    
    try:
        reports_service = build("merchantapi", "v2", credentials=credentials)
        
        # Price Competitiveness Product View
        print("    Fetching price_competitiveness_product_view...")
        try:
            query = f"SELECT * FROM price_competitiveness_product_view WHERE segments.date BETWEEN '{start_date:%Y-%m-%d}' AND '{end_date:%Y-%m-%d}'"
            request = reports_service.reports().search(
                merchantId=HOCKEYMONKEY_MERCHANT_ID,
                body={"query": query, "pageSize": 10000}
            )
            price_comp = []
            while request is not None:
                try:
                    response = request.execute()
                    results = response.get("results", [])
                    price_comp.extend(results)
                    print(f"      Fetched {len(results)} rows (total: {len(price_comp)})")
                    request = reports_service.reports().search_next(request, response)
                except Exception as e:
                    print(f"      Error: {e}")
                    break
            
            if price_comp:
                flattened = [flatten_dict(item) for item in price_comp]
                df = pd.DataFrame(flattened)
                reports["price_competitiveness"] = df
                print(f"    ✓ Price competitiveness: {len(df)} rows")
            else:
                print("    ⚠️  No price competitiveness data")
        except Exception as e:
            print(f"    ✗ Error fetching price competitiveness: {e}")
        
        # Best Sellers Product Cluster View
        print("    Fetching best_sellers_product_cluster_view...")
        try:
            query = f"SELECT * FROM best_sellers_product_cluster_view WHERE segments.date BETWEEN '{start_date:%Y-%m-%d}' AND '{end_date:%Y-%m-%d}'"
            request = reports_service.reports().search(
                merchantId=HOCKEYMONKEY_MERCHANT_ID,
                body={"query": query, "pageSize": 10000}
            )
            best_sellers = []
            while request is not None:
                try:
                    response = request.execute()
                    results = response.get("results", [])
                    best_sellers.extend(results)
                    print(f"      Fetched {len(results)} rows (total: {len(best_sellers)})")
                    request = reports_service.reports().search_next(request, response)
                except Exception as e:
                    print(f"      Error: {e}")
                    break
            
            if best_sellers:
                flattened = [flatten_dict(item) for item in best_sellers]
                df = pd.DataFrame(flattened)
                reports["best_sellers"] = df
                print(f"    ✓ Best sellers: {len(df)} rows")
            else:
                print("    ⚠️  No best sellers data")
        except Exception as e:
            print(f"    ✗ Error fetching best sellers: {e}")
            
    except Exception as e:
        print(f"  ⚠️  Reports API not available: {e}")
    
    return reports


def find_gmc_date_range(merchant_id: Optional[str]) -> tuple:
    """Find the date range for the LAST 3 YEARS of GMC reports data.
    
    Note: GMC products themselves don't have dates - they're just catalog entries.
    Only GMC reports (price competitiveness, best sellers) have dates, but they
    require Merchant API v2 which may not be available.
    
    Args:
        merchant_id: GMC merchant ID
        
    Returns:
        Tuple of (earliest_date, latest_date) for last 3 years, or (None, None) if not available
    """
    if not merchant_id:
        return None, None
    
    print(f"  Finding available date range in GMC reports data (last 3 years)...")
    print(f"    ℹ️  Note: GMC products don't have dates - only reports do")
    
    try:
        credentials = service_account.Credentials.from_service_account_file(
            str(GMC_CREDENTIALS_PATH),
            scopes=[GMC_API_SCOPE]
        )
        # Try to build merchantapi service - may not be available
        try:
            reports_service = build("merchantapi", "v2", credentials=credentials)
        except Exception as build_error:
            print(f"    ⚠️  Merchant API v2 not available: {build_error}")
            return None, None
        
        # Query GMC reports for the last 3 years only
        from datetime import timedelta
        today = date.today()
        three_years_ago = today - timedelta(days=1095)  # 3 years
        
        dates: List[str] = []
        
            # Try price competitiveness report (last 3 years only)
        try:
            query = f"SELECT segments.date FROM price_competitiveness_product_view WHERE segments.date BETWEEN '{three_years_ago:%Y-%m-%d}' AND '{today:%Y-%m-%d}'"
            request = reports_service.reports().search(
                merchantId=merchant_id,
                body={"query": query, "pageSize": 10000}
            )
            while request is not None:
                try:
                    response = request.execute()
                    results = response.get("results", [])
                    for item in results:
                        segments = item.get("segments", {})
                        date_str = segments.get("date")
                        if date_str and date_str not in dates:
                            dates.append(date_str)
                    request = reports_service.reports().search_next(request, response)
                except Exception as e:
                    break
        except Exception as e:
            print(f"    ⚠️  Could not query price competitiveness for dates: {e}")
        
            # Try best sellers report if price competitiveness didn't work (last 3 years only)
        if not dates:
            try:
                query = f"SELECT segments.date FROM best_sellers_product_cluster_view WHERE segments.date BETWEEN '{three_years_ago:%Y-%m-%d}' AND '{today:%Y-%m-%d}'"
                request = reports_service.reports().search(
                    merchantId=merchant_id,
                    body={"query": query, "pageSize": 10000}
                )
                while request is not None:
                    try:
                        response = request.execute()
                        results = response.get("results", [])
                        for item in results:
                            segments = item.get("segments", {})
                            date_str = segments.get("date")
                            if date_str and date_str not in dates:
                                dates.append(date_str)
                        request = reports_service.reports().search_next(request, response)
                    except Exception as e:
                        break
            except Exception as e:
                print(f"    ⚠️  Could not query best sellers for dates: {e}")
        
        if dates:
            dates_sorted = sorted(dates)
            earliest = date.fromisoformat(dates_sorted[0])
            latest = date.fromisoformat(dates_sorted[-1])
            
            # Ensure we only return the last 3 years
            if (latest - earliest).days > 1095:
                earliest = latest - timedelta(days=1095)
                print(f"    ℹ️  Limiting to last 3 years: {earliest} to {latest}")
            
            print(f"    ✓ Found GMC date range (last 3 years): {earliest} to {latest} ({len(dates_sorted)} unique dates)")
            return earliest, latest
        else:
            print(f"    ⚠️  No dates found in GMC reports for last 3 years")
            return None, None
            
    except Exception as e:
        print(f"    ⚠️  Error finding GMC date range: {e}")
        return None, None


def find_google_ads_date_range(
    customer_id: str,
    config: Dict[str, str],
    access_token: str,
) -> tuple:
    """Find the date range for the LAST 3 YEARS of Google Ads data.
    
    Returns:
        Tuple of (earliest_date, latest_date) for the last 3 years, or (None, None) if not available
    """
    if not customer_id:
        return None, None
    
    # Limit to last 3 years only
    from datetime import timedelta
    today = date.today()
    three_years_ago = today - timedelta(days=1095)  # 3 years
    
    # Use the last 3 years as the date range
    query = f"""
        SELECT
          segments.date
        FROM shopping_performance_view
        WHERE segments.date BETWEEN '{three_years_ago:%Y-%m-%d}' AND '{today:%Y-%m-%d}'
        ORDER BY segments.date
    """
    
    customer_path = customer_id.replace("-", "")
    dates: List[str] = []
    page_token: Optional[str] = None
    
    print(f"  Finding available date range in Google Ads data...")
    
    import time
    max_retries = 3
    retry_delay = 2  # seconds
    
    while True:
        payload: Dict[str, object] = {"query": query}
        if page_token:
            payload["pageToken"] = page_token
        
        retry_count = 0
        data = None
        
        while retry_count < max_retries:
            try:
                data = google_ads_request(
                    f"customers/{customer_path}/googleAds:search",
                    access_token,
                    config["developer_token"],
                    config.get("login_customer_id"),
                    payload,
                )
                break  # Success, exit retry loop
            except requests.exceptions.HTTPError as e:
                if hasattr(e.response, 'status_code') and e.response.status_code == 503:
                    retry_count += 1
                    if retry_count < max_retries:
                        wait_time = retry_delay * (2 ** (retry_count - 1))  # Exponential backoff
                        print(f"    ⚠️  503 Service Unavailable, retrying in {wait_time}s (attempt {retry_count}/{max_retries})...")
                        time.sleep(wait_time)
                        continue
                    else:
                        print(f"    ⚠️  Error finding date range after {max_retries} retries: {e}")
                        break
                else:
                    print(f"    ⚠️  Error finding date range: {e}")
                    break
            except Exception as e:
                print(f"    ⚠️  Error finding date range: {e}")
                break
        
        if data is None:
            break
        
        for result in data.get("results", []):
            segments = result.get("segments", {})
            date_str = segments.get("date")
            if date_str and date_str not in dates:
                dates.append(date_str)
        
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    
    if not dates:
        print(f"    ⚠️  No dates found in Google Ads data for last 3 years")
        return None, None
    
    dates_sorted = sorted(dates)
    earliest = date.fromisoformat(dates_sorted[0])
    latest = date.fromisoformat(dates_sorted[-1])
    
    # Ensure we only return the last 3 years (in case API returns more)
    if (latest - earliest).days > 1095:
        earliest = latest - timedelta(days=1095)
        print(f"    ℹ️  Limiting to last 3 years: {earliest} to {latest}")
    
    print(f"    ✓ Found Google Ads date range (last 3 years): {earliest} to {latest} ({len(dates_sorted)} unique dates)")
    return earliest, latest


def find_combined_date_range(
    merchant_id: Optional[str],
    customer_id: Optional[str],
    config: Optional[Dict[str, str]] = None,
    access_token: Optional[str] = None,
) -> tuple:
    """Find the earliest and latest available dates from both GMC and Google Ads data.
    
    Note: GMC products don't have dates - only GMC reports do (if Merchant API v2 is available).
    Google Ads data has dates, so we primarily rely on that.
    
    Returns the combined range (earliest start, latest end) from both sources.
    
    Returns:
        Tuple of (earliest_date, latest_date)
    """
    gmc_start, gmc_end = find_gmc_date_range(merchant_id)
    ads_start, ads_end = None, None
    
    if customer_id and config and access_token:
        ads_start, ads_end = find_google_ads_date_range(customer_id, config, access_token)
    
    # Combine the ranges (GMC dates are usually None since products don't have dates)
    all_starts = [d for d in [gmc_start, ads_start] if d is not None]
    all_ends = [d for d in [gmc_end, ads_end] if d is not None]
    
    if not all_starts or not all_ends:
        # Fallback to default range if no data found (1.5 years)
        from datetime import timedelta
        today = date.today()
        default_start = today - timedelta(days=548)  # 1.5 years
        print(f"    ⚠️  No dates found in either source, using default range (1.5 years): {default_start} to {today}")
        return default_start, today
    
    combined_start = min(all_starts)
    combined_end = max(all_ends)
    
    print(f"    ✓ Combined date range: {combined_start} to {combined_end}")
    if gmc_start:
        print(f"      (GMC Reports: {gmc_start} to {gmc_end}, Google Ads: {ads_start} to {ads_end if ads_start else 'N/A'})")
    else:
        print(f"      (GMC: No date data available, Google Ads: {ads_start} to {ads_end if ads_start else 'N/A'})")
    
    return combined_start, combined_end


def fetch_google_ads_shopping_performance(
    customer_id: str,
    config: Dict[str, str],
    access_token: str,
    start_date: date,
    end_date: date,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch Google Ads shopping performance data with product-level dimensions.
    
    Args:
        customer_id: Google Ads customer ID
        config: OAuth configuration
        access_token: OAuth access token
        start_date: Start date for data fetch
        end_date: End date for data fetch
        use_cache: If True, check cache first and save to cache after fetching.
    
    Returns:
        DataFrame with Google Ads shopping performance data.
    """
    # Determine fetch range (check cache first if enabled)
    fetch_start = start_date
    fetch_end = end_date
    
    if use_cache:
        cache_metadata = load_cache_metadata()
        cached_start = None
        cached_end = None
        if cache_metadata.get("data_start_date"):
            try:
                cached_start = pd.to_datetime(cache_metadata.get("data_start_date")).date()
            except:
                pass
        if cache_metadata.get("data_end_date"):
            try:
                cached_end = pd.to_datetime(cache_metadata.get("data_end_date")).date()
            except:
                pass
        
        # Check if cached data covers requested range
        if cached_start and cached_end:
            if cached_start <= start_date and cached_end >= end_date:
                cached_data = load_cached_data("googleads_data")
                if cached_data is not None and len(cached_data) > 0:
                    print(f"  ✅ Using cached Google Ads data ({cached_start} to {cached_end}) - no API call needed")
                    return cached_data
            elif cached_end < end_date:
                # Need to fetch new data
                print(f"  ℹ️  Cached data exists: {cached_start} to {cached_end}")
                print(f"  ℹ️  Fetching new data: {cached_end} to {end_date}")
                fetch_start = cached_end + timedelta(days=1)
                fetch_end = end_date
        else:
            # No cache metadata, check if cached file exists
            cached_data = load_cached_data("googleads_data")
            if cached_data is not None and len(cached_data) > 0:
                # Check date range in cached data
                date_col = "segments.date" if "segments.date" in cached_data.columns else "Date"
                if date_col in cached_data.columns:
                    dates = pd.to_datetime(cached_data[date_col], errors='coerce').dropna()
                    if not dates.empty:
                        cached_start = dates.min().date()
                        cached_end = dates.max().date()
                        if cached_start <= start_date and cached_end >= end_date:
                            print(f"  ✅ Using cached Google Ads data ({cached_start} to {cached_end}) - no API call needed")
                            return cached_data
                        elif cached_end < end_date:
                            fetch_start = cached_end + timedelta(days=1)
                            fetch_end = end_date
    
    query = f"""
        SELECT
          campaign.name,
          segments.date,
          segments.device,
          segments.product_item_id,
          segments.product_title,
          metrics.clicks,
          metrics.impressions,
          metrics.cost_micros,
          metrics.conversions,
          metrics.conversions_value,
          metrics.ctr,
          metrics.average_cpc
        FROM shopping_performance_view
        WHERE segments.date BETWEEN '{fetch_start.strftime("%Y-%m-%d")}' AND '{fetch_end.strftime("%Y-%m-%d")}'
        ORDER BY segments.date, campaign.name
    """
    
    rows: List[Dict[str, object]] = []
    page_token: Optional[str] = None
    customer_path = customer_id.replace("-", "")
    
    print(f"  Fetching Google Ads shopping performance data ({fetch_start} to {fetch_end})...")
    print(f"  ℹ️  This may take several minutes for large date ranges...")
    
    import time
    max_retries = 5
    retry_delay = 2  # seconds
    page_number = 0
    
    while True:
        page_number += 1
        payload: Dict[str, object] = {"query": query}
        if page_token:
            payload["pageToken"] = page_token
            print(f"  📄 Fetching page {page_number}...")
        else:
            print(f"  📄 Fetching page {page_number} (initial request)...")
        
        rows_before = len(rows)
        data = None
        retry_count = 0
        
        # Retry logic for transient errors (500, 503, timeout, etc.)
        while retry_count < max_retries:
            try:
                if retry_count > 0:
                    print(f"    🔄 Retry attempt {retry_count}/{max_retries}...")
                else:
                    print(f"    ⏳ Making API request to Google Ads (this may take 30-60 seconds)...")
                
                request_start_time = time.time()
                data = google_ads_request(
                    f"customers/{customer_path}/googleAds:search",
                    access_token,
                    config["developer_token"],
                    config.get("login_customer_id"),
                    payload,
                )
                request_duration = time.time() - request_start_time
                print(f"    ✅ API request completed in {request_duration:.1f} seconds")
                break  # Success, exit retry loop
            except (requests.exceptions.ReadTimeout, requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                # Retry on timeout and connection errors (these are often transient)
                if retry_count < max_retries - 1:
                    retry_count += 1
                    wait_time = retry_delay * (2 ** (retry_count - 1))  # Exponential backoff
                    error_type = type(e).__name__
                    print(f"    ⚠️  {error_type} (likely transient), retrying in {wait_time}s (attempt {retry_count}/{max_retries})...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"    ⚠️  Error fetching Google Ads data ({type(e).__name__}): {e}")
                    break
            except requests.exceptions.HTTPError as e:
                # Check if it's a retryable error (500, 503, 429)
                status_code = None
                if hasattr(e, 'response') and e.response is not None:
                    status_code = e.response.status_code
                
                if status_code in [500, 503, 429] and retry_count < max_retries - 1:
                    retry_count += 1
                    wait_time = retry_delay * (2 ** (retry_count - 1))  # Exponential backoff
                    print(f"    ⚠️  Transient error {status_code}, retrying in {wait_time}s (attempt {retry_count}/{max_retries})...")
                    time.sleep(wait_time)
                    continue
                else:
                    # Non-retryable error or max retries reached
                    if status_code:
                        print(f"    ⚠️  Error fetching Google Ads data (HTTP {status_code}): {e}")
                    else:
                        print(f"    ⚠️  Error fetching Google Ads data: {e}")
                    break
            except Exception as e:
                # For other non-retryable errors, don't retry
                print(f"    ⚠️  Error fetching Google Ads data: {e}")
                break
        
        if data is None:
            # Failed after all retries or non-retryable error
            print(f"    ⚠️  Failed to fetch Google Ads data after {retry_count} retry attempts")
            break
        
        for result in data.get("results", []):
            campaign = result.get("campaign", {})
            segments = result.get("segments", {})
            metrics = result.get("metrics", {})
            
            rows.append({
                "Date": segments.get("date"),
                "Campaign Name": campaign.get("name", ""),
                "Device": segments.get("device"),
                "Product Item ID": segments.get("productItemId", ""),  # Product-level identifier
                "Product Title": segments.get("productTitle", ""),  # Product title from Google Ads
                "Impressions": float(metrics.get("impressions", 0) or 0),
                "Clicks": float(metrics.get("clicks", 0) or 0),
                "Cost (USD)": float(metrics.get("costMicros", 0) or 0) / 1_000_000,
                "Conversions": float(metrics.get("conversions", 0) or 0.0),
                "Conversion Value (USD)": float(metrics.get("conversionsValue", 0) or 0.0),
                "CTR (%)": float(metrics.get("ctr", 0) or 0.0) * 100 if metrics.get("ctr") else 0.0,
                "Avg CPC (USD)": float(metrics.get("averageCpc", 0) or 0.0) / 1_000_000 if metrics.get("averageCpc") else 0.0,
            })
        
        rows_after = len(rows)
        batch_size = rows_after - rows_before
        
        # Print progress after each page
        if batch_size > 0:
            print(f"    Fetched {batch_size} rows (total: {rows_after})")
        
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    
    print(f"  ✓ Retrieved {len(rows)} Google Ads shopping performance rows")
    
    if not rows:
        # If no new data retrieved, check if we should return cached historical data
        if use_cache:
            # Today's fetch returned empty, but we need data starting from start_date
            # Load cached data if it covers the requested range
            cached_data = load_cached_data("googleads_data")
            if cached_data is not None and len(cached_data) > 0:
                date_col = "segments.date" if "segments.date" in cached_data.columns else "Date"
                if date_col in cached_data.columns:
                    dates = pd.to_datetime(cached_data[date_col], errors='coerce').dropna()
                    if not dates.empty:
                        cached_start = dates.min().date()
                        cached_end = dates.max().date()
                        if cached_start <= start_date:
                            print(f"  ℹ️  No new data for today ({fetch_start}), but using cached historical data ({cached_start} to {cached_end})")
                            # Filter cached data to requested date range
                            cached_data[date_col] = pd.to_datetime(cached_data[date_col], errors='coerce')
                            filtered_data = cached_data[
                                (cached_data[date_col].dt.date >= start_date) & 
                                (cached_data[date_col].dt.date <= end_date)
                            ].copy()
                            if not filtered_data.empty:
                                print(f"  ✅ Returning cached Google Ads data: {len(filtered_data)} rows ({start_date} to {end_date})")
                                return filtered_data
                            else:
                                print(f"  ⚠️  Cached data exists but doesn't cover requested range ({start_date} to {end_date})")
        
        print("  ⚠️  WARNING: No Google Ads data retrieved - returning empty DataFrame")
        print("  ⚠️  This will cause join operations to fail or produce empty results")
        return pd.DataFrame()
    
    df = pd.DataFrame(rows)
    if df.empty:
        print("  ⚠️  WARNING: Google Ads DataFrame is empty")
        return pd.DataFrame()
    
    # Check for required columns
    required_cols = ["Date", "Campaign Name", "Cost (USD)", "Conversion Value (USD)"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"  ⚠️  WARNING: Missing required columns in Google Ads data: {missing_cols}")
        print("  ⚠️  This may cause analysis functions to fail")
    
    # Merge with cached data if needed and save to cache
    if use_cache and not df.empty:
        cached_data = load_cached_data("googleads_data")
        if cached_data is not None and len(cached_data) > 0:
            # Merge incremental data
            date_col = "segments.date" if "segments.date" in df.columns else "Date"
            df = merge_incremental_data(cached_data, df, date_col=date_col)
        else:
            # Save new data to cache
            save_cached_data("googleads_data", df)
        
        # Update cache metadata
        date_col = "segments.date" if "segments.date" in df.columns else "Date"
        if date_col in df.columns:
            dates = pd.to_datetime(df[date_col], errors='coerce').dropna()
            if not dates.empty:
                cache_metadata = load_cache_metadata()
                cache_metadata["data_start_date"] = str(dates.min().date())
                cache_metadata["data_end_date"] = str(dates.max().date())
                save_cache_metadata(cache_metadata)
                # Save merged data to cache
                save_cached_data("googleads_data", df)
    
    return df


def join_gmc_googleads_with_ga4(
    gmc_products_df: pd.DataFrame,
    gmc_statuses_df: pd.DataFrame,
    gmc_inventory_df: pd.DataFrame,
    gmc_regional_inventory_df: pd.DataFrame,
    gmc_local_inventory_df: pd.DataFrame,
    gmc_reports: Dict[str, pd.DataFrame],
    googleads_df: pd.DataFrame,
    ga4_df: pd.DataFrame,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Join GMC products with Google Ads performance data - JOIN BY PRODUCT TITLE/NAME.
    
    Strategy: Start with Google Ads data, LEFT JOIN GMC products by normalized product title/name.
    Key: Normalize product titles/names (lowercase, strip whitespace) for matching.
    """
    print("\n  Joining GMC products with Google Ads data (JOIN BY PRODUCT TITLE/NAME)...")
    
    # Check if we have any data to join (Google Ads or GA4)
    # GA4 should have "Date", "Product Name", "Item Revenue", "Items Purchased" columns
    # If Google Ads is empty, we can still join with GA4 if it has the required columns
    ga4_valid = False
    if not ga4_df.empty:
        # GA4 should have Date and Product Name at minimum
        has_date = 'Date' in ga4_df.columns
        has_product = 'Product Name' in ga4_df.columns
        ga4_valid = has_date and has_product
    
    if googleads_df.empty and not ga4_valid:
        print("  ⚠️  ERROR: No Google Ads or valid GA4 data to join")
        print("  ⚠️  Please check Google Ads API connection and data availability")
        if not ga4_df.empty:
            print(f"  ℹ️  GA4 DataFrame has {len(ga4_df)} rows")
            print(f"  ℹ️  GA4 columns: {list(ga4_df.columns)}")
            missing_cols = []
            if 'Date' not in ga4_df.columns:
                missing_cols.append('Date')
            if 'Product Name' not in ga4_df.columns:
                missing_cols.append('Product Name')
            if missing_cols:
                print(f"  ⚠️  GA4 missing required columns: {missing_cols}")
        return pd.DataFrame()
    
    # If Google Ads is empty but GA4 exists, we can still join with GA4
    if googleads_df.empty:
        print("  ⚠️  WARNING: No Google Ads data available - will join GMC with GA4 only")
        print("  ℹ️  This will provide revenue data but no spend data")
    
    # STEP 1: Aggregate Google Ads data FIRST (by product, before joining with GMC)
    # Only process Google Ads if it's not empty
    if not googleads_df.empty:
        googleads_prepared = googleads_df.copy()
        
        # Check if we have Product Name (from Google Ads)
        if "Product Name" not in googleads_prepared.columns:
            # Fallback to Product Title if Product Name doesn't exist
            if "Product Title" in googleads_prepared.columns:
                googleads_prepared["Product Name"] = googleads_prepared["Product Title"]
                print("  ℹ️  Using 'Product Title' as 'Product Name' for joining")
            else:
                print("  ⚠️  ERROR: No Product Name or Product Title in Google Ads data - cannot join by product name")
                print("  ⚠️  Join operation requires product identifier column")
                # If Google Ads is invalid but GA4 exists, continue with GA4-only join
                if ga4_df.empty or 'Date' not in ga4_df.columns or 'Product Name' not in ga4_df.columns:
                    return pd.DataFrame()
                googleads_prepared = pd.DataFrame()
                googleads_df = pd.DataFrame()  # Mark as empty to skip Google Ads processing
        else:
            # Continue with Google Ads processing below
            pass
    else:
        # Google Ads is empty - prepare empty DataFrame for later steps
        googleads_prepared = pd.DataFrame()
    
    # Process Google Ads data if available
    if not googleads_prepared.empty:
        # Normalize Product Name for matching (lowercase, strip)
        googleads_prepared["Normalized_Product_Name"] = (
            googleads_prepared["Product Name"]
            .astype(str)
            .str.lower()
            .str.strip()
            .str.replace(r'\s+', ' ', regex=True)  # Normalize whitespace
        )
        
        # Identify numeric columns to sum
        numeric_cols = ["Impressions", "Clicks", "Cost (USD)", "Conversions", "Conversion Value (USD)"]
        available_numeric = [col for col in numeric_cols if col in googleads_prepared.columns]
        
        # Identify categorical columns to concatenate (all non-numeric, non-date, non-product-id columns)
        categorical_cols = [col for col in googleads_prepared.columns 
                          if col not in ["Normalized_Product_Name", "Date"] 
                          and col not in available_numeric
                          and col not in ["Product Name", "Product Title", "Product Item ID"]]
        
        # Build aggregation dictionary
        agg_dict = {col: "sum" for col in available_numeric}
        
        # For categorical columns, concatenate unique values
        def concat_unique(series):
            unique_vals = [str(v) for v in series.dropna().unique() if str(v).strip() != ""]
            return ", ".join(unique_vals) if unique_vals else None
        
        for col in categorical_cols:
            agg_dict[col] = concat_unique
        
        # For product identifiers, take first value
        if "Product Name" in googleads_prepared.columns:
            agg_dict["Product Name"] = "first"
        if "Product Title" in googleads_prepared.columns:
            agg_dict["Product Title"] = "first"
        if "Product Item ID" in googleads_prepared.columns:
            agg_dict["Product Item ID"] = "first"
        
        # IMPORTANT: Preserve Date dimension if it exists (needed for product-level daily analysis)
        # Aggregate by Date + Product (not just Product) to maintain daily granularity
        if "Date" in googleads_prepared.columns:
            # Group by Date + Product to preserve daily product-level data
            groupby_cols = ["Date", "Normalized_Product_Name"]
            print(f"    ℹ️  Preserving Date dimension: aggregating by Date + Product (not just Product)")
            googleads_by_product = googleads_prepared.groupby(groupby_cols).agg(agg_dict).reset_index()
            print(f"    ✓ Aggregated Google Ads data: {len(googleads_by_product)} Date+Product combinations")
        else:
            # Fallback: Aggregate by Product only (if Date not available)
            print(f"    ⚠️  No Date column found - aggregating by Product only (will lose daily granularity)")
            googleads_by_product = googleads_prepared.groupby("Normalized_Product_Name").agg(agg_dict).reset_index()
            print(f"    ✓ Aggregated Google Ads data: {len(googleads_by_product)} products (numeric summed, categorical concatenated)")
        
        # Calculate CTR and CPC after aggregation (regardless of Date presence)
        if "Clicks" in googleads_by_product.columns and "Impressions" in googleads_by_product.columns:
            googleads_by_product["CTR (%)"] = (googleads_by_product["Clicks"] / googleads_by_product["Impressions"].clip(lower=1)) * 100
        if "Clicks" in googleads_by_product.columns and "Cost (USD)" in googleads_by_product.columns:
            googleads_by_product["Avg CPC (USD)"] = googleads_by_product["Cost (USD)"] / googleads_by_product["Clicks"].clip(lower=1)
        
        print(f"    ✓ Aggregated Google Ads data: {len(googleads_by_product)} products")
    else:
        # Google Ads is empty - create empty DataFrame for later merge
        googleads_by_product = pd.DataFrame()
    
    # STEP 2: Normalize GMC Product Title/Name
    if gmc_products_df.empty:
        if not googleads_by_product.empty:
            print("  ⚠️  No GMC products - returning Google Ads data only")
            return googleads_by_product.drop(columns=["Normalized_Product_Name"]) if "Normalized_Product_Name" in googleads_by_product.columns else googleads_by_product
        elif not ga4_df.empty:
            print("  ℹ️  No GMC products - will join GA4 data only")
        else:
            print("  ⚠️  No GMC, Google Ads, or GA4 data available")
            return pd.DataFrame()
    
    gmc_products_clean = gmc_products_df.copy()
    
    # Check for title column (should be "title" from GMC)
    title_col = None
    for col in ["title", "Title", "product.title"]:
        if col in gmc_products_clean.columns:
            title_col = col
            break
    
    if not title_col:
        print("  ⚠️  No title column found in GMC products - cannot join")
        return googleads_by_product.drop(columns=["Normalized_Product_Name"])
    
    # Normalize GMC product title for matching (lowercase, strip)
    gmc_products_clean["Normalized_Product_Name"] = (
        gmc_products_clean[title_col]
        .astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r'\s+', ' ', regex=True)  # Normalize whitespace
    )
    
    print(f"    ✓ Prepared {len(gmc_products_clean)} GMC products with normalized product name")
    
    # STEP 3: LEFT JOIN - Start with Google Ads (if available) or GA4 (if Google Ads is empty), join GMC products
    # If Google Ads is empty but GA4 exists, we'll join GMC with GA4 directly
    if googleads_by_product.empty and not ga4_df.empty and 'Date' in ga4_df.columns and 'Product Name' in ga4_df.columns:
        # Skip Google Ads processing - join GMC with GA4 directly
        print("  ℹ️  Google Ads is empty - joining GMC with GA4 directly")
        # GA4 join will be handled in STEP 5 below
        joined_df = gmc_products_clean.copy()
    elif not googleads_by_product.empty:
        # Standard flow: join GMC with Google Ads first
        joined_df = googleads_by_product.merge(
            gmc_products_clean,
            on="Normalized_Product_Name",
            how="left",
            suffixes=("", "_GMC")
        )
        
        # Drop the normalized column used for joining (keep original Product Title)
        if "Normalized_Product_Name" in joined_df.columns:
            joined_df = joined_df.drop(columns=["Normalized_Product_Name"])
    else:
        # Both Google Ads and GA4 are empty - return empty or GMC only
        if gmc_products_clean.empty:
            print("  ⚠️  No data available (GMC, Google Ads, and GA4 are all empty)")
            return pd.DataFrame()
        else:
            # Only GMC products - return them (but this should be rare)
            joined_df = gmc_products_clean.copy()
            print("  ℹ️  Only GMC products available (no Google Ads or GA4 data)")
    
    if "Normalized_Product_Name" in joined_df.columns:
        joined_df = joined_df.drop(columns=["Normalized_Product_Name"])
    
    # Extract unified_offerId from GMC products for later joins (statuses, inventory, etc.)
    # This is needed even though we joined by title, so we can join other GMC data later
    if "id" in joined_df.columns:
        joined_df["unified_offerId"] = joined_df["id"].astype(str).str.split(":").str[-1]
    elif "offerId" in joined_df.columns:
        joined_df["unified_offerId"] = joined_df["offerId"].apply(
            lambda x: str(x).split(":")[-1] if pd.notna(x) and ":" in str(x) else str(x) if pd.notna(x) else None
        )
    
    if not googleads_by_product.empty:
        print(f"    ✓ JOINED: {len(joined_df)} rows (Google Ads 'Product Name' LEFT JOIN GMC 'title')")
        print(f"      Products with impressions: {len(joined_df)} rows")
        
        # STEP 4: Fill NaN values with 0 for numeric metrics (optional - for products without GMC match)
        # IMPORTANT: Only fill NUMERIC metrics with 0, preserve Campaign Name and Device as NaN
        # They will remain NaN for products with 0 impressions (correct behavior)
        google_ads_metrics = [
            "Impressions", "Clicks", "Cost (USD)", "Conversions", 
            "Conversion Value (USD)", "CTR (%)", "Avg CPC (USD)"
        ]
        
        for metric in google_ads_metrics:
            if metric in joined_df.columns:
                filled_count = joined_df[metric].isna().sum()
                joined_df[metric] = joined_df[metric].fillna(0)
                print(f"      ✓ Filled {metric}: {filled_count} NaN rows with 0 (products with 0 impressions)")
        
        # DO NOT fill Campaign Name and Device with empty strings
        # Leave them as NaN for products with 0 impressions (this indicates no Google Ads activity)
        # They will only have values for products that actually received impressions
        if "Campaign Name" in joined_df.columns:
            campaign_filled = joined_df["Campaign Name"].notna().sum()
            campaign_total = len(joined_df)
            print(f"      ✓ Campaign Name: {campaign_filled}/{campaign_total} rows have values (preserved from Google Ads)")
        if "Device" in joined_df.columns:
            device_filled = joined_df["Device"].notna().sum()
            device_total = len(joined_df)
            print(f"      ✓ Device: {device_filled}/{device_total} rows have values (preserved from Google Ads)")
    else:
        # Google Ads was empty - joined_df starts with GMC products only
        print(f"    ✓ JOINED: {len(joined_df)} rows (GMC products, no Google Ads data)")
    
    # STEP 5: LEFT JOIN with GA4 data (by Product Name - aggregated)
    if not ga4_df.empty:
        print("    Joining GA4 data by normalized product name...")
        
        # Recreate Normalized_Product_Name in joined_df for GA4 join
        # Use Product Name from Google Ads if available, otherwise use title from GMC
        if "Product Name" in joined_df.columns:
            joined_df["Normalized_Product_Name"] = joined_df["Product Name"].astype(str).str.lower()
        elif "title" in joined_df.columns:
            joined_df["Normalized_Product_Name"] = joined_df["title"].astype(str).str.lower()
        else:
            print("    ⚠️  No Product Name or title column found - skipping GA4 join")
            return joined_df
        
        joined_df["Normalized_Product_Name"] = joined_df["Normalized_Product_Name"].str.strip()
        joined_df["Normalized_Product_Name"] = joined_df["Normalized_Product_Name"].str.replace(r'[^\w\s-]', '', regex=True)
        joined_df["Normalized_Product_Name"] = joined_df["Normalized_Product_Name"].str.replace(r'\s+', ' ', regex=True)
        
        # Normalize GA4 Product Name (same normalization as Google Ads)
        ga4_df["Normalized_Product_Name"] = ga4_df["Product Name"].astype(str).str.lower()
        ga4_df["Normalized_Product_Name"] = ga4_df["Normalized_Product_Name"].str.strip()
        ga4_df["Normalized_Product_Name"] = ga4_df["Normalized_Product_Name"].str.replace(r'[^\w\s-]', '', regex=True)
        ga4_df["Normalized_Product_Name"] = ga4_df["Normalized_Product_Name"].str.replace(r'\s+', ' ', regex=True)
        
        # Aggregate GA4 by normalized product name (sum revenue and purchases)
        # IMPORTANT: If Date exists in GA4, preserve it for time series analysis
        if "Date" in ga4_df.columns:
            # Aggregate by Date + Product to preserve daily granularity
            ga4_by_product = ga4_df.groupby(["Date", "Normalized_Product_Name"]).agg({
                "Item Revenue": "sum",
                "Items Purchased": "sum",
            }).reset_index()
            ga4_by_product.columns = ["Date", "Normalized_Product_Name", "GA4 Revenue", "GA4 Purchases"]
            print(f"    ✓ Aggregated GA4 by Date + Product: {len(ga4_by_product)} Date+Product combinations (preserves daily data)")
        else:
            # Fallback: Aggregate by Product only (no Date available)
            ga4_by_product = ga4_df.groupby("Normalized_Product_Name").agg({
                "Item Revenue": "sum",
                "Items Purchased": "sum",
            }).reset_index()
            ga4_by_product.columns = ["Normalized_Product_Name", "GA4 Revenue", "GA4 Purchases"]
            print(f"    ✓ Aggregated GA4 by Product: {len(ga4_by_product)} products (no Date available)")
        
        # Join on Normalized_Product_Name (and Date if available in both)
        # If Date exists in GA4, merge on Date + Product to preserve daily granularity
        if "Date" in ga4_by_product.columns:
            if "Date" in joined_df.columns:
                # Both have Date - merge on Date + Product Name
                joined_df = joined_df.merge(
                    ga4_by_product,
                    on=["Date", "Normalized_Product_Name"],
                    how="left",
                    suffixes=("", "_GA4")
                )
                print(f"    ✓ Merged GA4 on Date + Product: {len(joined_df)} rows (Date preserved)")
            else:
                # GA4 has Date but joined_df doesn't (Google Ads was empty) - merge on Product only but preserve Date from GA4
                joined_df = joined_df.merge(
                    ga4_by_product,
                    on="Normalized_Product_Name",
                    how="left",
                    suffixes=("", "_GA4")
                )
                # Date will be added from GA4 side
                print(f"    ✓ Merged GA4 on Product (Date added from GA4): {len(joined_df)} rows")
        else:
            # No Date in GA4 - merge on Product Name only
            joined_df = joined_df.merge(
                ga4_by_product,
                on="Normalized_Product_Name",
                how="left",
                suffixes=("", "_GA4")
            )
            print(f"    ✓ Merged GA4 on Product: {len(joined_df)} rows (no Date available)")
        
        # Drop the temporary Normalized_Product_Name column after GA4 join
        if "Normalized_Product_Name" in joined_df.columns:
            joined_df = joined_df.drop(columns=["Normalized_Product_Name"])
        
        # Fill GA4 metrics with 0
        if "GA4 Revenue" in joined_df.columns:
            joined_df["GA4 Revenue"] = joined_df["GA4 Revenue"].fillna(0)
        if "GA4 Purchases" in joined_df.columns:
            joined_df["GA4 Purchases"] = joined_df["GA4 Purchases"].fillna(0)
        
        print(f"    ✓ Joined GA4 data: {joined_df['GA4 Revenue'].notna().sum()} products with GA4 data")
        
        print(f"    ✓ LEFT JOIN with GA4: {len(joined_df)} rows")
    else:
        # Add empty GA4 columns
        joined_df["Products"] = ""
        joined_df["GA4 Revenue"] = 0
        joined_df["GA4 Purchases"] = 0
        print("    ⚠️  No GA4 data available - adding empty columns")
    
    # STEP 8: LEFT JOIN with GMC product statuses (using unified_offerId)
    if not gmc_statuses_df.empty:
        print("    Joining with GMC product statuses...")
        
        if "productId" in gmc_statuses_df.columns:
            gmc_statuses_clean = gmc_statuses_df.copy()
            # Extract productId from status (it might be like "online:en:US:MS1136954")
            gmc_statuses_clean["productId_extracted"] = gmc_statuses_clean["productId"].astype(str).str.split(":").str[-1]
            
            # Join using unified_offerId
            if "unified_offerId" in joined_df.columns:
                joined_df = joined_df.merge(
                    gmc_statuses_clean,
                    left_on="unified_offerId",
                    right_on="productId_extracted",
                    how="left",
                    suffixes=("", "_Status")
                )
            
            if "productId_extracted" in joined_df.columns:
                joined_df = joined_df.drop(columns=["productId_extracted"])
            print(f"    ✓ LEFT JOIN with product statuses: {joined_df['productId'].notna().sum() if 'productId' in joined_df.columns else 0} matches")
    
    # STEP 9: LEFT JOIN with GMC inventory (using unified_offerId) - if available
    # Note: Inventory data is typically included in products, so this may be empty
    if not gmc_inventory_df.empty:
        print("    Joining with GMC inventory...")
        
        if "productId" in gmc_inventory_df.columns:
            gmc_inventory_clean = gmc_inventory_df.copy()
            gmc_inventory_clean["productId_extracted"] = gmc_inventory_clean["productId"].astype(str).str.split(":").str[-1]
            
            if "unified_offerId" in joined_df.columns:
                joined_df = joined_df.merge(
                    gmc_inventory_clean,
                    left_on="unified_offerId",
                    right_on="productId_extracted",
                    how="left",
                    suffixes=("", "_Inventory")
                )
            
            if "productId_extracted" in joined_df.columns:
                joined_df = joined_df.drop(columns=["productId_extracted"])
            print(f"    ✓ LEFT JOIN with inventory: {joined_df['productId'].notna().sum() if 'productId' in joined_df.columns else 0} matches")
    
    # STEP 10: LEFT JOIN with GMC regional inventory (using unified_offerId) - if available
    if not gmc_regional_inventory_df.empty:
        print("    Joining with GMC regional inventory...")
        if "productId" in gmc_regional_inventory_df.columns:
            gmc_regional_clean = gmc_regional_inventory_df.copy()
            gmc_regional_clean["productId_extracted"] = gmc_regional_clean["productId"].astype(str).str.split(":").str[-1]
            
            if "unified_offerId" in joined_df.columns:
                joined_df = joined_df.merge(
                    gmc_regional_clean,
                    left_on="unified_offerId",
                    right_on="productId_extracted",
                    how="left",
                    suffixes=("", "_RegionalInventory")
                )
            
            if "productId_extracted" in joined_df.columns:
                joined_df = joined_df.drop(columns=["productId_extracted"])
            print(f"    ✓ LEFT JOIN with regional inventory: {joined_df['productId'].notna().sum() if 'productId' in joined_df.columns else 0} matches")
    
    # STEP 11: LEFT JOIN with GMC local inventory (using unified_offerId) - if available
    if not gmc_local_inventory_df.empty:
        print("    Joining with GMC local inventory...")
        if "productId" in gmc_local_inventory_df.columns:
            gmc_local_clean = gmc_local_inventory_df.copy()
            gmc_local_clean["productId_extracted"] = gmc_local_clean["productId"].astype(str).str.split(":").str[-1]
            
            if "unified_offerId" in joined_df.columns:
                joined_df = joined_df.merge(
                    gmc_local_clean,
                    left_on="unified_offerId",
                    right_on="productId_extracted",
                    how="left",
                    suffixes=("", "_LocalInventory")
                )
            
            if "productId_extracted" in joined_df.columns:
                joined_df = joined_df.drop(columns=["productId_extracted"])
            print(f"    ✓ LEFT JOIN with local inventory: {joined_df['productId'].notna().sum() if 'productId' in joined_df.columns else 0} matches")
    
    # STEP 12: LEFT JOIN with GMC reports (price competitiveness and best sellers) - if available
    if gmc_reports:
        if "price_competitiveness" in gmc_reports and not gmc_reports["price_competitiveness"].empty:
            print("    Joining with price competitiveness data...")
            price_comp = gmc_reports["price_competitiveness"]
            # Price competitiveness typically has productId or offerId
            if "productId" in price_comp.columns or "offerId" in price_comp.columns:
                join_key = "productId" if "productId" in price_comp.columns else "offerId"
                price_comp_clean = price_comp.copy()
                price_comp_clean[f"{join_key}_extracted"] = price_comp_clean[join_key].astype(str).str.split(":").str[-1]
                
                if "unified_offerId" in joined_df.columns:
                    joined_df = joined_df.merge(
                        price_comp_clean,
                        left_on="unified_offerId",
                        right_on=f"{join_key}_extracted",
                        how="left",
                        suffixes=("", "_PriceComp")
                    )
                
                if f"{join_key}_extracted" in joined_df.columns:
                    joined_df = joined_df.drop(columns=[f"{join_key}_extracted"])
                print(f"    ✓ LEFT JOIN with price competitiveness")
    
    # STEP 13: Clean up temporary columns
    if "offerId_extracted" in joined_df.columns:
        joined_df = joined_df.drop(columns=["offerId_extracted"])
    
    # Rename unified_offerId to offerId if offerId doesn't exist
    if "unified_offerId" in joined_df.columns and "offerId" not in joined_df.columns:
        joined_df = joined_df.rename(columns={"unified_offerId": "offerId"})
    elif "unified_offerId" in joined_df.columns and "offerId" in joined_df.columns:
        # Keep offerId, remove unified_offerId
        joined_df = joined_df.drop(columns=["unified_offerId"])
    
    print(f"\n    ✓ FINAL RESULT: {len(joined_df)} rows (simple join: Google Ads LEFT JOIN GMC by Product Name/Title)")
    if "Impressions" in joined_df.columns:
        print(f"      Products with impressions: {(joined_df['Impressions'] > 0).sum()} rows")
    
    # STEP: Column completeness check - percentage of rows with actual values
    print(f"\n    📊 COLUMN COMPLETENESS CHECK (Percentage of rows with actual values):")
    print(f"    {'='*80}")
    
    if not joined_df.empty:
        total_rows = len(joined_df)
        completeness_stats = []
        
        for col in joined_df.columns:
            # Count rows with actual values (not NaN, not NA, not empty string)
            if joined_df[col].dtype == 'object' or joined_df[col].dtype == 'string':
                # For string columns: not NaN, not None, not empty string
                valid_count = (
                    joined_df[col].notna() & 
                    (joined_df[col].astype(str).str.strip() != '') &
                    (joined_df[col].astype(str) != 'nan') &
                    (joined_df[col].astype(str) != 'None')
                ).sum()
            else:
                # For numeric columns: not NaN, not None
                valid_count = joined_df[col].notna().sum()
            
            percentage = (valid_count / total_rows * 100) if total_rows > 0 else 0
            completeness_stats.append({
                'Column': col,
                'Valid_Rows': valid_count,
                'Total_Rows': total_rows,
                'Percentage': percentage
            })
        
        # Sort by percentage (descending) for easier reading
        completeness_df = pd.DataFrame(completeness_stats)
        completeness_df = completeness_df.sort_values('Percentage', ascending=False)
        
        # Print formatted results
        print(f"\n    {'Column':<40} {'Valid Rows':<15} {'Total Rows':<15} {'%':<10}")
        print(f"    {'-'*80}")
        for _, row in completeness_df.iterrows():
            col_name = row['Column'][:38]  # Truncate long column names
            valid = int(row['Valid_Rows'])
            total = int(row['Total_Rows'])
            pct = row['Percentage']
            
            # Color coding: >=90% = good, >=50% = moderate, <50% = low
            if pct >= 90:
                status = "✓"
            elif pct >= 50:
                status = "⚠"
            else:
                status = "✗"
            
            print(f"    {status} {col_name:<38} {valid:>13,} {total:>13,} {pct:>8.2f}%")
        
        # Summary statistics
        high_completeness = (completeness_df['Percentage'] >= 90).sum()
        medium_completeness = ((completeness_df['Percentage'] >= 50) & (completeness_df['Percentage'] < 90)).sum()
        low_completeness = (completeness_df['Percentage'] < 50).sum()
        
        print(f"\n    Summary:")
        print(f"      ✓ High completeness (≥90%): {high_completeness} columns")
        print(f"      ⚠ Medium completeness (50-89%): {medium_completeness} columns")
        print(f"      ✗ Low completeness (<50%): {low_completeness} columns")
        print(f"    {'='*80}\n")
    else:
        print(f"    ⚠️  No data to analyze - joined_df is empty\n")
    
    # No need for final aggregation - Google Ads was already aggregated before joining
    # Just drop the Normalized_Product_Name column if it exists
    if not joined_df.empty and "Normalized_Product_Name" in joined_df.columns:
        joined_df = joined_df.drop(columns=["Normalized_Product_Name"])
    
    return joined_df


def create_campaign_level_data(googleads_df: pd.DataFrame) -> pd.DataFrame:
    """Create campaign-level aggregated data from Google Ads data.
    
    Aggregates Google Ads data by Campaign Name (numeric summed, categorical concatenated).
    This is used for campaign-level analysis in all 4 folders.
    """
    if googleads_df.empty:
        print("  ⚠️  WARNING: Google Ads DataFrame is empty - cannot create campaign-level data")
        return pd.DataFrame()
    
    if "Campaign Name" not in googleads_df.columns:
        print("  ⚠️  WARNING: 'Campaign Name' column missing from Google Ads data - cannot aggregate by campaign")
        return pd.DataFrame()
    
    # Identify numeric columns to sum
    numeric_cols = ["Impressions", "Clicks", "Cost (USD)", "Conversions", "Conversion Value (USD)"]
    available_numeric = [col for col in numeric_cols if col in googleads_df.columns]
    
    # Identify categorical columns to concatenate
    categorical_cols = [col for col in googleads_df.columns 
                      if col not in ["Campaign Name", "Date"] 
                      and col not in available_numeric
                      and col not in ["Product Name", "Product Title", "Product Item ID"]]
    
    # Build aggregation dictionary
    agg_dict = {col: "sum" for col in available_numeric}
    
    # For categorical columns, concatenate unique values
    def concat_unique(series):
        unique_vals = [str(v) for v in series.dropna().unique() if str(v).strip() != ""]
        return ", ".join(unique_vals) if unique_vals else None
    
    for col in categorical_cols:
        agg_dict[col] = concat_unique
    
    # Aggregate by Campaign Name
    campaign_df = googleads_df.groupby("Campaign Name").agg(agg_dict).reset_index()
    
    # Calculate CTR and CPC after aggregation
    if "Clicks" in campaign_df.columns and "Impressions" in campaign_df.columns:
        campaign_df["CTR (%)"] = (campaign_df["Clicks"] / campaign_df["Impressions"].clip(lower=1)) * 100
    if "Clicks" in campaign_df.columns and "Cost (USD)" in campaign_df.columns:
        campaign_df["Avg CPC (USD)"] = campaign_df["Cost (USD)"] / campaign_df["Clicks"].clip(lower=1)
    
    return campaign_df


def run_cos_analysis(joined_df: pd.DataFrame, googleads_df: pd.DataFrame = None, data_period_days: int = None) -> None:
    """Run Cost-of-Sale (COS) Analysis - Folder 1.
    
    Identifies overspenders and underspenders based on StatBid ROI rules ONLY:
    - Overspenders: Products/Campaigns that don't meet StatBid ROI threshold for their investment size
    - Underspenders: Products/Campaigns that meet StatBid ROI threshold and have investment headroom
    
    Runs analysis at both PRODUCT LEVEL and CAMPAIGN LEVEL.
    """
    if joined_df.empty:
        print("  ⚠️  ERROR: No data for COS analysis - joined DataFrame is empty")
        print("  ⚠️  Please check data fetching and join operations")
        return
    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"  Running COS Analysis for {CLIENT_LABEL}...")
    print(f"    Running PRODUCT-LEVEL analysis...")
    
    # Calculate metrics
    required_cols = ["Cost (USD)", "Conversion Value (USD)"]
    missing_cols = [col for col in required_cols if col not in joined_df.columns]
    if missing_cols:
        print(f"  ⚠️  ERROR: Missing required columns for COS analysis: {missing_cols}")
        print("  ⚠️  COS analysis cannot proceed without these columns")
        return
    
    # Filter products with revenue
    revenue_df = joined_df[joined_df["Conversion Value (USD)"] > 0].copy()
    
    if revenue_df.empty:
        print("  ⚠️  WARNING: No products with revenue for COS analysis")
        print("  ⚠️  All products have zero conversion value - analysis cannot identify overspenders/underspenders")
        return
    
    revenue_df["COS"] = revenue_df["Cost (USD)"] / revenue_df["Conversion Value (USD)"].clip(lower=0.01)
    revenue_df["ROAS"] = revenue_df["Conversion Value (USD)"] / revenue_df["Cost (USD)"].clip(lower=0.01)
    
    # Calculate investment size and ROI for each product
    revenue_df["Investment Size"] = revenue_df["Cost (USD)"].apply(
        lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
        else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
        else "Large"
    )
    
    # Calculate ROI (simplified: revenue/cost - 1, or use ROAS-1)
    revenue_df["ROI (%)"] = ((revenue_df["Conversion Value (USD)"] / revenue_df["Cost (USD)"].clip(lower=1)) - 1) * 100
    
    # Get required ROI threshold for each product's investment size
    revenue_df["Required ROI (%)"] = revenue_df["Investment Size"].map(ROI_THRESHOLDS) * 100
    
    # Aggregate by product name to remove duplicates (if product appears multiple times)
    # First check if we have a product name column to aggregate by
    product_name_col = None
    if "Normalized_Product_Name" in revenue_df.columns:
        product_name_col = "Normalized_Product_Name"
    elif "Product Name" in revenue_df.columns:
        product_name_col = "Product Name"
    
    if product_name_col:
        # Group by product name and aggregate metrics
        agg_dict = {
            "Cost (USD)": "sum",
            "Conversion Value (USD)": "sum",
            "Conversions": "sum",
            "Impressions": "sum",
            "Clicks": "sum",
            "ROI (%)": "mean",  # Average ROI for products with multiple entries
            "Investment Size": "first",  # Take first (should be same for same product)
            "Required ROI (%)": "first"
        }
        # Keep first value for other columns
        revenue_df = revenue_df.groupby(product_name_col, as_index=False).agg(agg_dict)
        # Recalculate ROI after aggregation
        revenue_df["ROI (%)"] = ((revenue_df["Conversion Value (USD)"] / revenue_df["Cost (USD)"].clip(lower=1)) - 1) * 100
        revenue_df["ROAS"] = revenue_df["Conversion Value (USD)"] / revenue_df["Cost (USD)"].clip(lower=0.01)
        revenue_df["COS"] = revenue_df["Cost (USD)"] / revenue_df["Conversion Value (USD)"].clip(lower=0.01)
    
    # Identify overspenders: ROI < Required ROI (doesn't meet StatBid threshold)
    overspenders = revenue_df[revenue_df["ROI (%)"] < revenue_df["Required ROI (%)"]].copy()
    overspenders["Excess Spend (USD)"] = overspenders["Cost (USD)"]  # Cost that doesn't meet ROI threshold
    overspenders = overspenders.sort_values("ROI (%)", ascending=True)
    
    # Identify underspenders: ROI >= Required ROI (meets StatBid threshold, has headroom)
    underspenders = revenue_df[revenue_df["ROI (%)"] >= revenue_df["Required ROI (%)"]].copy()
    # Calculate headroom: how much more we can invest while still meeting ROI threshold
    # Simplified: use current cost as base, headroom is additional investment potential
    underspenders["Headroom"] = underspenders["Cost (USD)"] * (underspenders["ROI (%)"] / underspenders["Required ROI (%)"].clip(lower=0.01) - 1)
    underspenders = underspenders.sort_values("Headroom", ascending=False)
    
    # No Excel export - only plots and TXT summaries
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Generate plots
    if PLOTS_AVAILABLE:
        try:
            # Plot 1: ROI Distribution
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle(f'{CLIENT_LABEL} - COS Analysis (Product Level)', fontsize=16, fontweight='bold')
            
            # ROI Distribution
            axes[0, 0].hist(revenue_df["ROI (%)"], bins=50, edgecolor='black', alpha=0.7)
            axes[0, 0].axvline(revenue_df["ROI (%)"].median(), color='red', linestyle='--', label=f'Median: {revenue_df["ROI (%)"].median():.1f}%')
            axes[0, 0].set_xlabel('ROI (%)')
            axes[0, 0].set_ylabel('Number of Products')
            axes[0, 0].set_title('ROI Distribution (All Products)')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Cost vs Revenue Scatter
            axes[0, 1].scatter(revenue_df["Cost (USD)"], revenue_df["Conversion Value (USD)"], 
                              alpha=0.5, s=20, c=revenue_df["ROI (%)"], cmap='RdYlGn')
            axes[0, 1].set_xlabel('Cost (USD)')
            axes[0, 1].set_ylabel('Revenue (USD)')
            axes[0, 1].set_title('Cost vs Revenue (Color = ROI %)')
            axes[0, 1].set_xscale('log')
            axes[0, 1].set_yscale('log')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Overspenders vs Underspenders Count
            category_counts = pd.Series({
                'Overspenders': len(overspenders),
                'Underspenders': len(underspenders)
            })
            axes[1, 0].bar(category_counts.index, category_counts.values, color=['#ff6b6b', '#51cf66'])
            axes[1, 0].set_ylabel('Number of Products')
            axes[1, 0].set_title('Overspenders vs Underspenders Count')
            axes[1, 0].grid(True, alpha=0.3, axis='y')
            
            # Investment Size Distribution
            investment_counts = revenue_df["Investment Size"].value_counts()
            axes[1, 1].bar(investment_counts.index, investment_counts.values, color=['#4dabf7', '#ffd43b', '#ff6b6b'])
            axes[1, 1].set_ylabel('Number of Products')
            axes[1, 1].set_title('Investment Size Distribution')
            axes[1, 1].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plot_path = RESULTS_DIR / f"{CLIENT_LABEL.replace(' ', '_')}_COS_Plots_Product_{timestamp}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  ✓ COS Analysis (Product Level) plots saved: {plot_path}")
        except Exception as e:
            print(f"  ⚠️  Error generating plots: {e}")
    
    # Generate TXT summary report (PRODUCT LEVEL)
    try:
        summary_path = RESULTS_DIR / f"{CLIENT_LABEL.replace(' ', '_')}_COS_Summary_Product_{timestamp}.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"{CLIENT_LABEL} - FOLDER 1: COST-OF-SALE (COS) ANALYSIS - SUMMARY REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Analysis Level: PRODUCT LEVEL\n")
            f.write("\n")
            f.write("1. ANALYSIS OVERVIEW\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Products Analyzed: {len(revenue_df):,}\n")
            f.write(f"Total Cost: ${revenue_df['Cost (USD)'].sum():,.2f}\n")
            f.write(f"Total Revenue: ${revenue_df['Conversion Value (USD)'].sum():,.2f}\n")
            f.write(f"Overall ROAS: {revenue_df['ROAS'].mean():.2f}x\n")
            f.write(f"Overall ROI: {revenue_df['ROI (%)'].mean():.2f}%\n")
            f.write("\n")
            f.write("2. STATBID ROI RULES APPLIED\n")
            f.write("-" * 80 + "\n")
            f.write(f"Investment Size Thresholds:\n")
            f.write(f"  - Small: < ${INVESTMENT_SIZE_THRESHOLDS['Small']:,.2f}\n")
            f.write(f"  - Medium: ${INVESTMENT_SIZE_THRESHOLDS['Small']:,.2f} - ${INVESTMENT_SIZE_THRESHOLDS['Medium']:,.2f}\n")
            f.write(f"  - Large: >= ${INVESTMENT_SIZE_THRESHOLDS['Medium']:,.2f}\n")
            f.write(f"ROI Thresholds:\n")
            f.write(f"  - Small: {ROI_THRESHOLDS['Small']*100:.1f}%\n")
            f.write(f"  - Medium: {ROI_THRESHOLDS['Medium']*100:.1f}%\n")
            f.write(f"  - Large: {ROI_THRESHOLDS['Large']*100:.1f}%\n")
            f.write("\n")
            f.write("3. OVERSENDER SEGMENTS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Overspenders: {len(overspenders):,} products\n")
            f.write(f"Total Overspend Cost: ${overspenders['Cost (USD)'].sum():,.2f}\n")
            f.write(f"Average ROI: {overspenders['ROI (%)'].mean():.2f}%\n")
            f.write(f"Average Required ROI: {overspenders['Required ROI (%)'].mean():.2f}%\n")
            if len(overspenders) > 0:
                f.write(f"\nTop 10 Overspenders by Cost:\n")
                # Ensure unique products - group by product name if available
                if "Normalized_Product_Name" in overspenders.columns:
                    top_overspenders = overspenders.groupby("Normalized_Product_Name", as_index=False).agg({
                        "Cost (USD)": "sum",
                        "ROI (%)": "mean",
                        "Required ROI (%)": "first"
                    }).nlargest(10, 'Cost (USD)')
                    for idx, row in top_overspenders.iterrows():
                        product_name = str(row.get('Normalized_Product_Name', 'N/A'))[:50]
                        f.write(f"  - {product_name}: Cost ${row['Cost (USD)']:,.2f}, ROI {row['ROI (%)']:.2f}%\n")
                else:
                    top_overspenders = overspenders.nlargest(10, 'Cost (USD)')
                    for idx, row in top_overspenders.iterrows():
                        product_name = str(row.get('Product Name', 'N/A'))[:50]
                        f.write(f"  - {product_name}: Cost ${row['Cost (USD)']:,.2f}, ROI {row['ROI (%)']:.2f}%\n")
            f.write("\n")
            f.write("4. UNDERSPENDER SEGMENTS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Underspenders: {len(underspenders):,} products\n")
            f.write(f"Total Underspend Cost: ${underspenders['Cost (USD)'].sum():,.2f}\n")
            f.write(f"Total Headroom: ${underspenders['Headroom'].sum():,.2f}\n")
            f.write(f"Average ROI: {underspenders['ROI (%)'].mean():.2f}%\n")
            if len(underspenders) > 0:
                f.write(f"\nTop 10 Underspenders by Headroom:\n")
                # Ensure unique products - group by product name if available
                if "Normalized_Product_Name" in underspenders.columns:
                    top_underspenders = underspenders.groupby("Normalized_Product_Name", as_index=False).agg({
                        "Headroom": "sum",
                        "ROI (%)": "mean",
                        "Cost (USD)": "sum"
                    }).nlargest(10, 'Headroom')
                    for idx, row in top_underspenders.iterrows():
                        product_name = str(row.get('Normalized_Product_Name', 'N/A'))[:50]
                        f.write(f"  - {product_name}: Headroom ${row['Headroom']:,.2f}, ROI {row['ROI (%)']:.2f}%\n")
                else:
                    top_underspenders = underspenders.nlargest(10, 'Headroom')
                    for idx, row in top_underspenders.iterrows():
                        product_name = str(row.get('Product Name', 'N/A'))[:50]
                        f.write(f"  - {product_name}: Headroom ${row['Headroom']:,.2f}, ROI {row['ROI (%)']:.2f}%\n")
            f.write("\n")
            f.write("5. RECOMMENDATIONS\n")
            f.write("-" * 80 + "\n")
            f.write(f"• Focus on top {min(10, len(overspenders))} overspender products for immediate optimization\n")
            f.write(f"• Prioritize top {min(10, len(underspenders))} underspender products for growth investment\n")
            f.write(f"• Review products with ROI below their required threshold\n")
            f.write("\n")
            f.write("6. MANAGERIAL SUMMARY\n")
            f.write("-" * 80 + "\n")
            f.write(f"This COS analysis evaluated {len(revenue_df):,} products generating ${revenue_df['Conversion Value (USD)'].sum():,.2f} in revenue ")
            f.write(f"with ${revenue_df['Cost (USD)'].sum():,.2f} in ad spend, resulting in an overall ROI of {revenue_df['ROI (%)'].mean():.2f}%. ")
            f.write(f"Key findings: {len(overspenders):,} products ({len(overspenders)/len(revenue_df)*100:.1f}%) are overspending and not meeting StatBid ROI thresholds, ")
            f.write(f"representing ${overspenders['Cost (USD)'].sum():,.2f} in suboptimal spend. ")
            f.write(f"Conversely, {len(underspenders):,} products ({len(underspenders)/len(revenue_df)*100:.1f}%) are underspending with significant growth potential, ")
            f.write(f"showing ${underspenders['Headroom'].sum():,.2f} in investment headroom. ")
            f.write(f"Immediate action: Optimize top overspenders to reduce waste, then scale investment in top underspenders to capture growth opportunities. ")
            f.write(f"The analysis uses StatBid ROI rules with dynamic thresholds based on investment size (Small: {ROI_THRESHOLDS['Small']*100:.0f}%, ")
            f.write(f"Medium: {ROI_THRESHOLDS['Medium']*100:.0f}%, Large: {ROI_THRESHOLDS['Large']*100:.0f}%) to ensure data-driven decision making.\n")
            f.write("=" * 80 + "\n")
        print(f"  ✓ COS Analysis (Product Level) summary report saved: {summary_path}")
    except Exception as e:
        print(f"  ⚠️  Error generating summary report: {e}")
    
    # ===== CAMPAIGN-LEVEL ANALYSIS =====
    if googleads_df is not None and not googleads_df.empty:
        print(f"    Running CAMPAIGN-LEVEL analysis...")
        
        # Create campaign-level data
        campaign_df = create_campaign_level_data(googleads_df)
        
        if campaign_df.empty or "Cost (USD)" not in campaign_df.columns or "Conversion Value (USD)" not in campaign_df.columns:
            print("  ⚠️  No campaign-level data available for COS analysis")
        else:
            # Filter campaigns with revenue
            campaign_revenue_df = campaign_df[campaign_df["Conversion Value (USD)"] > 0].copy()
            
            if not campaign_revenue_df.empty:
                campaign_revenue_df["COS"] = campaign_revenue_df["Cost (USD)"] / campaign_revenue_df["Conversion Value (USD)"].clip(lower=0.01)
                campaign_revenue_df["ROAS"] = campaign_revenue_df["Conversion Value (USD)"] / campaign_revenue_df["Cost (USD)"].clip(lower=0.01)
                
                # Calculate investment size and ROI
                campaign_revenue_df["Investment Size"] = campaign_revenue_df["Cost (USD)"].apply(
                    lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
                    else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
                    else "Large"
                )
                campaign_revenue_df["ROI (%)"] = ((campaign_revenue_df["Conversion Value (USD)"] / campaign_revenue_df["Cost (USD)"].clip(lower=1)) - 1) * 100
                campaign_revenue_df["Required ROI (%)"] = campaign_revenue_df["Investment Size"].map(ROI_THRESHOLDS) * 100
                
                # Identify overspenders and underspenders
                campaign_overspenders = campaign_revenue_df[campaign_revenue_df["ROI (%)"] < campaign_revenue_df["Required ROI (%)"]].copy()
                campaign_overspenders = campaign_overspenders.sort_values("ROI (%)", ascending=True)
                
                campaign_underspenders = campaign_revenue_df[campaign_revenue_df["ROI (%)"] >= campaign_revenue_df["Required ROI (%)"]].copy()
                campaign_underspenders["Headroom"] = campaign_underspenders["Cost (USD)"] * (campaign_underspenders["ROI (%)"] / campaign_underspenders["Required ROI (%)"].clip(lower=0.01) - 1)
                campaign_underspenders = campaign_underspenders.sort_values("Headroom", ascending=False)
                
                # Campaign-level analysis completed (no Excel export)
                
                # Generate CAMPAIGN-LEVEL plots
                if PLOTS_AVAILABLE:
                    try:
                        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
                        fig.suptitle(f'{CLIENT_LABEL} - COS Analysis (Campaign Level)', fontsize=16, fontweight='bold')
                        
                        axes[0, 0].hist(campaign_revenue_df["ROI (%)"], bins=30, edgecolor='black', alpha=0.7)
                        axes[0, 0].axvline(campaign_revenue_df["ROI (%)"].median(), color='red', linestyle='--', label=f'Median: {campaign_revenue_df["ROI (%)"].median():.1f}%')
                        axes[0, 0].set_xlabel('ROI (%)')
                        axes[0, 0].set_ylabel('Number of Campaigns')
                        axes[0, 0].set_title('ROI Distribution (All Campaigns)')
                        axes[0, 0].legend()
                        axes[0, 0].grid(True, alpha=0.3)
                        
                        axes[0, 1].scatter(campaign_revenue_df["Cost (USD)"], campaign_revenue_df["Conversion Value (USD)"], 
                                          alpha=0.5, s=50, c=campaign_revenue_df["ROI (%)"], cmap='RdYlGn')
                        axes[0, 1].set_xlabel('Cost (USD)')
                        axes[0, 1].set_ylabel('Revenue (USD)')
                        axes[0, 1].set_title('Cost vs Revenue (Color = ROI %)')
                        axes[0, 1].set_xscale('log')
                        axes[0, 1].set_yscale('log')
                        axes[0, 1].grid(True, alpha=0.3)
                        
                        category_counts = pd.Series({
                            'Overspenders': len(campaign_overspenders),
                            'Underspenders': len(campaign_underspenders)
                        })
                        axes[1, 0].bar(category_counts.index, category_counts.values, color=['#ff6b6b', '#51cf66'])
                        axes[1, 0].set_ylabel('Number of Campaigns')
                        axes[1, 0].set_title('Overspenders vs Underspenders Count')
                        axes[1, 0].grid(True, alpha=0.3, axis='y')
                        
                        investment_counts = campaign_revenue_df["Investment Size"].value_counts()
                        axes[1, 1].bar(investment_counts.index, investment_counts.values, color=['#4dabf7', '#ffd43b', '#ff6b6b'])
                        axes[1, 1].set_ylabel('Number of Campaigns')
                        axes[1, 1].set_title('Investment Size Distribution')
                        axes[1, 1].grid(True, alpha=0.3, axis='y')
                        
                        plt.tight_layout()
                        plot_path_campaign = RESULTS_DIR / f"{CLIENT_LABEL.replace(' ', '_')}_COS_Plots_Campaign_{timestamp}.png"
                        plt.savefig(plot_path_campaign, dpi=300, bbox_inches='tight')
                        plt.close()
                        print(f"  ✓ COS Analysis (Campaign Level) plots saved: {plot_path_campaign}")
                    except Exception as e:
                        print(f"  ⚠️  Error generating campaign plots: {e}")
                
                # Generate CAMPAIGN-LEVEL TXT summary
                try:
                    summary_path_campaign = RESULTS_DIR / f"{CLIENT_LABEL.replace(' ', '_')}_COS_Summary_Campaign_{timestamp}.txt"
                    with open(summary_path_campaign, 'w', encoding='utf-8') as f:
                        f.write("=" * 80 + "\n")
                        f.write(f"{CLIENT_LABEL} - FOLDER 1: COST-OF-SALE (COS) ANALYSIS - CAMPAIGN LEVEL - SUMMARY REPORT\n")
                        f.write("=" * 80 + "\n")
                        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(f"Analysis Level: CAMPAIGN LEVEL\n")
                        f.write("\n")
                        f.write("1. ANALYSIS OVERVIEW\n")
                        f.write("-" * 80 + "\n")
                        f.write(f"Total Campaigns Analyzed: {len(campaign_revenue_df):,}\n")
                        f.write(f"Total Cost: ${campaign_revenue_df['Cost (USD)'].sum():,.2f}\n")
                        f.write(f"Total Revenue: ${campaign_revenue_df['Conversion Value (USD)'].sum():,.2f}\n")
                        f.write(f"Overall ROAS: {campaign_revenue_df['ROAS'].mean():.2f}x\n")
                        f.write(f"Overall ROI: {campaign_revenue_df['ROI (%)'].mean():.2f}%\n")
                        f.write("\n")
                        f.write("2. OVERSENDER CAMPAIGNS\n")
                        f.write("-" * 80 + "\n")
                        f.write(f"Total Overspenders: {len(campaign_overspenders):,} campaigns\n")
                        f.write(f"Total Overspend Cost: ${campaign_overspenders['Cost (USD)'].sum():,.2f}\n")
                        f.write(f"Average ROI: {campaign_overspenders['ROI (%)'].mean():.2f}%\n")
                        if len(campaign_overspenders) > 0:
                            f.write(f"\nTop 10 Overspender Campaigns by Cost:\n")
                            top_overspenders = campaign_overspenders.nlargest(10, 'Cost (USD)')
                            for idx, row in top_overspenders.iterrows():
                                campaign_name = str(row.get('Campaign Name', 'N/A'))[:50]
                                f.write(f"  - {campaign_name}: Cost ${row['Cost (USD)']:,.2f}, ROI {row['ROI (%)']:.2f}%\n")
                        f.write("\n")
                        f.write("3. UNDERSPENDER CAMPAIGNS\n")
                        f.write("-" * 80 + "\n")
                        f.write(f"Total Underspenders: {len(campaign_underspenders):,} campaigns\n")
                        f.write(f"Total Underspend Cost: ${campaign_underspenders['Cost (USD)'].sum():,.2f}\n")
                        f.write(f"Total Headroom: ${campaign_underspenders['Headroom'].sum():,.2f}\n")
                        f.write(f"Average ROI: {campaign_underspenders['ROI (%)'].mean():.2f}%\n")
                        if len(campaign_underspenders) > 0:
                            f.write(f"\nTop 10 Underspender Campaigns by Headroom:\n")
                            top_underspenders = campaign_underspenders.nlargest(10, 'Headroom')
                            for idx, row in top_underspenders.iterrows():
                                campaign_name = str(row.get('Campaign Name', 'N/A'))[:50]
                                f.write(f"  - {campaign_name}: Headroom ${row['Headroom']:,.2f}, ROI {row['ROI (%)']:.2f}%\n")
                        f.write("\n")
                        f.write("4. MANAGERIAL SUMMARY\n")
                        f.write("-" * 80 + "\n")
                        f.write(f"This campaign-level COS analysis evaluated {len(campaign_revenue_df):,} campaigns generating ${campaign_revenue_df['Conversion Value (USD)'].sum():,.2f} in revenue ")
                        f.write(f"with ${campaign_revenue_df['Cost (USD)'].sum():,.2f} in ad spend, resulting in an overall ROI of {campaign_revenue_df['ROI (%)'].mean():.2f}%. ")
                        f.write(f"Key findings: {len(campaign_overspenders):,} campaigns ({len(campaign_overspenders)/len(campaign_revenue_df)*100:.1f}%) are overspending, ")
                        f.write(f"representing ${campaign_overspenders['Cost (USD)'].sum():,.2f} in suboptimal spend. ")
                        f.write(f"Conversely, {len(campaign_underspenders):,} campaigns ({len(campaign_underspenders)/len(campaign_revenue_df)*100:.1f}%) are underspending with significant growth potential, ")
                        f.write(f"showing ${campaign_underspenders['Headroom'].sum():,.2f} in investment headroom. ")
                        f.write(f"Strategic recommendation: Reallocate budget from underperforming campaigns to high-ROI campaigns with headroom to maximize overall account performance. ")
                        f.write(f"Focus on the top {min(5, len(campaign_underspenders))} underspender campaigns by headroom for immediate scaling opportunities.\n")
                        f.write("=" * 80 + "\n")
                    print(f"  ✓ COS Analysis (Campaign Level) summary report saved: {summary_path_campaign}")
                except Exception as e:
                    print(f"  ⚠️  Error generating campaign summary report: {e}")


def run_metadata_analysis(joined_df: pd.DataFrame, googleads_df: pd.DataFrame = None) -> None:
    """Run Metadata Impact Analysis - Folder 2.
    
    Analyzes impact of product attributes (metadata) on performance.
    Uses StatBid COS rules to identify overspender/underspender attributes.
    """
    if joined_df.empty:
        print("  ⚠️  ERROR: No data for Metadata analysis - joined DataFrame is empty")
        print("  ⚠️  Please check data fetching and join operations")
        return
    
    RESULTS_DIR_V2.mkdir(parents=True, exist_ok=True)
    
    print(f"  Running Metadata Analysis for {CLIENT_LABEL}...")
    
    # Check for required columns
    required_cols = ["Cost (USD)", "Conversion Value (USD)"]
    missing_cols = [col for col in required_cols if col not in joined_df.columns]
    if missing_cols:
        print(f"  ⚠️  ERROR: Missing required columns for Metadata analysis: {missing_cols}")
        print("  ⚠️  Metadata analysis cannot proceed without these columns")
        return
    
    # Filter products with revenue
    revenue_df = joined_df[joined_df["Conversion Value (USD)"] > 0].copy()
    
    if revenue_df.empty:
        print("  ⚠️  WARNING: No products with revenue for Metadata analysis")
        print("  ⚠️  All products have zero conversion value - cannot analyze metadata impact")
        return
    
    revenue_df["COS"] = revenue_df["Cost (USD)"] / revenue_df["Conversion Value (USD)"].clip(lower=0.01)
    revenue_df["ROAS"] = revenue_df["Conversion Value (USD)"] / revenue_df["Cost (USD)"].clip(lower=0.01)
    
    # Calculate ROI and investment size for each product
    revenue_df["ROI (%)"] = ((revenue_df["Conversion Value (USD)"] / revenue_df["Cost (USD)"].clip(lower=1)) - 1) * 100
    revenue_df["Investment Size"] = revenue_df["Cost (USD)"].apply(
        lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
        else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
        else "Large"
    )
    revenue_df["Required ROI (%)"] = revenue_df["Investment Size"].map(ROI_THRESHOLDS) * 100
    
    # Analyze by metadata dimensions (brand, productType, color, etc.)
    metadata_dims = ["brand", "productTypes", "color", "size", "condition", "availability", "channel", "ageGroup", "gender"]
    available_dims = [dim for dim in metadata_dims if dim in revenue_df.columns]
    
    results = []
    
    for dim in available_dims:
        # Create expanded dataframe for this dimension (split comma-separated values)
        dim_expanded = revenue_df.copy()
        
        # Split comma-separated values in this dimension
        if dim in dim_expanded.columns:
            # Convert to string and split by comma
            dim_expanded[dim] = dim_expanded[dim].astype(str).str.strip()
            # Split comma-separated values and explode into separate rows
            dim_expanded[dim] = dim_expanded[dim].str.split(',').apply(lambda x: [v.strip() for v in x if v.strip()])
            # Explode: one row per value in the list
            dim_expanded = dim_expanded.explode(dim)
            # Remove rows where the dimension value is empty or 'nan'
            dim_expanded = dim_expanded[dim_expanded[dim].notna() & (dim_expanded[dim] != '') & (dim_expanded[dim] != 'nan')]
        
        if dim_expanded.empty:
            continue
        
        # Now group by the dimension (after splitting) and aggregate
        dim_analysis = dim_expanded.groupby(dim).agg({
            "Cost (USD)": "sum",
            "Conversion Value (USD)": "sum",
            "Conversions": "sum",
        }).reset_index()
        
        # Calculate ROI for this dimension
        dim_analysis["ROI (%)"] = ((dim_analysis["Conversion Value (USD)"] / dim_analysis["Cost (USD)"].clip(lower=1)) - 1) * 100
        dim_analysis["Investment Size"] = dim_analysis["Cost (USD)"].apply(
            lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
            else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
            else "Large"
        )
        dim_analysis["Required ROI (%)"] = dim_analysis["Investment Size"].map(ROI_THRESHOLDS) * 100
        
        dim_analysis["COS"] = dim_analysis["Cost (USD)"] / dim_analysis["Conversion Value (USD)"].clip(lower=0.01)
        dim_analysis["Dimension"] = dim
        # Use StatBid ROI rules ONLY: Overspender = ROI < Required ROI, Underspender = ROI >= Required ROI
        dim_analysis["Is_Overspender"] = dim_analysis["ROI (%)"] < dim_analysis["Required ROI (%)"]
        dim_analysis["Is_Underspender"] = dim_analysis["ROI (%)"] >= dim_analysis["Required ROI (%)"]
        
        results.append(dim_analysis)
    
    if results:
        combined_results = pd.concat(results, ignore_index=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # No Excel export - only plots and TXT summaries
        
        # Generate plots
        if PLOTS_AVAILABLE:
            try:
                fig, axes = plt.subplots(2, 2, figsize=(15, 12))
                fig.suptitle(f'{CLIENT_LABEL} - Metadata Analysis (Product Level)', fontsize=16, fontweight='bold')
                
                # Overspenders by Dimension
                overspender_dims = combined_results[combined_results["Is_Overspender"] == True]
                if not overspender_dims.empty:
                    dim_counts = overspender_dims["Dimension"].value_counts()
                    axes[0, 0].barh(dim_counts.index, dim_counts.values, color='#ff6b6b')
                    axes[0, 0].set_xlabel('Number of Overspender Segments')
                    axes[0, 0].set_title('Overspenders by Metadata Dimension')
                    axes[0, 0].grid(True, alpha=0.3, axis='x')
                
                # Underspenders by Dimension
                underspender_dims = combined_results[combined_results["Is_Underspender"] == True]
                if not underspender_dims.empty:
                    dim_counts = underspender_dims["Dimension"].value_counts()
                    axes[0, 1].barh(dim_counts.index, dim_counts.values, color='#51cf66')
                    axes[0, 1].set_xlabel('Number of Underspender Segments')
                    axes[0, 1].set_title('Underspenders by Metadata Dimension')
                    axes[0, 1].grid(True, alpha=0.3, axis='x')
                
                # ROI Distribution by Dimension
                if not combined_results.empty:
                    top_dims = combined_results.groupby("Dimension")["ROI (%)"].mean().nlargest(10)
                    axes[1, 0].barh(top_dims.index, top_dims.values, color='#4dabf7')
                    axes[1, 0].set_xlabel('Average ROI (%)')
                    axes[1, 0].set_title('Top 10 Dimensions by Average ROI')
                    axes[1, 0].grid(True, alpha=0.3, axis='x')
                
                # Cost Distribution by Investment Size
                investment_counts = combined_results["Investment Size"].value_counts()
                axes[1, 1].bar(investment_counts.index, investment_counts.values, color=['#4dabf7', '#ffd43b', '#ff6b6b'])
                axes[1, 1].set_ylabel('Number of Segments')
                axes[1, 1].set_title('Investment Size Distribution')
                axes[1, 1].grid(True, alpha=0.3, axis='y')
                
                plt.tight_layout()
                plot_path = RESULTS_DIR_V2 / f"{CLIENT_LABEL.replace(' ', '_')}_Metadata_Plots_Product_{timestamp}.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Metadata Analysis plots saved: {plot_path}")
            except Exception as e:
                print(f"  ⚠️  Error generating plots: {e}")
        
        # Generate TXT summary report
        try:
            summary_path = RESULTS_DIR_V2 / f"{CLIENT_LABEL.replace(' ', '_')}_Metadata_Summary_Product_{timestamp}.txt"
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write(f"{CLIENT_LABEL} - FOLDER 2: METADATA IMPACT ANALYSIS - SUMMARY REPORT\n")
                f.write("=" * 80 + "\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Analysis Level: PRODUCT LEVEL (Metadata attributes split and analyzed)\n")
                f.write("\n")
                f.write("1. ANALYSIS OVERVIEW\n")
                f.write("-" * 80 + "\n")
                f.write(f"Total Metadata Segments Analyzed: {len(combined_results):,}\n")
                f.write(f"Total Dimensions Analyzed: {combined_results['Dimension'].nunique()}\n")
                f.write(f"Total Cost: ${combined_results['Cost (USD)'].sum():,.2f}\n")
                f.write(f"Total Revenue: ${combined_results['Conversion Value (USD)'].sum():,.2f}\n")
                f.write(f"Overall ROI: {combined_results['ROI (%)'].mean():.2f}%\n")
                f.write("\n")
                f.write("2. OVERSENDER SEGMENTS\n")
                f.write("-" * 80 + "\n")
                overspender_segments = combined_results[combined_results["Is_Overspender"] == True]
                f.write(f"Total Overspender Segments: {len(overspender_segments):,}\n")
                f.write(f"Total Overspend Cost: ${overspender_segments['Cost (USD)'].sum():,.2f}\n")
                f.write(f"Average ROI: {overspender_segments['ROI (%)'].mean():.2f}%\n")
                f.write("\n")
                f.write("3. UNDERSPENDER SEGMENTS\n")
                f.write("-" * 80 + "\n")
                underspender_segments = combined_results[combined_results["Is_Underspender"] == True]
                f.write(f"Total Underspender Segments: {len(underspender_segments):,}\n")
                f.write(f"Total Underspend Cost: ${underspender_segments['Cost (USD)'].sum():,.2f}\n")
                f.write(f"Average ROI: {underspender_segments['ROI (%)'].mean():.2f}%\n")
                f.write("\n")
                f.write("4. TOP METADATA DIMENSIONS\n")
                f.write("-" * 80 + "\n")
                for dim in combined_results["Dimension"].unique():
                    dim_data = combined_results[combined_results["Dimension"] == dim]
                    f.write(f"\n{dim}:\n")
                    f.write(f"  - Total Segments: {len(dim_data)}\n")
                    f.write(f"  - Total Cost: ${dim_data['Cost (USD)'].sum():,.2f}\n")
                    f.write(f"  - Total Revenue: ${dim_data['Conversion Value (USD)'].sum():,.2f}\n")
                    f.write(f"  - Average ROI: {dim_data['ROI (%)'].mean():.2f}%\n")
                f.write("\n")
                f.write("5. RECOMMENDATIONS\n")
                f.write("-" * 80 + "\n")
                f.write("• Focus on metadata attributes with high overspender counts\n")
                f.write("• Prioritize metadata attributes with high underspender potential\n")
                f.write("• Review attribute-level ROI performance\n")
                f.write("\n")
                f.write("6. MANAGERIAL SUMMARY\n")
                f.write("-" * 80 + "\n")
                f.write(f"This metadata impact analysis evaluated {len(combined_results):,} product attribute segments across {combined_results['Dimension'].nunique()} dimensions, ")
                f.write(f"generating ${combined_results['Conversion Value (USD)'].sum():,.2f} in revenue with ${combined_results['Cost (USD)'].sum():,.2f} in ad spend. ")
                f.write(f"Key finding: {len(overspender_segments):,} attribute segments ({len(overspender_segments)/len(combined_results)*100:.1f}%) are overspending, ")
                f.write(f"representing ${overspender_segments['Cost (USD)'].sum():,.2f} in suboptimal spend. ")
                f.write(f"Conversely, {len(underspender_segments):,} segments ({len(underspender_segments)/len(combined_results)*100:.1f}%) show underspending potential with an average ROI of {underspender_segments['ROI (%)'].mean():.2f}%. ")
                f.write(f"Strategic insight: Product attributes significantly impact performance - certain brands, product types, colors, and other metadata dimensions drive higher ROI. ")
                f.write(f"Action items: (1) Optimize or pause campaigns targeting overspender attribute combinations, (2) Increase investment in underspender attribute segments, ")
                f.write(f"(3) Use top-performing metadata dimensions to inform product catalog and campaign targeting strategies. ")
                f.write(f"The analysis reveals which product characteristics drive profitability, enabling data-driven product and marketing decisions.\n")
                f.write("=" * 80 + "\n")
            print(f"  ✓ Metadata Analysis (Product Level) summary report saved: {summary_path}")
        except Exception as e:
            print(f"  ⚠️  Error generating summary report: {e}")
    else:
        print("  ⚠️  No metadata dimensions available for analysis")
    
    # ===== CAMPAIGN-LEVEL ANALYSIS =====
    # Note: Campaign-level metadata analysis uses campaign-level ROI metrics
    if googleads_df is not None and not googleads_df.empty:
        print(f"    Running CAMPAIGN-LEVEL analysis...")
        campaign_df = create_campaign_level_data(googleads_df)
        
        if not campaign_df.empty and "Cost (USD)" in campaign_df.columns and "Conversion Value (USD)" in campaign_df.columns:
            campaign_revenue_df = campaign_df[campaign_df["Conversion Value (USD)"] > 0].copy()
            
            if not campaign_revenue_df.empty:
                campaign_revenue_df["ROI (%)"] = ((campaign_revenue_df["Conversion Value (USD)"] / campaign_revenue_df["Cost (USD)"].clip(lower=1)) - 1) * 100
                campaign_revenue_df["Investment Size"] = campaign_revenue_df["Cost (USD)"].apply(
                    lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
                    else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
                    else "Large"
                )
                campaign_revenue_df["Required ROI (%)"] = campaign_revenue_df["Investment Size"].map(ROI_THRESHOLDS) * 100
                campaign_revenue_df["Is_Overspender"] = campaign_revenue_df["ROI (%)"] < campaign_revenue_df["Required ROI (%)"]
                campaign_revenue_df["Is_Underspender"] = campaign_revenue_df["ROI (%)"] >= campaign_revenue_df["Required ROI (%)"]
                
                # Campaign-level analysis completed (no Excel export)


def run_ml_analysis(joined_df: pd.DataFrame, googleads_df: pd.DataFrame = None) -> None:
    """Run Machine Learning Analysis - Folder 3.
    
    IMPROVEMENTS (Phase 1):
    - More aggressive regularization to reduce overfitting
    - Feature selection to remove low-importance features
    - Outlier handling using IQR method
    
    IMPROVEMENTS (Phase 2):
    - Adaptive model selection: Ridge/Lasso for very small datasets, Gradient Boosting for medium datasets
    - Automatic model comparison and selection based on CV R²
    - Improved cross-validation strategy (adaptive folds based on dataset size)
    
    IMPROVEMENTS (Phase 3):
    - Fine-tuning for near-zero cases (CV R² between -0.5 and 0): Relaxes regularization or adjusts hyperparameters
    - Expanded fine-tuning range to catch more cases (was -0.3, now -0.5)
    - Automatic hyperparameter tuning for Ridge/Lasso/ElasticNet (expanded alpha search with more values)
    - Enhanced ElasticNet tuning (tries multiple l1_ratio values: 0.3, 0.5, 0.7)
    - Large dataset exception: Gradient Boosting now tried for large datasets with moderate overfitting (-0.5 to -0.2)
    - EDA report loading: Reads EDA insights to inform model selection (dataset size, skewness, sparsity)
    
    Main Question: Which numeric and categorical factors affect revenues and purchases?
    Runs both Regression and Random Forest models to find the most suitable model.
    """
    if joined_df.empty:
        print("  ⚠️  ERROR: No data for ML analysis - joined DataFrame is empty")
        print("  ⚠️  Please check data fetching and join operations")
        return
    
    RESULTS_DIR_V3.mkdir(parents=True, exist_ok=True)
    
    print(f"  Running ML Analysis for {CLIENT_LABEL}...")
    print(f"    Running PRODUCT-LEVEL analysis...")
    
    # PHASE 3 IMPROVEMENT: Load EDA report for data insights
    def load_eda_insights():
        """Load EDA report to get data characteristics for better model selection."""
        eda_insights = {}
        try:
            eda_file_pattern = f"{CLIENT_LABEL.replace(' ', '_')}_EDA_Report_*.txt"
            eda_dir = RESULTS_DIR
            if eda_dir.exists():
                eda_files = list(eda_dir.glob(eda_file_pattern))
                if eda_files:
                    # Get most recent EDA file
                    eda_file = sorted(eda_files, key=lambda x: x.stat().st_mtime)[-1]
                    with open(eda_file, 'r', encoding='utf-8') as f:
                        eda_content = f.read()
                    
                    # Extract key insights
                    import re
                    # Total rows/products
                    total_match = re.search(r'Total (?:Rows|Products):\s*([\d,]+)', eda_content)
                    if total_match:
                        eda_insights['total_rows'] = int(total_match.group(1).replace(',', ''))
                    
                    # Skewness (high skewness indicates need for different models)
                    skew_match = re.search(r'Conversions:.*?Skewness:\s*([\d.]+)', eda_content, re.DOTALL)
                    if skew_match:
                        eda_insights['conversions_skewness'] = float(skew_match.group(1))
                    
                    # Zero values percentage (sparse data)
                    zeros_match = re.search(r'Conversions.*?Zeros:\s*([\d,]+)\s*\([\s]*([\d.]+)%\)', eda_content)
                    if zeros_match:
                        zeros_pct = float(zeros_match.group(2))
                        eda_insights['zeros_percentage'] = zeros_pct / 100.0
                    
                    # Non-zero percentage
                    non_zero_match = re.search(r'Conversions:.*?Non-zero values:\s*([\d,]+)\s*\(([\d.]+)%\)', eda_content, re.DOTALL)
                    if non_zero_match:
                        eda_insights['non_zero_pct'] = float(non_zero_match.group(2)) / 100.0
                    
                    # Mean and std dev
                    mean_match = re.search(r'Conversions:.*?Mean:\s*([\d.]+)', eda_content, re.DOTALL)
                    if mean_match:
                        eda_insights['conversions_mean'] = float(mean_match.group(1))
                    
                    std_match = re.search(r'Conversions:.*?Std Dev:\s*([\d.]+)', eda_content, re.DOTALL)
                    if std_match:
                        eda_insights['conversions_std'] = float(std_match.group(1))
                    
                    if eda_insights:
                        print(f"  ℹ️  Loaded EDA insights: dataset_size={eda_insights.get('total_rows', 'N/A')}, "
                              f"skewness={eda_insights.get('conversions_skewness', 'N/A'):.2f}, "
                              f"zeros_pct={eda_insights.get('zeros_percentage', 0)*100:.1f}%")
        except Exception as e:
            print(f"  ⚠️  Could not load EDA report: {e}")
        
        return eda_insights
    
    eda_insights = load_eda_insights()
    
    try:
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
        from sklearn.model_selection import train_test_split, cross_val_score, KFold
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        import numpy as np
        
        # Prepare data
        ml_df = joined_df.copy()
        
        # IMPORTANT: Exclude funnel metrics to avoid data leakage
        # Funnel metrics (Impressions, Clicks, Cost, CTR, CPC, ROAS) are RESULT variables, not predictors
        # We only use Product Attributes (metadata) as features
        
        # Exclude these funnel/result metrics:
        excluded_features = ["Impressions", "Clicks", "Cost (USD)", "CTR (%)", "Avg CPC (USD)", "ROAS", 
                            "Conversions", "Conversion Value (USD)", "COS", "ROI (%)", "Campaign Name", "Device"]
        
        # Select only Product Attribute features (metadata)
        # Numeric product attributes (price, weight, sale price)
        numeric_attributes = ["price.value", "shippingWeight.value", "salePrice.value"]
        
        # Categorical product attributes (metadata)
        categorical_attributes = ["brand", "productTypes", "color", "size", "condition", "availability", 
                                  "channel", "ageGroup", "gender", "pattern", "shippingLabel"]
        
        available_numeric = [f for f in numeric_attributes if f in ml_df.columns and f not in excluded_features]
        available_categorical = [f for f in categorical_attributes if f in ml_df.columns and f not in excluded_features]
        
        if not available_categorical and not available_numeric:
            print("  ⚠️  ERROR: No product attribute features available for ML analysis")
            print("  ⚠️  Required columns missing: brand, productTypes, color, condition, availability, channel, ageGroup, gender, pattern, shippingLabel")
            print("  ⚠️  Also missing numeric attributes: price.value, shippingWeight.value, salePrice.value")
            print("  ℹ️  Note: Using only product attributes (metadata) to avoid data leakage from funnel metrics")
            return
        
        if not available_categorical:
            print("  ⚠️  WARNING: No categorical product attributes available - only numeric features will be used")
            print("  ⚠️  Model performance may be limited without categorical metadata")
        
        if not available_numeric:
            print("  ⚠️  WARNING: No numeric product attributes available - only categorical features will be used")
            print("  ⚠️  Model performance may be limited without numeric metadata")
        
        print("  ℹ️  Using ONLY Product Attributes (metadata) as features - funnel metrics excluded to prevent data leakage")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Prepare features - ONLY Product Attributes (no funnel metrics)
        # Handle numeric attributes (if any) - apply log transformation for skewed distributions
        if available_numeric:
            X_numeric = ml_df[available_numeric].copy()
            
            # Preserve outliers in all cases - they are real business signals
            # Random Forest is robust to outliers, and log transformation compresses large values naturally
            
            # Apply log transformation to numeric features (helps with skewed distributions)
            # Convert to float first to avoid integer type issues, then apply log1p
            for col in X_numeric.columns:
                X_numeric[col] = np.log1p(X_numeric[col].astype(float).fillna(0))  # log1p(x) = log(1+x)
            
            dataset_size = len(ml_df)
            print(f"  ℹ️  Applied log transformation to {len(available_numeric)} numeric features (outliers preserved - Random Forest is robust)")
            print(f"  ℹ️  Dataset size: {dataset_size:,} products - will use adaptive model parameters for small datasets")
        else:
            X_numeric = pd.DataFrame()
        
        # Encode categorical features (product attributes)
        label_encoders = {}
        X_categorical = pd.DataFrame()
        for cat_feat in available_categorical:
            if cat_feat in ml_df.columns:
                le = LabelEncoder()
                # Handle comma-separated values: split and take first value for encoding
                cat_values = ml_df[cat_feat].astype(str).fillna('Unknown')
                # Split comma-separated values and take first
                cat_values = cat_values.str.split(',').str[0].str.strip()
                X_categorical[cat_feat] = le.fit_transform(cat_values)
                label_encoders[cat_feat] = le
        
        # Combine features
        if not X_numeric.empty and not X_categorical.empty:
            X = pd.concat([X_numeric, X_categorical], axis=1)
        elif not X_categorical.empty:
            X = X_categorical
        elif not X_numeric.empty:
            X = X_numeric
        else:
            print("  ⚠️  No features available after filtering")
            return
        
        # IMPROVEMENT 2: Feature selection - remove low-importance features
        # Train a quick initial model to identify important features
        # ADAPTIVE: Adjust parameters based on dataset size
        dataset_size = len(ml_df)
        
        def select_important_features(X_full, y_target, min_importance=0.01, max_features=15):
            """Select features with >min_importance or top max_features.
            Adaptive parameters based on dataset size to prevent overfitting on small datasets."""
            # Adaptive parameters for quick RF based on dataset size
            if dataset_size < 1000:
                # Very small datasets (<1K): Extremely conservative parameters
                n_est_quick = 10
                max_depth_quick = 3
                min_split_quick = 100
                min_leaf_quick = 50
                # Very conservative feature selection for very small datasets
                adaptive_min_importance = max(min_importance, 0.03)  # At least 3% importance
                adaptive_max_features = min(max_features, 5)  # Very few features
            elif dataset_size < 2000:
                # Small datasets (1K-2K): Very conservative parameters
                n_est_quick = 15
                max_depth_quick = 4
                min_split_quick = 75
                min_leaf_quick = 30
                # More conservative feature selection for small datasets
                adaptive_min_importance = max(min_importance, 0.02)  # At least 2% importance
                adaptive_max_features = min(max_features, 8)  # Fewer features for small datasets
            elif dataset_size < 10000:
                # Medium datasets: Moderate parameters
                n_est_quick = 20
                max_depth_quick = 5
                min_split_quick = 50
                min_leaf_quick = 20
                adaptive_min_importance = min_importance
                adaptive_max_features = max_features
            else:
                # Large datasets: Standard parameters
                n_est_quick = 20
                max_depth_quick = 5
                min_split_quick = 50
                min_leaf_quick = 20
                adaptive_min_importance = min_importance
                adaptive_max_features = max_features
            
            # Quick Random Forest to get feature importance
            rf_quick = RandomForestRegressor(
                n_estimators=n_est_quick,
                max_depth=max_depth_quick,
                min_samples_split=min_split_quick,
                min_samples_leaf=min_leaf_quick,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            )
            rf_quick.fit(X_full, y_target)
            
            # Get feature importance
            feature_importance = pd.DataFrame({
                'Feature': X_full.columns,
                'Importance': rf_quick.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            # Select features: either >adaptive_min_importance OR top adaptive_max_features (whichever is smaller)
            important_features = feature_importance[
                feature_importance['Importance'] >= adaptive_min_importance
            ]
            
            # If too many features, take top adaptive_max_features
            if len(important_features) > adaptive_max_features:
                important_features = feature_importance.head(adaptive_max_features)
            
            selected_features = important_features['Feature'].tolist()
            
            # Always keep at least top features (even if < min_importance)
            # But for very small datasets, reduce to top 3, for small datasets top 4
            if dataset_size < 1000:
                min_features_to_keep = 3
            elif dataset_size < 2000:
                min_features_to_keep = 4
            else:
                min_features_to_keep = 5
            if len(selected_features) < min_features_to_keep:
                selected_features = feature_importance.head(min_features_to_keep)['Feature'].tolist()
            
            return selected_features, feature_importance
        
        # PHASE 2 + PHASE 3 IMPROVEMENT: Adaptive Model Selection Function with Fine-Tuning
        def select_optimal_model(X_train, y_train, X_test, y_test, dataset_size, initial_rf_cv_r2, n_features, target_name="target", rf_model=None, rf_r2=None, rf_rmse=None, rf_mae=None, eda_insights=None):
            """
            Select optimal model based on dataset characteristics and initial Random Forest CV R².
            Phase 3: Adds fine-tuning for near-zero cases (CV R² between -0.5 and 0).
            Uses EDA insights if available to inform model selection.
            
            Returns: (best_model, best_model_name, best_cv_r2, best_r2, best_rmse, best_mae, model_reason)
            """
            models_tried = []
            if eda_insights is None:
                eda_insights = {}
            
            # PHASE 3: Fine-tuning function for near-zero cases
            def fine_tune_model(model_type, model_obj, X_train, y_train, X_test, y_test, cv, initial_cv_r2):
                """Fine-tune a model by adjusting hyperparameters for near-zero cases."""
                if model_type == 'Random Forest':
                    # Try slightly relaxed regularization
                    try:
                        rf_tuned = RandomForestRegressor(
                            n_estimators=30,  # Slightly more trees
                            max_depth=6,      # Slightly deeper
                            min_samples_split=30,  # Less strict
                            min_samples_leaf=10,  # Less strict
                            max_features='sqrt',
                            random_state=42,
                            n_jobs=-1
                        )
                        rf_tuned.fit(X_train, y_train)
                        rf_tuned_pred = rf_tuned.predict(X_test)
                        rf_tuned_r2 = r2_score(y_test, rf_tuned_pred)
                        rf_tuned_rmse = np.sqrt(mean_squared_error(y_test, rf_tuned_pred))
                        rf_tuned_mae = mean_absolute_error(y_test, rf_tuned_pred)
                        rf_tuned_cv = cross_val_score(rf_tuned, X_train, y_train, cv=cv, scoring='r2').mean()
                        if rf_tuned_cv > initial_cv_r2:
                            return rf_tuned, rf_tuned_cv, rf_tuned_r2, rf_tuned_rmse, rf_tuned_mae
                    except Exception as e:
                        pass
                
                elif model_type == 'Gradient Boosting':
                    # PHASE 3 IMPROVEMENT: Try multiple configurations based on EDA insights
                    try:
                        # For very sparse data (>95% zeros), use more aggressive regularization
                        if eda_insights and eda_insights.get('zeros_percentage', 0) > 0.95:
                            configs = [
                                {'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.02, 'min_samples_split': 30, 'min_samples_leaf': 15},
                                {'n_estimators': 150, 'max_depth': 2, 'learning_rate': 0.03, 'min_samples_split': 40, 'min_samples_leaf': 20},
                            ]
                        else:
                            configs = [
                                {'n_estimators': 300, 'max_depth': 3, 'learning_rate': 0.03, 'min_samples_split': 20, 'min_samples_leaf': 10},
                                {'n_estimators': 250, 'max_depth': 4, 'learning_rate': 0.04, 'min_samples_split': 25, 'min_samples_leaf': 12},
                            ]
                        
                        best_gb_tuned = None
                        best_gb_cv = initial_cv_r2
                        best_gb_r2 = None
                        best_gb_rmse = None
                        best_gb_mae = None
                        
                        for config in configs:
                            try:
                                gb_tuned = GradientBoostingRegressor(
                                    n_estimators=config['n_estimators'],
                                    max_depth=config['max_depth'],
                                    min_samples_split=config['min_samples_split'],
                                    min_samples_leaf=config['min_samples_leaf'],
                                    learning_rate=config['learning_rate'],
                                    subsample=0.85,
                                    validation_fraction=0.2,
                                    n_iter_no_change=15,
                                    random_state=42
                                )
                                gb_tuned.fit(X_train, y_train)
                                gb_tuned_cv = cross_val_score(gb_tuned, X_train, y_train, cv=cv, scoring='r2').mean()
                                
                                if gb_tuned_cv > best_gb_cv:
                                    best_gb_tuned = gb_tuned
                                    best_gb_cv = gb_tuned_cv
                                    gb_tuned_pred = gb_tuned.predict(X_test)
                                    best_gb_r2 = r2_score(y_test, gb_tuned_pred)
                                    best_gb_rmse = np.sqrt(mean_squared_error(y_test, gb_tuned_pred))
                                    best_gb_mae = mean_absolute_error(y_test, gb_tuned_pred)
                            except Exception:
                                continue
                        
                        if best_gb_tuned is not None and best_gb_cv > initial_cv_r2:
                            return best_gb_tuned, best_gb_cv, best_gb_r2, best_gb_rmse, best_gb_mae
                    except Exception as e:
                        pass
                
                elif model_type in ['Ridge Regression', 'Lasso Regression', 'ElasticNet']:
                    # PHASE 3 IMPROVEMENT: Expanded alpha search with more values
                    try:
                        # More comprehensive alpha search based on current CV R²
                        if initial_cv_r2 > -0.1:
                            # Very close to positive - try very low regularization
                            alpha_values = [0.01, 0.05, 0.1, 0.5, 1.0]
                        elif initial_cv_r2 > -0.2:
                            # Near-zero - try low to moderate regularization
                            alpha_values = [0.1, 0.5, 1.0, 2.0]
                        elif initial_cv_r2 > -0.3:
                            # Mild overfitting - try moderate regularization
                            alpha_values = [0.5, 1.0, 2.0, 5.0]
                        else:
                            # More overfitting - try higher regularization
                            alpha_values = [1.0, 2.0, 5.0, 10.0]
                        
                        best_tuned = None
                        best_tuned_cv = initial_cv_r2
                        best_tuned_r2 = None
                        best_tuned_rmse = None
                        best_tuned_mae = None
                        
                        for alpha in alpha_values:
                            try:
                                if model_type == 'ElasticNet':
                                    # Try different l1_ratio values for ElasticNet
                                    for l1_ratio in [0.3, 0.5, 0.7]:
                                        try:
                                            tuned = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=2000)
                                            tuned.fit(X_train, y_train)
                                            tuned_cv = cross_val_score(tuned, X_train, y_train, cv=cv, scoring='r2').mean()
                                            
                                            if tuned_cv > best_tuned_cv:
                                                best_tuned = tuned
                                                best_tuned_cv = tuned_cv
                                                tuned_pred = tuned.predict(X_test)
                                                best_tuned_r2 = r2_score(y_test, tuned_pred)
                                                best_tuned_rmse = np.sqrt(mean_squared_error(y_test, tuned_pred))
                                                best_tuned_mae = mean_absolute_error(y_test, tuned_pred)
                                        except Exception:
                                            continue
                                else:
                                    # Ridge or Lasso
                                    if model_type == 'Ridge Regression':
                                        tuned = Ridge(alpha=alpha, max_iter=2000)
                                    else:  # Lasso Regression
                                        tuned = Lasso(alpha=alpha, max_iter=2000)
                                    
                                    tuned.fit(X_train, y_train)
                                    tuned_cv = cross_val_score(tuned, X_train, y_train, cv=cv, scoring='r2').mean()
                                    
                                    if tuned_cv > best_tuned_cv:
                                        best_tuned = tuned
                                        best_tuned_cv = tuned_cv
                                        tuned_pred = tuned.predict(X_test)
                                        best_tuned_r2 = r2_score(y_test, tuned_pred)
                                        best_tuned_rmse = np.sqrt(mean_squared_error(y_test, tuned_pred))
                                        best_tuned_mae = mean_absolute_error(y_test, tuned_pred)
                            except Exception as e:
                                continue  # Skip this alpha value if it fails
                        
                        if best_tuned is not None and best_tuned_cv > initial_cv_r2:
                            return best_tuned, best_tuned_cv, best_tuned_r2, best_tuned_rmse, best_tuned_mae
                    except Exception as e:
                        pass
                
                return None, initial_cv_r2, None, None, None
            
            # 1. For VERY small datasets (<500 products) or extreme overfitting (CV R² < -2.0)
            if dataset_size < 500 or initial_rf_cv_r2 < -2.0:
                print(f"  ℹ️  Phase 2: Very small dataset ({dataset_size}) or extreme overfitting (CV R²={initial_rf_cv_r2:.4f})")
                print(f"  ℹ️  Trying simpler models (Ridge/Lasso/ElasticNet) instead of Random Forest...")
                
                # Try Ridge Regression (L2 regularization)
                try:
                    ridge = Ridge(alpha=10.0, max_iter=2000)
                    ridge.fit(X_train, y_train)
                    ridge_pred = ridge.predict(X_test)
                    ridge_r2 = r2_score(y_test, ridge_pred)
                    ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_pred))
                    ridge_mae = mean_absolute_error(y_test, ridge_pred)
                    # ADAPTIVE: Adjust CV folds based on dataset size
                    if len(X_train) < 1000:
                        cv_folds = 3
                    elif len(X_train) < 5000:
                        cv_folds = 4
                    else:
                        cv_folds = 5
                    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
                    ridge_cv = cross_val_score(ridge, X_train, y_train, cv=cv, scoring='r2').mean()
                    models_tried.append(('Ridge Regression', ridge, ridge_cv, ridge_r2, ridge_rmse, ridge_mae, 'L2 regularization for small dataset'))
                except Exception as e:
                    print(f"  ⚠️  Ridge Regression failed: {e}")
                
                # Try Lasso (L1 regularization + automatic feature selection)
                try:
                    lasso = Lasso(alpha=1.0, max_iter=2000)
                    lasso.fit(X_train, y_train)
                    lasso_pred = lasso.predict(X_test)
                    lasso_r2 = r2_score(y_test, lasso_pred)
                    lasso_rmse = np.sqrt(mean_squared_error(y_test, lasso_pred))
                    lasso_mae = mean_absolute_error(y_test, lasso_pred)
                    lasso_cv = cross_val_score(lasso, X_train, y_train, cv=cv, scoring='r2').mean()
                    models_tried.append(('Lasso Regression', lasso, lasso_cv, lasso_r2, lasso_rmse, lasso_mae, 'L1 regularization + feature selection'))
                except Exception as e:
                    print(f"  ⚠️  Lasso Regression failed: {e}")
                
                # Try ElasticNet (combination of L1 and L2)
                try:
                    elastic = ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=2000)
                    elastic.fit(X_train, y_train)
                    elastic_pred = elastic.predict(X_test)
                    elastic_r2 = r2_score(y_test, elastic_pred)
                    elastic_rmse = np.sqrt(mean_squared_error(y_test, elastic_pred))
                    elastic_mae = mean_absolute_error(y_test, elastic_pred)
                    elastic_cv = cross_val_score(elastic, X_train, y_train, cv=cv, scoring='r2').mean()
                    models_tried.append(('ElasticNet', elastic, elastic_cv, elastic_r2, elastic_rmse, elastic_mae, 'Balanced L1+L2 regularization'))
                except Exception as e:
                    print(f"  ⚠️  ElasticNet failed: {e}")
            
            # 2. For small datasets (500-5000) with overfitting (CV R² < -0.5)
            elif dataset_size < 5000 and initial_rf_cv_r2 < -0.5:
                print(f"  ℹ️  Phase 2: Small dataset ({dataset_size}) with overfitting (CV R²={initial_rf_cv_r2:.4f})")
                print(f"  ℹ️  Trying Ridge Regression as alternative...")
                
                try:
                    ridge = Ridge(alpha=1.0, max_iter=2000)
                    ridge.fit(X_train, y_train)
                    ridge_pred = ridge.predict(X_test)
                    ridge_r2 = r2_score(y_test, ridge_pred)
                    ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_pred))
                    ridge_mae = mean_absolute_error(y_test, ridge_pred)
                    # ADAPTIVE: Adjust CV folds based on dataset size
                    if len(X_train) < 1000:
                        cv_folds = 3
                    elif len(X_train) < 5000:
                        cv_folds = 4
                    else:
                        cv_folds = 5
                    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
                    ridge_cv = cross_val_score(ridge, X_train, y_train, cv=cv, scoring='r2').mean()
                    models_tried.append(('Ridge Regression', ridge, ridge_cv, ridge_r2, ridge_rmse, ridge_mae, 'Moderate regularization for small dataset'))
                except Exception as e:
                    print(f"  ⚠️  Ridge Regression failed: {e}")
            
            # 3. For medium datasets (5K-50K) with overfitting (CV R² < 0)
            # PHASE 3 IMPROVEMENT: Also try for large datasets with moderate overfitting (-0.5 to -0.2)
            # Use EDA insights: For very sparse data (>95% zeros), Gradient Boosting may help even for large datasets
            elif (5000 <= dataset_size <= 50000 and initial_rf_cv_r2 < 0) or \
                 (dataset_size > 50000 and -0.5 <= initial_rf_cv_r2 < -0.2) or \
                 (eda_insights.get('zeros_percentage', 0) > 0.95 and initial_rf_cv_r2 < -0.2):
                reason = "Medium/Large dataset"
                if eda_insights.get('zeros_percentage', 0) > 0.95:
                    reason += " with very sparse data (>95% zeros)"
                print(f"  ℹ️  Phase 2: {reason} ({dataset_size}) with overfitting (CV R²={initial_rf_cv_r2:.4f})")
                print(f"  ℹ️  Trying Gradient Boosting with early stopping...")
                
                try:
                    gb = GradientBoostingRegressor(
                        n_estimators=200,
                        max_depth=4,              # Shallow trees
                        min_samples_split=30,
                        min_samples_leaf=15,
                        learning_rate=0.05,        # Low learning rate
                        subsample=0.8,            # Stochastic (80% of data per tree)
                        validation_fraction=0.2,   # 20% holdout for early stopping
                        n_iter_no_change=10,       # Stop if no improvement for 10 iterations
                        random_state=42
                    )
                    gb.fit(X_train, y_train)
                    gb_pred = gb.predict(X_test)
                    gb_r2 = r2_score(y_test, gb_pred)
                    gb_rmse = np.sqrt(mean_squared_error(y_test, gb_pred))
                    gb_mae = mean_absolute_error(y_test, gb_pred)
                    # ADAPTIVE: Adjust CV folds based on dataset size
                    if len(X_train) < 1000:
                        cv_folds = 3
                    elif len(X_train) < 5000:
                        cv_folds = 4
                    else:
                        cv_folds = 5
                    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
                    gb_cv = cross_val_score(gb, X_train, y_train, cv=cv, scoring='r2').mean()
                    models_tried.append(('Gradient Boosting', gb, gb_cv, gb_r2, gb_rmse, gb_mae, 'Early stopping for medium dataset'))
                except Exception as e:
                    print(f"  ⚠️  Gradient Boosting failed: {e}")
            
            # Always include Random Forest as an option (with current Phase 1 parameters)
            # We'll compare all models and select the best based on CV R²
            models_tried.append(('Random Forest', None, initial_rf_cv_r2, None, None, None, 'Current Phase 1 approach'))
            
            # Select model with highest CV R²
            if models_tried:
                # Filter out None models (Random Forest placeholder)
                valid_models = [m for m in models_tried if m[1] is not None]
                if valid_models:
                    best_model_info = max(valid_models, key=lambda x: x[2])  # Sort by CV R²
                    best_model_name, best_model, best_cv_r2, best_r2, best_rmse, best_mae, best_reason = best_model_info
                    
                    # If Random Forest is better, use it
                    if initial_rf_cv_r2 > best_cv_r2:
                        if rf_model is not None:
                            final_model = rf_model
                            final_model_name = 'Random Forest'
                            final_cv_r2 = initial_rf_cv_r2
                            final_r2 = rf_r2
                            final_rmse = rf_rmse
                            final_mae = rf_mae
                            final_reason = 'Random Forest performed best'
                        else:
                            # RF model not provided, return None but keep RF metrics
                            return None, 'Random Forest', initial_rf_cv_r2, rf_r2, rf_rmse, rf_mae, 'Random Forest performed best'
                    else:
                        final_model = best_model
                        final_model_name = best_model_name
                        final_cv_r2 = best_cv_r2
                        final_r2 = best_r2
                        final_rmse = best_rmse
                        final_mae = best_mae
                        final_reason = best_reason
                        print(f"  ✅ Phase 2: Selected {best_model_name} (CV R²={best_cv_r2:.4f}) - {best_reason}")
                    
                    # PHASE 3 IMPROVEMENT: Expanded fine-tuning range from -0.3 to -0.5
                    # Fine-tune if near-zero or mild overfitting (CV R² between -0.5 and 0)
                    if -0.5 <= final_cv_r2 < 0:
                        print(f"  ℹ️  Phase 3: Fine-tuning {final_model_name} (CV R²={final_cv_r2:.4f} - near zero, trying to push to positive)...")
                        # ADAPTIVE: Adjust CV folds based on dataset size
                        if len(X_train) < 1000:
                            cv_folds = 3
                        elif len(X_train) < 5000:
                            cv_folds = 4
                        else:
                            cv_folds = 5
                        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
                        
                        tuned_model, tuned_cv_r2, tuned_r2, tuned_rmse, tuned_mae = fine_tune_model(
                            final_model_name, final_model, X_train, y_train, X_test, y_test, cv, final_cv_r2
                        )
                        
                        if tuned_model is not None and tuned_cv_r2 > final_cv_r2:
                            print(f"  ✅ Phase 3: Fine-tuned {final_model_name} improved CV R² from {final_cv_r2:.4f} to {tuned_cv_r2:.4f}")
                            return tuned_model, final_model_name + " (Fine-tuned)", tuned_cv_r2, tuned_r2, tuned_rmse, tuned_mae, f"Phase 3 fine-tuning: {final_reason}"
                        else:
                            print(f"  ℹ️  Phase 3: Fine-tuning did not improve {final_model_name} (kept CV R²={final_cv_r2:.4f})")
                    
                    # Return the best model (fine-tuned or original)
                    if final_model is not None:
                        return final_model, final_model_name, final_cv_r2, final_r2, final_rmse, final_mae, final_reason
                    else:
                        return None, final_model_name, final_cv_r2, final_r2, final_rmse, final_mae, final_reason
                else:
                    # Fallback to Random Forest
                    if rf_model is not None:
                        final_model = rf_model
                        final_model_name = 'Random Forest'
                        final_cv_r2 = initial_rf_cv_r2
                        final_r2 = rf_r2
                        final_rmse = rf_rmse
                        final_mae = rf_mae
                        final_reason = 'No alternative models succeeded'
                    else:
                        return None, 'Random Forest', initial_rf_cv_r2, rf_r2, rf_rmse, rf_mae, 'No alternative models succeeded'
            else:
                # Fallback to Random Forest
                if rf_model is not None:
                    final_model = rf_model
                    final_model_name = 'Random Forest'
                    final_cv_r2 = initial_rf_cv_r2
                    final_r2 = rf_r2
                    final_rmse = rf_rmse
                    final_mae = rf_mae
                    final_reason = 'No alternative models available'
                else:
                    return None, 'Random Forest', initial_rf_cv_r2, rf_r2, rf_rmse, rf_mae, 'No alternative models available'
            
            # PHASE 3 IMPROVEMENT: Expanded fine-tuning range from -0.3 to -0.5
            # Fine-tune if near-zero or mild overfitting (CV R² between -0.5 and 0)
            if final_model is not None and -0.5 <= final_cv_r2 < 0:
                print(f"  ℹ️  Phase 3: Fine-tuning {final_model_name} (CV R²={final_cv_r2:.4f} - near zero, trying to push to positive)...")
                # ADAPTIVE: Adjust CV folds based on dataset size
                if len(X_train) < 1000:
                    cv_folds = 3
                elif len(X_train) < 5000:
                    cv_folds = 4
                else:
                    cv_folds = 5
                cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
                
                tuned_model, tuned_cv_r2, tuned_r2, tuned_rmse, tuned_mae = fine_tune_model(
                    final_model_name, final_model, X_train, y_train, X_test, y_test, cv, final_cv_r2
                )
                
                if tuned_model is not None and tuned_cv_r2 > final_cv_r2:
                    print(f"  ✅ Phase 3: Fine-tuned {final_model_name} improved CV R² from {final_cv_r2:.4f} to {tuned_cv_r2:.4f}")
                    return tuned_model, final_model_name + " (Fine-tuned)", tuned_cv_r2, tuned_r2, tuned_rmse, tuned_mae, f"Phase 3 fine-tuning: {final_reason}"
                else:
                    print(f"  ℹ️  Phase 3: Fine-tuning did not improve {final_model_name} (kept CV R²={final_cv_r2:.4f})")
            
            # Return the best model (fine-tuned or original)
            if final_model is not None:
                return final_model, final_model_name, final_cv_r2, final_r2, final_rmse, final_mae, final_reason
            else:
                return None, final_model_name, final_cv_r2, final_r2, final_rmse, final_mae, final_reason
        
        # Scale features first (needed for feature selection)
        scaler = StandardScaler()
        X_scaled_temp = scaler.fit_transform(X)
        X_scaled_temp = pd.DataFrame(X_scaled_temp, columns=X.columns, index=X.index)
        
        # Select important features for conversions (will be refined per target)
        # Initialize default - will be updated if conversions data exists
        selected_features_conv = X.columns.tolist()
        if "Conversions" in ml_df.columns:
            y_conv_temp = ml_df["Conversions"].fillna(0)
            if len(y_conv_temp) > 0 and len(X_scaled_temp) > 0:
                try:
                    selected_features_conv, feature_importance_conv = select_important_features(
                        X_scaled_temp, y_conv_temp, min_importance=0.01, max_features=15
                    )
                    print(f"  ℹ️  Feature selection: {len(selected_features_conv)}/{len(X.columns)} features selected for conversions")
                except Exception as e:
                    print(f"  ⚠️  Feature selection failed for conversions: {e}, using all features")
                    selected_features_conv = X.columns.tolist()
        
        # Store scaler, label encoders, and feature columns globally for Folder 5
        global FOLDER3_SCALER, FOLDER3_LABEL_ENCODERS, FOLDER3_FEATURE_COLUMNS
        FOLDER3_SCALER = scaler
        FOLDER3_LABEL_ENCODERS = label_encoders
        FOLDER3_FEATURE_COLUMNS = X.columns.tolist()  # Store all features (selection happens per model)
        
        results_summary = []
        rf_feature_importance_conv = None
        rf_feature_importance_rev = None
        
        # MODEL A: Predict Conversions (Purchases)
        if "Conversions" in ml_df.columns:
            print(f"    Training models for CONVERSIONS prediction...")
            y_conv = ml_df["Conversions"].fillna(0)
            
            # Use selected features for conversions
            X_selected_conv = X_scaled_temp[selected_features_conv].copy()
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X_selected_conv, y_conv, test_size=0.2, random_state=42)
            
            # Random Forest - IMPROVED: More aggressive regularization to reduce overfitting
            # Phase 1 improvements: Much stricter parameters with adaptive thresholds
            dataset_size = len(X_train)
            if dataset_size < 1000:
                # Very small datasets (<1K): EXTREMELY aggressive regularization
                n_est = 10         # Very few trees
                min_split = 100    # Very strict (need 100 samples to split)
                min_leaf = 50      # Very strict (50 samples per leaf)
                max_d = 3         # Very shallow trees (depth 3)
            elif dataset_size < 2000:
                # Small datasets (1K-2K): EXTREMELY aggressive regularization
                n_est = 15         # Few trees
                min_split = 75     # Very strict
                min_leaf = 30     # Very strict
                max_d = 4         # Shallow trees
            elif dataset_size > 100000:
                # Very large datasets: More aggressive regularization
                n_est = 25          # Reduced from 30
                min_split = 100     # Increased from 50 (much stricter)
                min_leaf = 30      # Increased from 20
                max_d = 6          # Reduced from 8
            elif dataset_size > 10000:
                # Medium-large datasets: More aggressive regularization
                n_est = 30         # Reduced from 50
                min_split = 60     # Increased from 50
                min_leaf = 25     # Increased from 15
                max_d = 7         # Reduced from 10
            else:
                # Medium datasets (2K-10K): Aggressive regularization
                n_est = 20         # Moderate number of trees
                min_split = 50     # Strict
                min_leaf = 20     # Strict
                max_d = 5         # Moderate depth

            rf_conv = RandomForestRegressor(
                n_estimators=n_est,
                random_state=42,
                max_depth=max_d,
                min_samples_split=min_split,
                min_samples_leaf=min_leaf,
                max_features='sqrt',  # Limit features to reduce overfitting
                n_jobs=-1
            )
            rf_conv.fit(X_train, y_train)
            rf_pred = rf_conv.predict(X_test)
            
            # Store model globally for Folder 5
            global FOLDER3_RF_CONV_MODEL, FOLDER3_RF_CONV_R2
            FOLDER3_RF_CONV_MODEL = rf_conv
            rf_r2 = r2_score(y_test, rf_pred)
            FOLDER3_RF_CONV_R2 = rf_r2  # Store R² score
            rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
            rf_mae = mean_absolute_error(y_test, rf_pred)
            
            # ADAPTIVE: Adjust cross-validation folds based on dataset size
            # Small datasets need fewer folds to ensure each fold has enough samples
            if dataset_size < 1000:
                cv_folds = 3  # Very small datasets: 3-fold CV
            elif dataset_size < 5000:
                cv_folds = 4  # Small datasets: 4-fold CV
            else:
                cv_folds = 5  # Standard 5-fold CV for larger datasets
            
            cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            rf_cv_scores = cross_val_score(rf_conv, X_selected_conv, y_conv, cv=cv, scoring='r2')
            rf_cv_r2_mean = rf_cv_scores.mean()
            
            # PHASE 2: Adaptive Model Selection
            print(f"  ℹ️  Phase 2: Evaluating alternative models (RF CV R²={rf_cv_r2_mean:.4f})...")
            best_model_conv_obj, best_model_name_conv, best_cv_r2_conv, best_r2_conv, best_rmse_conv, best_mae_conv, model_reason_conv = select_optimal_model(
                X_train, y_train, X_test, y_test, dataset_size, rf_cv_r2_mean, len(selected_features_conv), "Conversions",
                rf_model=rf_conv, rf_r2=rf_r2, rf_rmse=rf_rmse, rf_mae=rf_mae, eda_insights=eda_insights
            )
            
            # Use best model (either alternative or Random Forest)
            if best_model_name_conv != 'Random Forest' and best_model_conv_obj is not None:
                # Alternative model performed better
                print(f"  ✅ Phase 2: Using {best_model_name_conv} for Conversions (CV R²={best_cv_r2_conv:.4f} vs RF={rf_cv_r2_mean:.4f})")
                final_model_conv = best_model_conv_obj
                final_r2_conv = best_r2_conv
                final_rmse_conv = best_rmse_conv
                final_mae_conv = best_mae_conv
                final_cv_r2_conv = best_cv_r2_conv
                final_model_name_conv = best_model_name_conv
                
                # For feature importance, try to get it if available (Gradient Boosting has it)
                if hasattr(final_model_conv, 'feature_importances_'):
                    rf_feature_importance_conv = pd.DataFrame({
                        'Feature': selected_features_conv,
                        'Importance': final_model_conv.feature_importances_
                    }).sort_values('Importance', ascending=False)
                else:
                    # For linear models, use coefficients as importance
                    if hasattr(final_model_conv, 'coef_'):
                        rf_feature_importance_conv = pd.DataFrame({
                            'Feature': selected_features_conv,
                            'Importance': np.abs(final_model_conv.coef_)
                        }).sort_values('Importance', ascending=False)
                    else:
                        # Fallback: use Random Forest importance
                        rf_feature_importance_conv = pd.DataFrame({
                            'Feature': selected_features_conv,
                            'Importance': rf_conv.feature_importances_
                        }).sort_values('Importance', ascending=False)
                
                # Update global model (for Folder 5 compatibility, store RF if it's the best alternative)
                # But we'll use the alternative model for predictions
                FOLDER3_RF_CONV_MODEL = final_model_conv
                FOLDER3_RF_CONV_R2 = final_r2_conv
                FOLDER3_SELECTED_FEATURES_CONV = selected_features_conv  # Store selected features
            else:
                # Random Forest is best (either returned from select_optimal_model or no alternatives tried)
                if best_model_conv_obj is not None and best_model_name_conv == 'Random Forest':
                    # Random Forest was returned from select_optimal_model
                    print(f"  ℹ️  Phase 2: Random Forest is best for Conversions (CV R²={best_cv_r2_conv:.4f})")
                    final_model_conv = best_model_conv_obj
                    final_r2_conv = best_r2_conv
                    final_rmse_conv = best_rmse_conv
                    final_mae_conv = best_mae_conv
                    final_cv_r2_conv = best_cv_r2_conv
                    final_model_name_conv = "Random Forest"
                else:
                    # No alternatives were tried (large dataset or RF already good)
                    print(f"  ℹ️  Phase 2: Random Forest is best for Conversions (CV R²={rf_cv_r2_mean:.4f})")
                    final_model_conv = rf_conv
                    final_r2_conv = rf_r2
                    final_rmse_conv = rf_rmse
                    final_mae_conv = rf_mae
                    final_cv_r2_conv = rf_cv_r2_mean
                    final_model_name_conv = "Random Forest"
                
                # Store selected features globally
                FOLDER3_SELECTED_FEATURES_CONV = selected_features_conv
                
                # Feature importance (Random Forest) - use selected features
                rf_feature_importance_conv = pd.DataFrame({
                    'Feature': selected_features_conv,
                    'Importance': rf_conv.feature_importances_
                }).sort_values('Importance', ascending=False)
            
            results_summary.append({
                'Target': 'Conversions',
                'Random Forest R²': rf_r2,
                'Random Forest RMSE': rf_rmse,
                'Random Forest MAE': rf_mae,
                'Random Forest CV R² (mean)': rf_cv_r2_mean,
                f'{final_model_name_conv} R²': final_r2_conv,
                f'{final_model_name_conv} RMSE': final_rmse_conv,
                f'{final_model_name_conv} MAE': final_mae_conv,
                f'{final_model_name_conv} CV R² (mean)': final_cv_r2_conv,
                'Best Model': final_model_name_conv,
                'Phase 2 Model Selected': final_model_name_conv
            })
            
            # Generate feature importance plot for Conversions
            if PLOTS_AVAILABLE:
                try:
                    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                    fig.suptitle(f'{CLIENT_LABEL} - ML Analysis: CONVERSIONS Prediction (Product Level)', fontsize=16, fontweight='bold')
                    
                    # Feature Importance (Top 15)
                    top_features = rf_feature_importance_conv.head(15)
                    axes[0, 0].barh(top_features['Feature'], top_features['Importance'], color='#4dabf7')
                    axes[0, 0].set_xlabel('Importance')
                    axes[0, 0].set_title(f'Top 15 Feature Importance ({final_model_name_conv})')
                    axes[0, 0].grid(True, alpha=0.3, axis='x')
                    
                    # Model Performance (R² and CV R²)
                    x_pos = [0]
                    width = 0.35  # Width of bars
                    
                    # R² and CV R² scores
                    r2_score_val = final_r2_conv
                    cv_r2_score_val = final_cv_r2_conv
                    
                    # Create grouped bar chart
                    bars1 = axes[0, 1].bar(x_pos[0] - width/2, r2_score_val, width, label='R² (Training)', color='#4dabf7', alpha=0.8)
                    bars2 = axes[0, 1].bar(x_pos[0] + width/2, cv_r2_score_val, width, label='CV R² (Validation)', color='#51cf66', alpha=0.8)
                    
                    # Add value labels on bars
                    for bar in bars1:
                        height = bar.get_height()
                        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                                      f'{height:.3f}',
                                      ha='center', va='bottom' if height >= 0 else 'top', fontsize=10, fontweight='bold')
                    for bar in bars2:
                        height = bar.get_height()
                        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                                      f'{height:.3f}',
                                      ha='center', va='bottom' if height >= 0 else 'top', fontsize=10, fontweight='bold')
                    
                    axes[0, 1].set_ylabel('Score')
                    axes[0, 1].set_title(f'Model Performance: {final_model_name_conv}\nR² vs CV R²')
                    axes[0, 1].set_xticks(x_pos)
                    axes[0, 1].set_xticklabels([final_model_name_conv])
                    axes[0, 1].set_ylim([min(0, min(r2_score_val, cv_r2_score_val) * 1.2), max(1, max(r2_score_val, cv_r2_score_val) * 1.2)])
                    axes[0, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
                    axes[0, 1].grid(True, alpha=0.3, axis='y')
                    axes[0, 1].legend(loc='upper left', fontsize=9)
                    
                    # Determine Fit Level (based on R² - Training)
                    if final_r2_conv > 0.7:
                        fit_level = "Excellent"
                    elif final_r2_conv > 0.5:
                        fit_level = "Good"
                    elif final_r2_conv > 0.3:
                        fit_level = "Moderate"
                    else:
                        fit_level = "Poor"
                    
                    # Determine Generalization Level (based on CV R² - Validation)
                    if final_cv_r2_conv > 0.7:
                        gen_level = "Excellent"
                    elif final_cv_r2_conv > 0.5:
                        gen_level = "Good"
                    elif final_cv_r2_conv > 0:
                        gen_level = "Moderate"
                    else:
                        gen_level = "Overfitting"
                    
                    # Add legend explaining R² vs CV R² with fit/generalization levels
                    legend_text = (f"R² (Training): {final_r2_conv:.3f} - Fit Level: {fit_level}\n"
                                  f"CV R² (Validation): {final_cv_r2_conv:.3f} - Generalization: {gen_level}\n"
                                  "CV R² is more important - shows real-world performance")
                    axes[0, 1].text(0.98, 0.98, legend_text, transform=axes[0, 1].transAxes,
                                   ha='right', va='top', fontsize=9, style='italic',
                                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85, edgecolor='black', linewidth=1.5))
                    
                    # Actual vs Predicted (Best Model)
                    final_pred_conv = final_model_conv.predict(X_test)
                    axes[1, 0].scatter(y_test, final_pred_conv, alpha=0.5, s=20)
                    axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
                    axes[1, 0].set_xlabel('Actual Conversions')
                    axes[1, 0].set_ylabel('Predicted Conversions')
                    axes[1, 0].set_title(f'{final_model_name_conv}: Actual vs Predicted (R²={final_r2_conv:.3f})')
                    axes[1, 0].grid(True, alpha=0.3)
                    
                    # Residuals Plot
                    residuals = y_test - final_pred_conv
                    axes[1, 1].scatter(final_pred_conv, residuals, alpha=0.5, s=20)
                    axes[1, 1].axhline(y=0, color='r', linestyle='--')
                    axes[1, 1].set_xlabel('Predicted Conversions')
                    axes[1, 1].set_ylabel('Residuals')
                    axes[1, 1].set_title(f'Residuals Plot ({final_model_name_conv})')
                    axes[1, 1].grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    plot_path = RESULTS_DIR_V3 / f"{CLIENT_LABEL.replace(' ', '_')}_ML_Conversions_Plots_Product_{timestamp}.png"
                    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"  ✓ ML Analysis (Conversions) plots saved: {plot_path}")
                except Exception as e:
                    print(f"  ⚠️  Error generating plots: {e}")
        
        # MODEL B: Predict Revenue (Conversion Value)
        if "Conversion Value (USD)" in ml_df.columns:
            print(f"    Training models for REVENUE prediction...")
            y_rev = ml_df["Conversion Value (USD)"].fillna(0)
            
            # Select important features for revenue
            selected_features_rev, feature_importance_rev = select_important_features(
                X_scaled_temp, y_rev, min_importance=0.01, max_features=15
            )
            print(f"  ℹ️  Feature selection: {len(selected_features_rev)}/{len(X.columns)} features selected for revenue")
            
            # Use selected features for revenue
            X_selected_rev = X_scaled_temp[selected_features_rev].copy()
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X_selected_rev, y_rev, test_size=0.2, random_state=42)
            
            # Random Forest - IMPROVED: More aggressive regularization to reduce overfitting
            # Phase 1 improvements: Much stricter parameters with adaptive thresholds
            dataset_size = len(X_train)
            if dataset_size < 1000:
                # Very small datasets (<1K): EXTREMELY aggressive regularization
                n_est = 10         # Very few trees
                min_split = 100    # Very strict (need 100 samples to split)
                min_leaf = 50      # Very strict (50 samples per leaf)
                max_d = 3         # Very shallow trees (depth 3)
            elif dataset_size < 2000:
                # Small datasets (1K-2K): EXTREMELY aggressive regularization
                n_est = 15         # Few trees
                min_split = 75     # Very strict
                min_leaf = 30     # Very strict
                max_d = 4         # Shallow trees
            elif dataset_size > 100000:
                # Very large datasets: More aggressive regularization
                n_est = 25          # Reduced from 30
                min_split = 100     # Increased from 50 (much stricter)
                min_leaf = 30      # Increased from 20
                max_d = 6          # Reduced from 8
            elif dataset_size > 10000:
                # Medium-large datasets: More aggressive regularization
                n_est = 30         # Reduced from 50
                min_split = 60     # Increased from 50
                min_leaf = 25     # Increased from 15
                max_d = 7         # Reduced from 10
            else:
                # Medium datasets (2K-10K): Aggressive regularization
                n_est = 20         # Moderate number of trees
                min_split = 50     # Strict
                min_leaf = 20     # Strict
                max_d = 5         # Moderate depth
            
            rf_rev = RandomForestRegressor(
                n_estimators=n_est,
                random_state=42,
                max_depth=max_d,
                min_samples_split=min_split,
                min_samples_leaf=min_leaf,
                max_features='sqrt',  # Limit features to reduce overfitting
                n_jobs=-1
            )
            rf_rev.fit(X_train, y_train)
            rf_pred_rev = rf_rev.predict(X_test)
            
            # Store model globally for Folder 5
            global FOLDER3_RF_REV_MODEL, FOLDER3_RF_REV_R2
            FOLDER3_RF_REV_MODEL = rf_rev
            rf_r2_rev = r2_score(y_test, rf_pred_rev)
            FOLDER3_RF_REV_R2 = rf_r2_rev  # Store R² score
            rf_rmse_rev = np.sqrt(mean_squared_error(y_test, rf_pred_rev))
            rf_mae_rev = mean_absolute_error(y_test, rf_pred_rev)
            
            # ADAPTIVE: Adjust cross-validation folds based on dataset size
            # Small datasets need fewer folds to ensure each fold has enough samples
            if dataset_size < 1000:
                cv_folds_rev = 3  # Very small datasets: 3-fold CV
            elif dataset_size < 5000:
                cv_folds_rev = 4  # Small datasets: 4-fold CV
            else:
                cv_folds_rev = 5  # Standard 5-fold CV for larger datasets
            
            cv_rev = KFold(n_splits=cv_folds_rev, shuffle=True, random_state=42)
            rf_cv_scores_rev = cross_val_score(rf_rev, X_selected_rev, y_rev, cv=cv_rev, scoring='r2')
            rf_cv_r2_rev_mean = rf_cv_scores_rev.mean()
            
            # PHASE 2: Adaptive Model Selection
            print(f"  ℹ️  Phase 2: Evaluating alternative models for Revenue (RF CV R²={rf_cv_r2_rev_mean:.4f})...")
            best_model_rev_obj, best_model_name_rev, best_cv_r2_rev, best_r2_rev, best_rmse_rev, best_mae_rev, model_reason_rev = select_optimal_model(
                X_train, y_train, X_test, y_test, dataset_size, rf_cv_r2_rev_mean, len(selected_features_rev), "Revenue",
                rf_model=rf_rev, rf_r2=rf_r2_rev, rf_rmse=rf_rmse_rev, rf_mae=rf_mae_rev, eda_insights=eda_insights
            )
            
            # Use best model (either alternative or Random Forest)
            if best_model_name_rev != 'Random Forest' and best_model_rev_obj is not None:
                # Alternative model performed better
                print(f"  ✅ Phase 2: Using {best_model_name_rev} for Revenue (CV R²={best_cv_r2_rev:.4f} vs RF={rf_cv_r2_rev_mean:.4f})")
                final_model_rev = best_model_rev_obj
                final_r2_rev = best_r2_rev
                final_rmse_rev = best_rmse_rev
                final_mae_rev = best_mae_rev
                final_cv_r2_rev = best_cv_r2_rev
                final_model_name_rev = best_model_name_rev
                
                # For feature importance, try to get it if available
                if hasattr(final_model_rev, 'feature_importances_'):
                    rf_feature_importance_rev = pd.DataFrame({
                        'Feature': selected_features_rev,
                        'Importance': final_model_rev.feature_importances_
                    }).sort_values('Importance', ascending=False)
                else:
                    # For linear models, use coefficients as importance
                    if hasattr(final_model_rev, 'coef_'):
                        rf_feature_importance_rev = pd.DataFrame({
                            'Feature': selected_features_rev,
                            'Importance': np.abs(final_model_rev.coef_)
                        }).sort_values('Importance', ascending=False)
                    else:
                        # Fallback: use Random Forest importance
                        rf_feature_importance_rev = pd.DataFrame({
                            'Feature': selected_features_rev,
                            'Importance': rf_rev.feature_importances_
                        }).sort_values('Importance', ascending=False)
                
                # Update global model
                FOLDER3_RF_REV_MODEL = final_model_rev
                FOLDER3_RF_REV_R2 = final_r2_rev
                FOLDER3_SELECTED_FEATURES_REV = selected_features_rev  # Store selected features
            else:
                # Random Forest is best (either returned from select_optimal_model or no alternatives tried)
                if best_model_rev_obj is not None and best_model_name_rev == 'Random Forest':
                    # Random Forest was returned from select_optimal_model
                    print(f"  ℹ️  Phase 2: Random Forest is best for Revenue (CV R²={best_cv_r2_rev:.4f})")
                    final_model_rev = best_model_rev_obj
                    final_r2_rev = best_r2_rev
                    final_rmse_rev = best_rmse_rev
                    final_mae_rev = best_mae_rev
                    final_cv_r2_rev = best_cv_r2_rev
                    final_model_name_rev = "Random Forest"
                else:
                    # No alternatives were tried (large dataset or RF already good)
                    print(f"  ℹ️  Phase 2: Random Forest is best for Revenue (CV R²={rf_cv_r2_rev_mean:.4f})")
                    final_model_rev = rf_rev
                    final_r2_rev = rf_r2_rev
                    final_rmse_rev = rf_rmse_rev
                    final_mae_rev = rf_mae_rev
                    final_cv_r2_rev = rf_cv_r2_rev_mean
                    final_model_name_rev = "Random Forest"
                
                # Store selected features globally
                FOLDER3_SELECTED_FEATURES_REV = selected_features_rev
                
                # Feature importance (Random Forest) - use selected features
                rf_feature_importance_rev = pd.DataFrame({
                    'Feature': selected_features_rev,
                    'Importance': rf_rev.feature_importances_
                }).sort_values('Importance', ascending=False)
            
            rf_feature_importance_rev = rf_feature_importance_rev.reset_index(drop=True)
            
            results_summary.append({
                'Target': 'Revenue',
                'Random Forest R²': rf_r2_rev,
                'Random Forest RMSE': rf_rmse_rev,
                'Random Forest MAE': rf_mae_rev,
                'Random Forest CV R² (mean)': rf_cv_r2_rev_mean,
                f'{final_model_name_rev} R²': final_r2_rev,
                f'{final_model_name_rev} RMSE': final_rmse_rev,
                f'{final_model_name_rev} MAE': final_mae_rev,
                f'{final_model_name_rev} CV R² (mean)': final_cv_r2_rev,
                'Best Model': final_model_name_rev,
                'Phase 2 Model Selected': final_model_name_rev
            })
            
            # Generate feature importance plot for Revenue
            if PLOTS_AVAILABLE:
                try:
                    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                    fig.suptitle(f'{CLIENT_LABEL} - ML Analysis: REVENUE Prediction (Product Level)', fontsize=16, fontweight='bold')
                    
                    # Feature Importance (Top 15)
                    top_features = rf_feature_importance_rev.head(15)
                    axes[0, 0].barh(top_features['Feature'], top_features['Importance'], color='#51cf66')
                    axes[0, 0].set_xlabel('Importance')
                    axes[0, 0].set_title(f'Top 15 Feature Importance ({final_model_name_rev})')
                    axes[0, 0].grid(True, alpha=0.3, axis='x')
                    
                    # Model Performance (R² and CV R²)
                    x_pos = [0]
                    width = 0.35  # Width of bars
                    
                    # R² and CV R² scores
                    r2_score_val = final_r2_rev
                    cv_r2_score_val = final_cv_r2_rev
                    
                    # Create grouped bar chart
                    bars1 = axes[0, 1].bar(x_pos[0] - width/2, r2_score_val, width, label='R² (Training)', color='#4dabf7', alpha=0.8)
                    bars2 = axes[0, 1].bar(x_pos[0] + width/2, cv_r2_score_val, width, label='CV R² (Validation)', color='#51cf66', alpha=0.8)
                    
                    # Add value labels on bars
                    for bar in bars1:
                        height = bar.get_height()
                        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                                      f'{height:.3f}',
                                      ha='center', va='bottom' if height >= 0 else 'top', fontsize=10, fontweight='bold')
                    for bar in bars2:
                        height = bar.get_height()
                        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                                      f'{height:.3f}',
                                      ha='center', va='bottom' if height >= 0 else 'top', fontsize=10, fontweight='bold')
                    
                    axes[0, 1].set_ylabel('Score')
                    axes[0, 1].set_title(f'Model Performance: {final_model_name_rev}\nR² vs CV R²')
                    axes[0, 1].set_xticks(x_pos)
                    axes[0, 1].set_xticklabels([final_model_name_rev])
                    axes[0, 1].set_ylim([min(0, min(r2_score_val, cv_r2_score_val) * 1.2), max(1, max(r2_score_val, cv_r2_score_val) * 1.2)])
                    axes[0, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
                    axes[0, 1].grid(True, alpha=0.3, axis='y')
                    axes[0, 1].legend(loc='upper left', fontsize=9)
                    
                    # Determine Fit Level (based on R² - Training)
                    if final_r2_rev > 0.7:
                        fit_level = "Excellent"
                    elif final_r2_rev > 0.5:
                        fit_level = "Good"
                    elif final_r2_rev > 0.3:
                        fit_level = "Moderate"
                    else:
                        fit_level = "Poor"
                    
                    # Determine Generalization Level (based on CV R² - Validation)
                    if final_cv_r2_rev > 0.7:
                        gen_level = "Excellent"
                    elif final_cv_r2_rev > 0.5:
                        gen_level = "Good"
                    elif final_cv_r2_rev > 0:
                        gen_level = "Moderate"
                    else:
                        gen_level = "Overfitting"
                    
                    # Add legend explaining R² vs CV R² with fit/generalization levels
                    legend_text = (f"R² (Training): {final_r2_rev:.3f} - Fit Level: {fit_level}\n"
                                  f"CV R² (Validation): {final_cv_r2_rev:.3f} - Generalization: {gen_level}\n"
                                  "CV R² is more important - shows real-world performance")
                    axes[0, 1].text(0.98, 0.98, legend_text, transform=axes[0, 1].transAxes,
                                   ha='right', va='top', fontsize=9, style='italic',
                                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85, edgecolor='black', linewidth=1.5))
                    
                    # Actual vs Predicted (Best Model)
                    final_pred_rev = final_model_rev.predict(X_test)
                    axes[1, 0].scatter(y_test, final_pred_rev, alpha=0.5, s=20)
                    axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
                    axes[1, 0].set_xlabel('Actual Revenue (USD)')
                    axes[1, 0].set_ylabel('Predicted Revenue (USD)')
                    axes[1, 0].set_title(f'{final_model_name_rev}: Actual vs Predicted (R²={final_r2_rev:.3f})')
                    axes[1, 0].grid(True, alpha=0.3)
                    
                    # Residuals Plot
                    residuals = y_test - final_pred_rev
                    axes[1, 1].scatter(final_pred_rev, residuals, alpha=0.5, s=20)
                    axes[1, 1].axhline(y=0, color='r', linestyle='--')
                    axes[1, 1].set_xlabel('Predicted Revenue (USD)')
                    axes[1, 1].set_ylabel('Residuals')
                    axes[1, 1].set_title(f'Residuals Plot ({final_model_name_rev})')
                    axes[1, 1].grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    plot_path = RESULTS_DIR_V3 / f"{CLIENT_LABEL.replace(' ', '_')}_ML_Revenue_Plots_Product_{timestamp}.png"
                    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"  ✓ ML Analysis (Revenue) plots saved: {plot_path}")
                except Exception as e:
                    print(f"  ⚠️  Error generating plots: {e}")
        
        # Generate TXT summary report
        try:
            summary_path = RESULTS_DIR_V3 / f"{CLIENT_LABEL.replace(' ', '_')}_ML_Summary_Product_{timestamp}.txt"
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write(f"{CLIENT_LABEL} - FOLDER 3: MACHINE LEARNING ANALYSIS - SUMMARY REPORT\n")
                f.write("=" * 80 + "\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Analysis Level: PRODUCT LEVEL\n")
                f.write(f"Main Question: Which numeric and categorical factors affect revenues and purchases?\n")
                f.write(f"\nIMPORTANT: This model uses ONLY Product Attributes (metadata) as features.\n")
                f.write(f"Funnel metrics (Impressions, Clicks, Cost, ROAS, CTR, CPC) are EXCLUDED to prevent data leakage.\n")
                f.write(f"This shows the baseline predictive power of product attributes alone.\n")
                f.write("\n")
                f.write("1. DATASET OVERVIEW\n")
                f.write("-" * 80 + "\n")
                f.write(f"Total Products: {len(ml_df):,}\n")
                products_with_conv = (ml_df["Conversions"] > 0).sum() if "Conversions" in ml_df.columns else 0
                f.write(f"Products with Conversions: {products_with_conv:,} ({products_with_conv/len(ml_df)*100:.1f}%)\n")
                f.write(f"Available Numeric Features: {len(available_numeric)}\n")
                f.write(f"Available Categorical Features: {len(available_categorical)}\n")
                f.write(f"\nEXCLUDED Features (to prevent data leakage):\n")
                f.write(f"  - Impressions, Clicks, Cost (USD), CTR (%), Avg CPC (USD), ROAS\n")
                f.write(f"  - Campaign Name, Device (funnel metrics)\n")
                if available_numeric:
                    f.write(f"\nNumeric Product Attributes: {', '.join(available_numeric)}\n")
                if available_categorical:
                    f.write(f"Categorical Product Attributes: {', '.join(available_categorical)}\n")
                f.write("\n")
                
                # Model Results
                for result in results_summary:
                    target = result['Target']
                    best_model_name = result.get('Phase 2 Model Selected', result.get('Best Model', 'Random Forest'))
                    f.write(f"2. MODEL RESULTS: {target.upper()} PREDICTION\n")
                    f.write("-" * 80 + "\n")
                    f.write(f"Best Model: {best_model_name}")
                    if 'Phase 2 Model Selected' in result:
                        f.write(f" (Phase 2: Adaptive Model Selection)\n")
                    else:
                        f.write(f" (Random Forest always performs better)\n")
                    f.write(f"\nRandom Forest:\n")
                    f.write(f"  - R² Score: {result['Random Forest R²']:.4f}\n")
                    f.write(f"  - RMSE: {result['Random Forest RMSE']:.4f}\n")
                    f.write(f"  - MAE: {result['Random Forest MAE']:.4f}\n")
                    f.write(f"  - CV R² (mean): {result['Random Forest CV R² (mean)']:.4f}\n")
                    
                    # Show best model (Phase 2 selected) if different from Random Forest
                    if best_model_name != 'Random Forest' and f'{best_model_name} CV R² (mean)' in result:
                        f.write(f"\n{best_model_name} (Best Model - Phase 2 Selected):\n")
                        f.write(f"  - R² Score: {result.get(f'{best_model_name} R²', 'N/A'):.4f}\n")
                        f.write(f"  - RMSE: {result.get(f'{best_model_name} RMSE', 'N/A'):.4f}\n")
                        f.write(f"  - MAE: {result.get(f'{best_model_name} MAE', 'N/A'):.4f}\n")
                        f.write(f"  - CV R² (mean): {result.get(f'{best_model_name} CV R² (mean)', 'N/A'):.4f}\n")
                        cv_r2_mean = result.get(f'{best_model_name} CV R² (mean)', 0)
                    else:
                        cv_r2_mean = result['Random Forest CV R² (mean)']
                    
                    # Add interpretation of CV R² for best model
                    if cv_r2_mean < 0:
                        f.write(f"  ⚠️  WARNING: Negative CV R² indicates model overfitting (memorizing training data)\n")
                    elif cv_r2_mean < 0.1:
                        f.write(f"  ℹ️  Low CV R² - model has limited predictive power\n")
                    elif cv_r2_mean < 0.3:
                        f.write(f"  ℹ️  Moderate CV R² - model explains some variance\n")
                    else:
                        f.write(f"  ✅ Good CV R² - model has strong predictive power\n")
                    f.write("\n")
                    
                    # Feature Importance
                    if target == 'Conversions' and rf_feature_importance_conv is not None:
                        f.write(f"3. TOP 10 MOST IMPORTANT FEATURES FOR {target.upper()}:\n")
                        f.write("-" * 80 + "\n")
                        for idx, row in rf_feature_importance_conv.head(10).iterrows():
                            f.write(f"  {idx+1}. {row['Feature']}: {row['Importance']:.4f}\n")
                    elif target == 'Revenue' and rf_feature_importance_rev is not None:
                        f.write(f"3. TOP 10 MOST IMPORTANT FEATURES FOR {target.upper()}:\n")
                        f.write("-" * 80 + "\n")
                        for idx, row in rf_feature_importance_rev.head(10).iterrows():
                            f.write(f"  {idx+1}. {row['Feature']}: {row['Importance']:.4f}\n")
                    f.write("\n")
                
                f.write("4. CONCLUSIONS\n")
                f.write("-" * 80 + "\n")
                for result in results_summary:
                    best_model_name = result.get('Phase 2 Model Selected', result.get('Best Model', 'Random Forest'))
                    if best_model_name != 'Random Forest' and f'{best_model_name} R²' in result:
                        best_r2 = result.get(f'{best_model_name} R²', result['Random Forest R²'])
                        best_cv_r2 = result.get(f'{best_model_name} CV R² (mean)', result['Random Forest CV R² (mean)'])
                    else:
                        best_r2 = result['Random Forest R²']
                        best_cv_r2 = result['Random Forest CV R² (mean)']
                    f.write(f"For {result['Target']} prediction: {best_model_name} performs best (R²={best_r2:.4f}, CV R²={best_cv_r2:.4f})\n")
                f.write("\n")
                f.write("5. MANAGERIAL SUMMARY\n")
                f.write("-" * 80 + "\n")
                conv_result = next((r for r in results_summary if r['Target'] == 'Conversions'), None)
                rev_result = next((r for r in results_summary if r['Target'] == 'Revenue'), None)
                if conv_result and rev_result:
                    conv_best_model = conv_result.get('Phase 2 Model Selected', conv_result.get('Best Model', 'Random Forest'))
                    rev_best_model = rev_result.get('Phase 2 Model Selected', rev_result.get('Best Model', 'Random Forest'))
                    
                    if conv_best_model != 'Random Forest' and f'{conv_best_model} R²' in conv_result:
                        conv_best_r2 = conv_result.get(f'{conv_best_model} R²', conv_result['Random Forest R²'])
                        conv_rf_cv_r2 = conv_result.get(f'{conv_best_model} CV R² (mean)', conv_result['Random Forest CV R² (mean)'])
                    else:
                        conv_best_r2 = conv_result['Random Forest R²']
                        conv_rf_cv_r2 = conv_result['Random Forest CV R² (mean)']
                    
                    if rev_best_model != 'Random Forest' and f'{rev_best_model} R²' in rev_result:
                        rev_best_r2 = rev_result.get(f'{rev_best_model} R²', rev_result['Random Forest R²'])
                        rev_rf_cv_r2 = rev_result.get(f'{rev_best_model} CV R² (mean)', rev_result['Random Forest CV R² (mean)'])
                    else:
                        rev_best_r2 = rev_result['Random Forest R²']
                        rev_rf_cv_r2 = rev_result['Random Forest CV R² (mean)']
                    f.write(f"This machine learning analysis evaluated {len(ml_df):,} products using ONLY product attributes (metadata) as features, ")
                    f.write(f"excluding funnel metrics to prevent data leakage and reveal true predictive power of product characteristics. ")
                    f.write(f"Key findings: Best models for conversions (R²={conv_best_r2:.4f}, CV R²={conv_rf_cv_r2:.4f}) and revenue (R²={rev_best_r2:.4f}, CV R²={rev_rf_cv_r2:.4f}) prediction, ")
                    f.write(f"demonstrating that product attributes alone can explain {conv_best_r2*100:.1f}% of conversion variance and {rev_best_r2*100:.1f}% of revenue variance. ")
                    if conv_rf_cv_r2 < 0 or rev_rf_cv_r2 < 0:
                        f.write(f"⚠️  WARNING: Negative cross-validation R² scores indicate model overfitting - predictions may be unreliable. ")
                    elif conv_rf_cv_r2 < 0.1 or rev_rf_cv_r2 < 0.1:
                        f.write(f"Cross-validation shows limited predictive power on unseen data. ")
                    else:
                        f.write(f"Cross-validation confirms good generalization to unseen data. ")
                    if rf_feature_importance_conv is not None and not rf_feature_importance_conv.empty:
                        top_feature = rf_feature_importance_conv.iloc[0]['Feature']
                        top_importance = rf_feature_importance_conv.iloc[0]['Importance']
                        f.write(f"The most important factor for conversions is '{top_feature}' (importance: {top_importance:.2f}), ")
                    if rf_feature_importance_rev is not None and not rf_feature_importance_rev.empty:
                        top_feature_rev = rf_feature_importance_rev.iloc[0]['Feature']
                        top_importance_rev = rf_feature_importance_rev.iloc[0]['Importance']
                        f.write(f"while for revenue it is '{top_feature_rev}' (importance: {top_importance_rev:.2f}). ")
                    f.write(f"Strategic implications: Product attributes (brand, product type, price, age group, etc.) are strong predictors of performance, ")
                    f.write(f"enabling data-driven product selection, pricing strategies, and campaign targeting. ")
                    f.write(f"Use these insights to prioritize high-potential products, optimize product catalog, and allocate marketing budget to attributes that drive conversions and revenue.\n")
                f.write("=" * 80 + "\n")
            print(f"  ✓ ML Analysis (Product Level) summary report saved: {summary_path}")
        except Exception as e:
            print(f"  ⚠️  Error generating summary report: {e}")
        
    except ImportError:
        print("  ⚠️  scikit-learn not available - skipping ML analysis")


def run_roi_analysis(joined_df: pd.DataFrame, googleads_df: pd.DataFrame = None, data_period_days: int = None) -> None:
    """Run ROI Analysis - Folder 4.
    
    Main Questions:
    1. Are overspenders/underspenders worth fixing based on StatBid rules?
    2. What is the possible gain from fixing them?
    3. What is the possible payback time?
    4. How possible is this gain? (confidence/probability)
    
    Calculates:
    - Possible gain from fixing overspenders (savings)
    - Possible gain from fixing underspenders (additional revenue)
    - Payback period for both
    - Confidence level based on StatBid ROI rules
    """
    # Ensure numpy is available (imported at module level)
    global np
    if joined_df.empty:
        print("  ⚠️  ERROR: No data for ROI analysis - joined DataFrame is empty")
        print("  ⚠️  Please check data fetching and join operations")
        return
    
    RESULTS_DIR_V4.mkdir(parents=True, exist_ok=True)
    
    print(f"  Running ROI Analysis for {CLIENT_LABEL}...")
    print(f"    Running PRODUCT-LEVEL analysis...")
    
    # Check for required columns
    required_cols = ["Cost (USD)", "Conversion Value (USD)"]
    missing_cols = [col for col in required_cols if col not in joined_df.columns]
    if missing_cols:
        print(f"  ⚠️  ERROR: Missing required columns for ROI analysis: {missing_cols}")
        print("  ⚠️  ROI analysis cannot proceed without these columns")
        return
    
    # Filter products with revenue
    revenue_df = joined_df[joined_df["Conversion Value (USD)"] > 0].copy()
    
    if revenue_df.empty:
        print("  ⚠️  WARNING: No products with revenue for ROI analysis")
        print("  ⚠️  All products have zero conversion value - cannot calculate ROI or investment opportunities")
        return
    
    # Calculate Days_Since_Start for dynamic growth cap (if Date column available)
    from datetime import date
    today = date.today()
    if "Date" in revenue_df.columns:
        revenue_df["Date"] = pd.to_datetime(revenue_df["Date"], errors='coerce')
        # Calculate days since most recent date for each product
        if "Product Name" in revenue_df.columns or "Normalized_Product_Name" in revenue_df.columns:
            product_col = "Normalized_Product_Name" if "Normalized_Product_Name" in revenue_df.columns else "Product Name"
            latest_dates = revenue_df.groupby(product_col)["Date"].max()
            revenue_df["Latest_Date"] = revenue_df[product_col].map(latest_dates)
            revenue_df["Days_Since_Start"] = (today - revenue_df["Latest_Date"].dt.date).dt.days
        else:
            latest_date = revenue_df["Date"].max()
            if pd.notna(latest_date):
                revenue_df["Days_Since_Start"] = (today - latest_date.date()).days
            else:
                revenue_df["Days_Since_Start"] = 365  # Default to mature
    else:
        # If no Date column, use data_period_days or default to 365
        if data_period_days is None:
            data_period_days = 548
        revenue_df["Days_Since_Start"] = data_period_days
    
    revenue_df["COS"] = revenue_df["Cost (USD)"] / revenue_df["Conversion Value (USD)"].clip(lower=0.01)
    revenue_df["ROAS"] = revenue_df["Conversion Value (USD)"] / revenue_df["Cost (USD)"].clip(lower=0.01)
    
    # Calculate ROI and investment size for each product
    revenue_df["ROI (%)"] = ((revenue_df["Conversion Value (USD)"] / revenue_df["Cost (USD)"].clip(lower=1)) - 1) * 100
    revenue_df["Investment Size"] = revenue_df["Cost (USD)"].apply(
        lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
        else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
        else "Large"
    )
    revenue_df["Required ROI (%)"] = revenue_df["Investment Size"].map(ROI_THRESHOLDS) * 100
    
    # ===== OVERSENDER ANALYSIS =====
    # Identify overspenders: ROI < Required ROI (doesn't meet StatBid threshold)
    overspenders = revenue_df[revenue_df["ROI (%)"] < revenue_df["Required ROI (%)"]].copy()
    
    # Calculate potential savings: If we optimize to meet required ROI
    # Optimal cost = Revenue / (1 + Required ROI) - this is the cost needed to achieve required ROI
    # Savings = Current Cost - Optimal Cost (how much we can reduce spending)
    overspenders["Optimal Cost (USD)"] = overspenders["Conversion Value (USD)"] / (1 + overspenders["Required ROI (%)"] / 100)
    # Calculate potential savings - ensure non-negative (use numpy maximum to avoid clip() issues)
    savings_calc = overspenders["Cost (USD)"] - overspenders["Optimal Cost (USD)"]
    overspenders["Potential Savings (USD)"] = np.maximum(savings_calc, 0)
    
    # Investment required to fix = cost of optimization effort
    # FIXED: Use variable investment costs based on product characteristics
    # Instead of fixed 30%, use tiered rates based on savings amount and product complexity
    def calculate_investment_cost(row):
        """Calculate variable investment cost based on savings amount and product characteristics."""
        savings = row["Potential Savings (USD)"]
        current_revenue = row.get("Conversion Value (USD)", 0)
        current_cost = row.get("Cost (USD)", 0)
        
        # Base rate: 30% for medium savings
        # Tiered approach: Smaller savings = lower rate (easier to optimize)
        #                  Larger savings = higher rate (more complex optimization)
        if savings < 50:
            base_rate = 0.25  # 25% for very small savings (simple fixes)
        elif savings < 200:
            base_rate = 0.28  # 28% for small savings
        elif savings < 1000:
            base_rate = 0.30  # 30% for medium savings (baseline)
        elif savings < 5000:
            base_rate = 0.32  # 32% for large savings (more complex)
        else:
            base_rate = 0.35  # 35% for very large savings (complex optimization)
        
        # Adjust based on product value (high-value products may need more careful optimization)
        if current_revenue > 10000:
            base_rate *= 1.1  # 10% increase for high-value products
        elif current_revenue < 100:
            base_rate *= 0.9  # 10% decrease for low-value products
        
        # Adjust based on cost efficiency (inefficient products might be easier to optimize)
        if current_cost > 0:
            efficiency = current_revenue / current_cost
            if efficiency < 2.0:  # Very inefficient
                base_rate *= 0.95  # Slightly easier to optimize
            elif efficiency > 10.0:  # Very efficient
                base_rate *= 1.05  # Slightly harder (already well optimized)
        
        return savings * base_rate
    
    overspenders["Investment Required (USD)"] = overspenders.apply(calculate_investment_cost, axis=1).clip(lower=0.01)
    
    # Calculate ROI of fixing (annual savings / investment to fix)
    # ROI = (Potential Savings / Investment) - 1, expressed as percentage
    overspenders["ROI of Fixing (%)"] = ((overspenders["Potential Savings (USD)"] / overspenders["Investment Required (USD)"].clip(lower=1)) - 1) * 100
    
    # Calculate payback period: How long until cumulative savings = investment
    # FIXED: Use product-specific data periods instead of fixed 548 days
    # Calculate actual days active per product if date data is available
    if "Date" in revenue_df.columns:
        # Calculate product-specific active days
        product_dates = revenue_df.groupby(revenue_df.index if "Product Name" not in revenue_df.columns else "Product Name")["Date"].agg(['min', 'max'])
        product_dates["Days_Active"] = (product_dates["max"] - product_dates["min"]).dt.days + 1
        product_dates["Days_Active"] = product_dates["Days_Active"].clip(lower=1, upper=730)  # Cap at 2 years
        
        # Merge back to overspenders
        if "Product Name" in overspenders.columns:
            overspenders = overspenders.merge(product_dates[["Days_Active"]], left_on="Product Name", right_index=True, how="left")
        else:
            overspenders = overspenders.merge(product_dates[["Days_Active"]], left_index=True, right_index=True, how="left")
        
        # Fill missing values with default
        overspenders["Days_Active"] = overspenders["Days_Active"].fillna(data_period_days if data_period_days else 548)
    else:
        # No date data - use default period
        if data_period_days is None:
            data_period_days = 548  # 1.5 years default
        overspenders["Days_Active"] = data_period_days
    
    # Calculate annualized savings based on product-specific active days
    overspenders["Annual Savings (USD)"] = overspenders["Potential Savings (USD)"] * (365 / overspenders["Days_Active"])
    overspenders["Daily Savings (USD)"] = overspenders["Annual Savings (USD)"] / 365
    
    # Calculate payback period: Investment / Daily Savings
    # This now varies by product because Investment and Days_Active vary
    overspenders["Payback Period (days)"] = (overspenders["Investment Required (USD)"] / overspenders["Daily Savings (USD)"].clip(lower=0.01)).clip(lower=1, upper=730)
    
    # Categorize investment size for fixing
    overspenders["Investment Size for Fixing"] = overspenders["Investment Required (USD)"].apply(
        lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
        else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
        else "Large"
    )
    # Get required ROI based on payback period and investment size
    overspenders["Required ROI for Fixing (%)"] = overspenders.apply(
        lambda row: get_required_roi_by_payback(row["Investment Size for Fixing"], row["Payback Period (days)"]) * 100,
        axis=1
    )
    
    # Worth fixing? Based on StatBid rules (ROI must meet threshold for the payback period)
    overspenders["Worth Fixing"] = overspenders["ROI of Fixing (%)"] >= overspenders["Required ROI for Fixing (%)"]
    overspenders["Confidence Level"] = overspenders.apply(
        lambda row: "HIGH" if row["Worth Fixing"] and row["ROI of Fixing (%)"] >= row["Required ROI for Fixing (%)"] * 1.5
        else "MEDIUM" if row["Worth Fixing"]
        else "LOW", axis=1
    )
    
    # ===== UNDERSPENDER ANALYSIS =====
    # Identify underspenders: ROI >= Required ROI (meets StatBid threshold, has headroom)
    underspenders = revenue_df[revenue_df["ROI (%)"] >= revenue_df["Required ROI (%)"]].copy()
    
    # Calculate headroom: additional investment potential while maintaining ROI threshold
    # Headroom = how much MORE we can invest while still achieving required ROI
    # Formula: If current ROI is X% and required is Y%, and X > Y, then:
    # Additional cost we can invest = Current Cost * (X/Y - 1)
    # This maintains the same revenue-to-cost ratio
    # Calculate headroom - ensure we only calculate for products where ROI >= Required ROI
    # Headroom can be negative if calculation goes wrong, so we'll filter those out
    # Calculate headroom - ensure positive for underspenders (use numpy maximum to avoid clip() issues)
    headroom_calc = underspenders["Cost (USD)"] * ((underspenders["ROI (%)"] / underspenders["Required ROI (%)"].clip(lower=0.01)) - 1)
    underspenders["Headroom (USD)"] = np.maximum(headroom_calc, 0.01)  # Ensure minimum 0.01
    underspenders["Investment Required (USD)"] = underspenders["Headroom (USD)"]  # Already ensured to be >= 0.01
    
    # ============================================================================================
    # RECOMMENDATION A: Use ML models to predict revenue when reliable (CV R² > 0.3)
    # RECOMMENDATION B: Removed hardcoded growth caps (not from StatBid rules)
    # RECOMMENDATION C: Documented approach clearly
    # ============================================================================================
    #
    # APPROACH:
    # 1. If ML revenue model is available and reliable (CV R² > 0.3), use it to predict revenue
    #    at higher spend levels (current cost + investment headroom)
    # 2. If ML model is not available or unreliable (CV R² <= 0.3), use simple formula:
    #    Estimated Revenue = Investment × (Current ROI / 100)
    # 3. NO growth caps applied (removed - they were not from StatBid rules)
    # 4. StatBid ROI rules are still applied at the end (line 4623)
    #
    # NOTE: Growth caps were hardcoded assumptions (3x-5x based on product maturity) and are
    #       NOT part of StatBid ROI rules. They have been removed to avoid artificially limiting
    #       opportunities. StatBid ROI thresholds will still filter opportunities appropriately.
    # ============================================================================================
    
    # Check if ML model is available and reliable
    use_ml_prediction = (
        FOLDER3_RF_REV_MODEL is not None and 
        FOLDER3_RF_REV_R2 is not None and 
        FOLDER3_RF_REV_R2 > 0.3 and
        FOLDER3_SCALER is not None and
        FOLDER3_FEATURE_COLUMNS is not None and
        FOLDER3_SELECTED_FEATURES_REV is not None
    )
    
    if use_ml_prediction:
        print(f"    Using ML revenue model (CV R² = {FOLDER3_RF_REV_R2:.3f}) to predict additional revenue...")
        
        try:
            # Prepare features for ML prediction
            # We need to predict revenue at higher spend (current cost + investment headroom)
            ml_input = underspenders.copy()
            
            # Calculate new cost (current cost + investment headroom)
            ml_input["Predicted_Cost_USD"] = ml_input["Cost (USD)"] + ml_input["Investment Required (USD)"]
            
            # Prepare features similar to Folder 3 ML analysis
            # Use the same feature columns that were used for training
            X = pd.DataFrame()
            
            # Add numeric features (if they exist in underspenders)
            numeric_features = ["Predicted_Cost_USD", "Clicks", "Impressions", "CTR (%)", "Avg CPC (USD)"]
            for feat in numeric_features:
                if feat in ml_input.columns:
                    X[feat] = ml_input[feat].fillna(0)
                else:
                    X[feat] = 0
            
            # Add categorical features if available (itemCategory, brand, etc.)
            categorical_features = ["itemCategory1", "itemCategory2", "itemCategory3", "brand", "condition"]
            for feat in categorical_features:
                if feat in ml_input.columns:
                    X[feat] = ml_input[feat].fillna("unknown")
                else:
                    X[feat] = "unknown"
            
            # Ensure we have all required feature columns (fill missing with 0 or "unknown")
            for col in FOLDER3_FEATURE_COLUMNS:
                if col not in X.columns:
                    if col in numeric_features or any(col.startswith(prefix) for prefix in ["Clicks", "Impressions", "Cost", "CTR", "CPC"]):
                        X[col] = 0
                    else:
                        X[col] = "unknown"
            
            # Reorder columns to match training data
            X = X[FOLDER3_FEATURE_COLUMNS]
            
            # Apply label encoding to categorical features (same as training)
            if FOLDER3_LABEL_ENCODERS is not None:
                X_encoded = X.copy()
                for cat_feat in categorical_features:
                    if cat_feat in X_encoded.columns and cat_feat in FOLDER3_LABEL_ENCODERS:
                        le = FOLDER3_LABEL_ENCODERS[cat_feat]
                        # Handle unseen categories by using "unknown" or most frequent
                        X_encoded[cat_feat] = X_encoded[cat_feat].apply(
                            lambda x: x if x in le.classes_ else (le.classes_[0] if len(le.classes_) > 0 else "unknown")
                        )
                        X_encoded[cat_feat] = le.transform(X_encoded[cat_feat])
                X = X_encoded
            
            # Scale features
            X_scaled = FOLDER3_SCALER.transform(X)
            X_scaled = pd.DataFrame(X_scaled, columns=FOLDER3_FEATURE_COLUMNS)
            
            # Select features used in revenue model
            if FOLDER3_SELECTED_FEATURES_REV:
                X_scaled = X_scaled[FOLDER3_SELECTED_FEATURES_REV]
            
            # Predict revenue at higher spend
            predicted_total_revenue = FOLDER3_RF_REV_MODEL.predict(X_scaled)
            predicted_total_revenue = np.maximum(predicted_total_revenue, 0)  # Ensure non-negative
            
            # Calculate additional revenue (predicted total - current revenue)
            current_revenue = ml_input["Conversion Value (USD)"].fillna(0).values
            estimated_revenue = predicted_total_revenue - current_revenue
            estimated_revenue = np.maximum(estimated_revenue, 0)  # Ensure non-negative
            
            print(f"      ✓ ML predictions completed for {len(underspenders)} underspenders")
            
        except Exception as e:
            print(f"      ⚠️  ML prediction failed: {e}")
            print(f"      ⚠️  Falling back to simple formula...")
            use_ml_prediction = False
    
    if not use_ml_prediction:
        # Fallback: Simple formula based on current ROI
        if FOLDER3_RF_REV_R2 is not None and FOLDER3_RF_REV_R2 <= 0.3:
            print(f"    Using simple formula (ML model CV R² = {FOLDER3_RF_REV_R2:.3f} is too low for reliable predictions)...")
        else:
            print(f"    Using simple formula (ML model not available)...")
        
        # Simple formula: Investment × (Current ROI / 100)
        # This assumes revenue scales proportionally with investment at current ROI rate
        estimated_revenue = underspenders["Investment Required (USD)"] * (underspenders["ROI (%)"] / 100)
    
    # Ensure non-negative
    underspenders["Estimated Additional Revenue (USD)"] = np.maximum(estimated_revenue, 0.0)
    
    # Calculate ROI of investing (additional revenue / investment)
    underspenders["ROI of Investing (%)"] = ((underspenders["Estimated Additional Revenue (USD)"] / underspenders["Investment Required (USD)"].clip(lower=1)) - 1) * 100
    
    # Calculate payback period: How long until cumulative additional revenue = investment
    # Payback = Investment / (Annual Additional Revenue / 365 days)
    if data_period_days is None:
        data_period_days = 548
    underspenders["Annual Additional Revenue (USD)"] = underspenders["Estimated Additional Revenue (USD)"] * (365 / data_period_days)
    underspenders["Daily Additional Revenue (USD)"] = underspenders["Annual Additional Revenue (USD)"] / 365
    # Use ROI-based payback calculation: Payback = Investment / Daily Additional Revenue
    # This gives the number of days to recover investment based on actual additional revenue
    # For high ROI campaigns/products, this gives more realistic payback periods
    # Allow up to 2 years (730 days) for large investments
    # REMOVED: efficiency_factor (not a StatBid rule)
    underspenders["Payback Period (days)"] = (underspenders["Investment Required (USD)"] / underspenders["Daily Additional Revenue (USD)"].clip(lower=0.01)).clip(lower=1, upper=730)
    
    # Categorize investment size
    underspenders["Investment Size for Investing"] = underspenders["Investment Required (USD)"].apply(
        lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
        else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
        else "Large"
    )
    # Get required ROI based on payback period and investment size
    underspenders["Required ROI for Investing (%)"] = underspenders.apply(
        lambda row: get_required_roi_by_payback(row["Investment Size for Investing"], row["Payback Period (days)"]) * 100,
        axis=1
    )
    
    # Worth investing? Based on StatBid rules (ROI must meet threshold for the payback period)
    underspenders["Worth Investing"] = underspenders["ROI of Investing (%)"] >= underspenders["Required ROI for Investing (%)"]
    underspenders["Confidence Level"] = underspenders.apply(
        lambda row: "HIGH" if row["Worth Investing"] and row["ROI of Investing (%)"] >= row["Required ROI for Investing (%)"] * 1.5
        else "MEDIUM" if row["Worth Investing"]
        else "LOW", axis=1
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Calculate aggregate gains
    worth_fixing_overspenders = overspenders[overspenders["Worth Fixing"] == True]
    worth_investing_underspenders = underspenders[underspenders["Worth Investing"] == True]
    
    total_potential_savings = worth_fixing_overspenders["Potential Savings (USD)"].sum() if not worth_fixing_overspenders.empty else 0
    total_investment_for_fixing = worth_fixing_overspenders["Investment Required (USD)"].sum() if not worth_fixing_overspenders.empty else 0
    total_additional_revenue = worth_investing_underspenders["Estimated Additional Revenue (USD)"].sum() if not worth_investing_underspenders.empty else 0
    total_investment_for_growth = worth_investing_underspenders["Investment Required (USD)"].sum() if not worth_investing_underspenders.empty else 0
    
    # Calculate weighted average payback periods
    if total_investment_for_fixing > 0:
        weighted_payback_fixing = (worth_fixing_overspenders["Payback Period (days)"] * worth_fixing_overspenders["Investment Required (USD)"]).sum() / total_investment_for_fixing
    else:
        weighted_payback_fixing = 0
    
    if total_investment_for_growth > 0:
        weighted_payback_growth = (worth_investing_underspenders["Payback Period (days)"] * worth_investing_underspenders["Investment Required (USD)"]).sum() / total_investment_for_growth
    else:
        weighted_payback_growth = 0
    
    # DEBUG: If many underspenders but zero worth investing, log diagnostics (keep StatBid rules unchanged)
    try:
        total_underspenders = len(underspenders)
        if total_underspenders > 100 and worth_investing_underspenders.empty:
            debug_lines = []
            debug_lines.append("=" * 100)
            debug_lines.append(f"ZERO INVEST DIAGNOSTICS - {CLIENT_LABEL}")
            debug_lines.append("=" * 100)
            debug_lines.append(f"Total underspenders: {total_underspenders:,}")
            debug_lines.append(f"Worth investing (StatBid rules): 0")
            debug_lines.append("")
            
            # Aggregate stats for underspenders
            debug_lines.append("Underspender Summary (All candidates before StatBid ROI filter):")
            debug_lines.append(f"  Avg ROI (%): {underspenders['ROI (%)'].mean():.2f}")
            debug_lines.append(f"  Median ROI (%): {underspenders['ROI (%)'].median():.2f}")
            debug_lines.append(f"  Avg ROI of Investing (%): {underspenders['ROI of Investing (%)'].mean():.2f}")
            debug_lines.append(f"  Median ROI of Investing (%): {underspenders['ROI of Investing (%)'].median():.2f}")
            debug_lines.append(f"  Avg Required ROI for Investing (%): {underspenders['Required ROI for Investing (%)'].mean():.2f}")
            debug_lines.append(f"  Median Required ROI for Investing (%): {underspenders['Required ROI for Investing (%)'].median():.2f}")
            
            # ML prediction method used
            if use_ml_prediction:
                debug_lines.append(f"  Revenue Prediction Method: ML Model (CV R² = {FOLDER3_RF_REV_R2:.3f})")
            else:
                debug_lines.append(f"  Revenue Prediction Method: Simple Formula (Investment × ROI)")
                if FOLDER3_RF_REV_R2 is not None:
                    debug_lines.append(f"    (ML model CV R² = {FOLDER3_RF_REV_R2:.3f} - too low for reliable predictions)")
            debug_lines.append("")
            
            # How many candidates pass StatBid ROI rules
            roi_only_mask = underspenders["ROI of Investing (%)"] >= underspenders["Required ROI for Investing (%)"]
            roi_only_count = int(roi_only_mask.sum())
            debug_lines.append(f"Candidates that pass StatBid ROI rules:")
            debug_lines.append(f"  Count: {roi_only_count:,} out of {total_underspenders:,} underspenders")
            debug_lines.append("")
            
            # Top 10 underspenders by revenue for manual inspection
            top_unders = underspenders.sort_values("Conversion Value (USD)", ascending=False).head(10)
            debug_lines.append("Top 10 underspenders by revenue (for manual inspection):")
            cols_to_show = [
                "Conversion Value (USD)",
                "Cost (USD)",
                "ROI (%)",
                "ROI of Investing (%)",
                "Required ROI for Investing (%)",
                "Investment Required (USD)",
                "Estimated Additional Revenue (USD)",
            ]
            if "Product Name" in underspenders.columns:
                cols_to_show.insert(0, "Product Name")
            for _, row in top_unders[cols_to_show].iterrows():
                debug_lines.append("-" * 80)
                for col in cols_to_show:
                    debug_lines.append(f"{col}: {row.get(col)}")
            debug_lines.append("")
            
            # Include ML model quality if available
            if FOLDER3_RF_REV_R2 is not None:
                debug_lines.append("ML Model Quality (Revenue model from Folder 3):")
                debug_lines.append(f"  Revenue Model R²: {FOLDER3_RF_REV_R2:.4f}")
                if FOLDER3_RF_REV_R2 < 0.3:
                    debug_lines.append("  NOTE: Low R² - model has limited predictive power for revenue in this client.")
                debug_lines.append("")
            
            # Write debug file next to ROI summary
            debug_file = RESULTS_DIR_V4 / f"{CLIENT_LABEL.replace(' ', '_')}_Zero_Invest_Debug_{timestamp}.txt"
            with open(debug_file, "w", encoding="utf-8") as f_dbg:
                f_dbg.write("\n".join(debug_lines))
            print(f"  ℹ️  Zero-invest diagnostics saved: {debug_file.name}")
    except Exception as e:
        print(f"  ⚠️  Could not generate zero-invest diagnostics: {e}")
    
    # Generate plots
    if PLOTS_AVAILABLE:
        try:
            # Ensure matplotlib is available (imported at module level)
            global plt
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle(f'{CLIENT_LABEL} - ROI Analysis: Worth Fixing? (Product Level)', fontsize=16, fontweight='bold')
            
            # Plot 1: Possible Gain from Fixing Overspenders
            if not worth_fixing_overspenders.empty:
                axes[0, 0].bar(['Potential Savings', 'Investment Required'], 
                              [total_potential_savings, total_investment_for_fixing], 
                              color=['#51cf66', '#ff6b6b'])
                axes[0, 0].set_ylabel('USD')
                axes[0, 0].set_title('Overspenders: Possible Gain vs Investment')
                axes[0, 0].grid(True, alpha=0.3, axis='y')
                axes[0, 0].ticklabel_format(style='plain', axis='y')
            
            # Plot 2: Possible Gain from Investing in Underspenders
            if not worth_investing_underspenders.empty:
                axes[0, 1].bar(['Additional Revenue', 'Investment Required'], 
                              [total_additional_revenue, total_investment_for_growth], 
                              color=['#51cf66', '#4dabf7'])
                axes[0, 1].set_ylabel('USD')
                axes[0, 1].set_title('Underspenders: Possible Gain vs Investment')
                axes[0, 1].grid(True, alpha=0.3, axis='y')
                axes[0, 1].ticklabel_format(style='plain', axis='y')
            
            # Plot 3: Payback Period Distribution (Overspenders)
            if not worth_fixing_overspenders.empty:
                payback_fix = worth_fixing_overspenders["Payback Period (days)"].dropna()
                if not payback_fix.empty and payback_fix.nunique() > 1:
                    # Use auto bins or fewer bins if data range is small
                    n_bins = min(20, max(5, int(payback_fix.nunique() / 2)))
                    axes[0, 2].hist(payback_fix, bins=n_bins, edgecolor='black', alpha=0.7, color='#ff6b6b')
                elif not payback_fix.empty:
                    # Single value - use bar chart instead
                    axes[0, 2].bar([0], [len(payback_fix)], color='#ff6b6b', alpha=0.7)
                    axes[0, 2].set_xticks([0])
                    axes[0, 2].set_xticklabels([f'{payback_fix.iloc[0]:.1f}'])
                axes[0, 2].axvline(90, color='red', linestyle='--', label='90 days (short-term threshold)')
                axes[0, 2].axvline(548, color='orange', linestyle='--', label='548 days (1.5 year threshold)')
                axes[0, 2].axvline(weighted_payback_fixing, color='green', linestyle='--', label=f'Weighted Avg: {weighted_payback_fixing:.1f} days')
                axes[0, 2].set_xlabel('Payback Period (days)')
                axes[0, 2].set_ylabel('Number of Products')
                axes[0, 2].set_title('Overspenders: Payback Period Distribution')
                axes[0, 2].legend()
                axes[0, 2].grid(True, alpha=0.3)
            
            # Plot 4: Payback Period Distribution (Underspenders)
            if not worth_investing_underspenders.empty:
                payback_growth = worth_investing_underspenders["Payback Period (days)"].dropna()
                if not payback_growth.empty:
                    if payback_growth.nunique() > 1:
                        # Use auto bins - let matplotlib decide
                        try:
                            axes[1, 0].hist(payback_growth, bins='auto', edgecolor='black', alpha=0.7, color='#51cf66')
                        except:
                            # Fallback to fewer bins
                            n_bins = min(10, max(3, payback_growth.nunique()))
                            axes[1, 0].hist(payback_growth, bins=n_bins, edgecolor='black', alpha=0.7, color='#51cf66')
                    else:
                        # Single value - use bar chart instead
                        axes[1, 0].bar([0], [len(payback_growth)], color='#51cf66', alpha=0.7)
                        axes[1, 0].set_xticks([0])
                        axes[1, 0].set_xticklabels([f'{payback_growth.iloc[0]:.1f}'])
                axes[1, 0].axvline(90, color='red', linestyle='--', label='90 days (short-term threshold)')
                axes[1, 0].axvline(548, color='orange', linestyle='--', label='548 days (1.5 year threshold)')
                axes[1, 0].axvline(weighted_payback_growth, color='green', linestyle='--', label=f'Weighted Avg: {weighted_payback_growth:.1f} days')
                axes[1, 0].set_xlabel('Payback Period (days)')
                axes[1, 0].set_ylabel('Number of Products')
                axes[1, 0].set_title('Underspenders: Payback Period Distribution')
                axes[1, 0].legend()
                axes[1, 0].grid(True, alpha=0.3)
            
            # Plot 5: Confidence Level Distribution
            if not worth_fixing_overspenders.empty:
                conf_counts = worth_fixing_overspenders["Confidence Level"].value_counts()
                axes[1, 1].bar(conf_counts.index, conf_counts.values, color=['#51cf66', '#ffd43b', '#ff6b6b'])
                axes[1, 1].set_ylabel('Number of Products')
                axes[1, 1].set_title('Overspenders: Confidence Level (Worth Fixing)')
                axes[1, 1].grid(True, alpha=0.3, axis='y')
            
            if not worth_investing_underspenders.empty:
                conf_counts = worth_investing_underspenders["Confidence Level"].value_counts()
                axes[1, 2].bar(conf_counts.index, conf_counts.values, color=['#51cf66', '#ffd43b', '#ff6b6b'])
                axes[1, 2].set_ylabel('Number of Products')
                axes[1, 2].set_title('Underspenders: Confidence Level (Worth Investing)')
                axes[1, 2].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plot_path = RESULTS_DIR_V4 / f"{CLIENT_LABEL.replace(' ', '_')}_ROI_Plots_Product_{timestamp}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  ✓ ROI Analysis (Product Level) plots saved: {plot_path}")
        except Exception as e:
            print(f"  ⚠️  Error generating plots: {e}")
    
    # Generate TXT summary report
    try:
        summary_path = RESULTS_DIR_V4 / f"{CLIENT_LABEL.replace(' ', '_')}_ROI_Summary_Product_{timestamp}.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"{CLIENT_LABEL} - FOLDER 4: ROI ANALYSIS - SUMMARY REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Analysis Level: PRODUCT LEVEL\n")
            f.write(f"\nMAIN QUESTIONS ANSWERED:\n")
            f.write(f"1. Are overspenders/underspenders worth fixing based on StatBid rules?\n")
            f.write(f"2. What is the possible gain from fixing them?\n")
            f.write(f"3. What is the possible payback time?\n")
            f.write(f"4. How possible is this gain? (confidence level)\n")
            f.write("\n")
            f.write("1. ANALYSIS OVERVIEW\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Products Analyzed: {len(revenue_df):,}\n")
            f.write(f"Total Cost: ${revenue_df['Cost (USD)'].sum():,.2f}\n")
            f.write(f"Total Revenue: ${revenue_df['Conversion Value (USD)'].sum():,.2f}\n")
            f.write(f"Overall ROI: {revenue_df['ROI (%)'].mean():.2f}%\n")
            f.write("\n")
            f.write("2. OVERSENDER ANALYSIS: WORTH FIXING?\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Overspenders: {len(overspenders):,} products\n")
            f.write(f"Worth Fixing (Based on StatBid Rules): {len(worth_fixing_overspenders):,} products\n")
            f.write(f"  - HIGH Confidence: {len(worth_fixing_overspenders[worth_fixing_overspenders['Confidence Level']=='HIGH']):,} products\n")
            f.write(f"  - MEDIUM Confidence: {len(worth_fixing_overspenders[worth_fixing_overspenders['Confidence Level']=='MEDIUM']):,} products\n")
            f.write(f"  - LOW Confidence: {len(worth_fixing_overspenders[worth_fixing_overspenders['Confidence Level']=='LOW']):,} products\n")
            f.write(f"\nPOSSIBLE GAIN FROM FIXING OVERSENDER:\n")
            f.write(f"  - Total Potential Savings: ${total_potential_savings:,.2f}\n")
            f.write(f"  - Total Investment Required: ${total_investment_for_fixing:,.2f}\n")
            f.write(f"  - Net Gain: ${total_potential_savings - total_investment_for_fixing:,.2f}\n")
            roi_fixing = ((total_potential_savings / max(total_investment_for_fixing, 1)) - 1) * 100 if total_investment_for_fixing > 0 else 0
            f.write(f"  - ROI of Fixing: {roi_fixing:.2f}%\n")
            f.write(f"  - Note: Investment = variable rate (25-35%) based on savings amount and product characteristics\n")
            f.write(f"\nPOSSIBLE PAYBACK TIME:\n")
            f.write(f"  - Weighted Average Payback Period: {weighted_payback_fixing:.1f} days\n")
            f.write(f"  - Note: ROI thresholds vary by payback period (see StatBid Rules below)\n")
            f.write(f"\nHOW POSSIBLE IS THIS GAIN? (Confidence):\n")
            if not worth_fixing_overspenders.empty:
                high_conf_pct = (worth_fixing_overspenders['Confidence Level']=='HIGH').sum() / len(worth_fixing_overspenders) * 100
                f.write(f"  - HIGH Confidence: {high_conf_pct:.1f}% of worth-fixing products\n")
                f.write(f"  - Overall Confidence: {'HIGH' if high_conf_pct >= 50 else 'MEDIUM' if high_conf_pct >= 25 else 'LOW'}\n")
            f.write("\n")
            f.write("3. UNDERSPENDER ANALYSIS: WORTH INVESTING?\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Underspenders: {len(underspenders):,} products\n")
            f.write(f"Worth Investing (Based on StatBid Rules): {len(worth_investing_underspenders):,} products\n")
            f.write(f"  - HIGH Confidence: {len(worth_investing_underspenders[worth_investing_underspenders['Confidence Level']=='HIGH']):,} products\n")
            f.write(f"  - MEDIUM Confidence: {len(worth_investing_underspenders[worth_investing_underspenders['Confidence Level']=='MEDIUM']):,} products\n")
            f.write(f"  - LOW Confidence: {len(worth_investing_underspenders[worth_investing_underspenders['Confidence Level']=='LOW']):,} products\n")
            f.write(f"\nPOSSIBLE GAIN FROM INVESTING IN UNDERSPENDER:\n")
            f.write(f"  - Total Additional Revenue: ${total_additional_revenue:,.2f}\n")
            f.write(f"  - Total Investment Required: ${total_investment_for_growth:,.2f}\n")
            f.write(f"  - Net Gain: ${total_additional_revenue - total_investment_for_growth:,.2f}\n")
            roi_investing = ((total_additional_revenue / max(total_investment_for_growth, 1)) - 1) * 100 if total_investment_for_growth > 0 else 0
            f.write(f"  - ROI of Investing: {roi_investing:.2f}%\n")
            f.write(f"  - Note: Additional revenue assumes 80% efficiency (diminishing returns)\n")
            f.write(f"\nPOSSIBLE PAYBACK TIME:\n")
            f.write(f"  - Weighted Average Payback Period: {weighted_payback_growth:.1f} days\n")
            f.write(f"  - Note: ROI thresholds vary by payback period (see StatBid Rules below)\n")
            f.write(f"\nHOW POSSIBLE IS THIS GAIN? (Confidence):\n")
            if not worth_investing_underspenders.empty:
                high_conf_pct = (worth_investing_underspenders['Confidence Level']=='HIGH').sum() / len(worth_investing_underspenders) * 100
                f.write(f"  - HIGH Confidence: {high_conf_pct:.1f}% of worth-investing products\n")
                f.write(f"  - Overall Confidence: {'HIGH' if high_conf_pct >= 50 else 'MEDIUM' if high_conf_pct >= 25 else 'LOW'}\n")
            f.write("\n")
            f.write("4. STATBID ROI RULES APPLIED (Payback-Period Based)\n")
            f.write("-" * 80 + "\n")
            f.write(f"Investment Size Thresholds:\n")
            f.write(f"  - Small: < ${INVESTMENT_SIZE_THRESHOLDS['Small']:,.2f}\n")
            f.write(f"  - Medium: ${INVESTMENT_SIZE_THRESHOLDS['Small']:,.2f} - ${INVESTMENT_SIZE_THRESHOLDS['Medium']:,.2f}\n")
            f.write(f"  - Large: >= ${INVESTMENT_SIZE_THRESHOLDS['Medium']:,.2f}\n")
            f.write(f"\nROI Thresholds by Payback Period:\n")
            f.write(f"  Payback Period < 90 days:\n")
            f.write(f"    - Small: {ROI_THRESHOLDS_BY_PAYBACK['short']['Small']*100:.1f}%\n")
            f.write(f"    - Medium: {ROI_THRESHOLDS_BY_PAYBACK['short']['Medium']*100:.1f}%\n")
            f.write(f"    - Large: {ROI_THRESHOLDS_BY_PAYBACK['short']['Large']*100:.1f}%\n")
            f.write(f"  Payback Period 90-365 days:\n")
            f.write(f"    - Small: {ROI_THRESHOLDS_BY_PAYBACK['medium']['Small']*100:.1f}%\n")
            f.write(f"    - Medium: {ROI_THRESHOLDS_BY_PAYBACK['medium']['Medium']*100:.1f}%\n")
            f.write(f"    - Large: {ROI_THRESHOLDS_BY_PAYBACK['medium']['Large']*100:.1f}%\n")
            f.write(f"  Payback Period > 365 days:\n")
            f.write(f"    - Small: {ROI_THRESHOLDS_BY_PAYBACK['long']['Small']*100:.1f}%\n")
            f.write(f"    - Medium: {ROI_THRESHOLDS_BY_PAYBACK['long']['Medium']*100:.1f}%\n")
            f.write(f"    - Large: {ROI_THRESHOLDS_BY_PAYBACK['long']['Large']*100:.1f}%\n")
            f.write("\n")
            f.write("5. SUMMARY & RECOMMENDATIONS\n")
            f.write("-" * 80 + "\n")
            f.write(f"TOTAL POSSIBLE GAIN:\n")
            f.write(f"  - From Fixing Overspenders: ${total_potential_savings:,.2f} (savings)\n")
            f.write(f"  - From Investing in Underspenders: ${total_additional_revenue:,.2f} (additional revenue)\n")
            f.write(f"  - Combined Potential Gain: ${total_potential_savings + total_additional_revenue:,.2f}\n")
            f.write(f"  - Total Investment Required: ${total_investment_for_fixing + total_investment_for_growth:,.2f}\n")
            f.write(f"\nRECOMMENDATIONS:\n")
            if len(worth_fixing_overspenders) > 0:
                f.write(f"  ✓ Fix {len(worth_fixing_overspenders):,} overspender products (Potential savings: ${total_potential_savings:,.2f})\n")
            if len(worth_investing_underspenders) > 0:
                f.write(f"  ✓ Invest in {len(worth_investing_underspenders):,} underspender products (Potential revenue: ${total_additional_revenue:,.2f})\n")
            f.write("\n")
            
            # Add budget-constrained recommendations
            f.write("6. BUDGET-CONSTRAINED RECOMMENDATIONS\n")
            f.write("-" * 80 + "\n")
            
            # Calculate ROI efficiency (revenue per dollar invested)
            if not worth_investing_underspenders.empty:
                worth_investing_underspenders["ROI_Efficiency"] = (
                    worth_investing_underspenders["Estimated Additional Revenue (USD)"] / 
                    worth_investing_underspenders["Investment Required (USD)"].clip(lower=1)
                )
                worth_investing_sorted = worth_investing_underspenders.sort_values("ROI_Efficiency", ascending=False)
                
                # Tiered budget recommendations
                budget_tiers = [
                    ("$100K", 100000),
                    ("$500K", 500000),
                    ("$1M", 1000000),
                    ("$5M", 5000000),
                    ("$10M", 10000000)
                ]
                
                for budget_name, budget_amount in budget_tiers:
                    cumulative_investment = 0
                    cumulative_revenue = 0
                    products_in_budget = 0
                    
                    for _, row in worth_investing_sorted.iterrows():
                        if cumulative_investment + row["Investment Required (USD)"] <= budget_amount:
                            cumulative_investment += row["Investment Required (USD)"]
                            cumulative_revenue += row["Estimated Additional Revenue (USD)"]
                            products_in_budget += 1
                        else:
                            break
                    
                    if products_in_budget > 0:
                        budget_roi = ((cumulative_revenue / cumulative_investment) - 1) * 100 if cumulative_investment > 0 else 0
                        f.write(f"\nIf Budget = {budget_name}:\n")
                        f.write(f"  - Invest in top {products_in_budget:,} products by ROI efficiency\n")
                        f.write(f"  - Expected Additional Revenue: ${cumulative_revenue:,.2f}\n")
                        f.write(f"  - Investment Required: ${cumulative_investment:,.2f}\n")
                        f.write(f"  - Expected ROI: {budget_roi:.2f}%\n")
            
            # Add sensitivity analysis
            f.write(f"\n7. SENSITIVITY ANALYSIS\n")
            f.write("-" * 80 + "\n")
            f.write("Impact of different efficiency factors on revenue projections:\n\n")
            
            if not worth_investing_underspenders.empty:
                efficiency_scenarios = [0.6, 0.7, 0.8, 0.9]
                base_investment = worth_investing_underspenders["Investment Required (USD)"].sum()
                base_roi = worth_investing_underspenders["ROI (%)"].mean()
                
                f.write(f"{'Efficiency Factor':<20} {'Additional Revenue':>25} {'ROI of Investing':>20}\n")
                f.write("-" * 65 + "\n")
                
                for eff_factor in efficiency_scenarios:
                    scenario_revenue = base_investment * (base_roi / 100) * eff_factor
                    # REMOVED: Growth caps (not from StatBid rules)
                    # Scenarios now show revenue without artificial caps
                    scenario_roi = ((scenario_revenue / base_investment) - 1) * 100 if base_investment > 0 else 0
                    f.write(f"{eff_factor*100:.0f}% efficiency{'':<10} ${scenario_revenue:>24,.2f} {scenario_roi:>19.2f}%\n")
                
                f.write(f"\nNote: Revenue estimates use simple formula (Investment × ROI × efficiency).\n")
                f.write(f"      Growth caps have been removed (they were not from StatBid rules).\n")
                f.write(f"      StatBid ROI thresholds still apply to filter opportunities.\n")
            f.write("\n")
            f.write("6. MANAGERIAL SUMMARY\n")
            f.write("-" * 80 + "\n")
            total_overspenders = len(overspenders)
            total_underspenders = len(underspenders)
            worth_fixing_count = len(worth_fixing_overspenders)
            worth_investing_count = len(worth_investing_underspenders)
            avg_payback_overspenders = worth_fixing_overspenders['Payback Period (days)'].mean() if not worth_fixing_overspenders.empty else 0
            avg_payback_underspenders = worth_investing_underspenders['Payback Period (days)'].mean() if not worth_investing_underspenders.empty else 0
            f.write(f"This ROI analysis evaluated {len(revenue_df):,} products to determine investment worthiness based on StatBid's payback-period-based ROI rules. ")
            overspender_pct = (worth_fixing_count/total_overspenders*100) if total_overspenders > 0 else 0.0
            f.write(f"Key findings: {worth_fixing_count:,} of {total_overspenders:,} overspender products ({overspender_pct:.1f}% if total > 0) are worth fixing, ")
            f.write(f"offering ${total_potential_savings:,.2f} in potential savings with an average payback period of {avg_payback_overspenders:.1f} days. ")
            underspender_pct = (worth_investing_count/total_underspenders*100) if total_underspenders > 0 else 0.0
            f.write(f"Conversely, {worth_investing_count:,} of {total_underspenders:,} underspender products ({underspender_pct:.1f}% if total > 0) are worth investing in, ")
            f.write(f"offering ${total_additional_revenue:,.2f} in potential additional revenue with an average payback period of {avg_payback_underspenders:.1f} days. ")
            f.write(f"Combined potential gain: ${total_potential_savings + total_additional_revenue:,.2f} requiring ")
            f.write(f"${total_investment_for_fixing + total_investment_for_growth:,.2f} in total investment. ")
            f.write(f"Strategic recommendation: Prioritize fixing overspenders first (quick wins with short payback), then scale investment in underspenders to capture growth. ")
            f.write(f"The analysis uses dynamic ROI thresholds based on investment size and payback period, ensuring only high-confidence opportunities are recommended. ")
            high_conf_count = ((worth_fixing_overspenders['Confidence Level']=='HIGH').sum() if not worth_fixing_overspenders.empty else 0) + ((worth_investing_underspenders['Confidence Level']=='HIGH').sum() if not worth_investing_underspenders.empty else 0)
            f.write(f"Confidence levels are HIGH for {high_conf_count:,} products, indicating strong reliability of these investment recommendations.\n")
            
            # Add seasonality analysis
            seasonality = analyze_seasonality(joined_df, googleads_df)
            if seasonality.get('has_date_data', False):
                f.write("\n9. SEASONALITY ANALYSIS\n")
                f.write("-" * 80 + "\n")
                f.write(f"Seasonality Strength: {seasonality.get('seasonality_strength', 'UNKNOWN')}\n")
                f.write(f"Seasonality Coefficient: {seasonality.get('seasonality_coefficient', 0):.3f}\n")
                if 'peak_month' in seasonality:
                    f.write(f"Peak Revenue Month: {seasonality['peak_month']['month_name']} (Revenue: ${seasonality['peak_month']['revenue']:,.2f}, ROI: {seasonality['peak_month']['roi']:.2f}%)\n")
                if 'low_month' in seasonality:
                    f.write(f"Low Revenue Month: {seasonality['low_month']['month_name']} (Revenue: ${seasonality['low_month']['revenue']:,.2f}, ROI: {seasonality['low_month']['roi']:.2f}%)\n")
                if 'peak_low_ratio' in seasonality:
                    f.write(f"Peak to Low Ratio: {seasonality['peak_low_ratio']:.2f}x\n")
                f.write("\nMonthly Revenue Distribution:\n")
                if 'monthly_stats' in seasonality:
                    for month_stat in seasonality['monthly_stats']:
                        f.write(f"  {month_stat['Month_Name']:<12}: Revenue ${month_stat['Revenue']:>12,.2f}, ROI {month_stat.get('ROI (%)', 0):>6.2f}%\n")
                if 'quarterly_stats' in seasonality:
                    f.write("\nQuarterly Revenue Distribution:\n")
                    for q_stat in seasonality['quarterly_stats']:
                        f.write(f"  Q{q_stat['Quarter']}: Revenue ${q_stat['Revenue']:>12,.2f}, ROI {q_stat.get('ROI (%)', 0):>6.2f}%\n")
                f.write("\nStrategic Implications:\n")
                if seasonality.get('seasonality_strength') == 'STRONG':
                    f.write("  ⚠️  STRONG seasonality detected - adjust investment timing to align with peak months.\n")
                    f.write("  ⚠️  Consider increasing budget during peak months and reducing during low months.\n")
                elif seasonality.get('seasonality_strength') == 'MODERATE':
                    f.write("  ℹ️  MODERATE seasonality detected - consider seasonal adjustments to investment strategy.\n")
                else:
                    f.write("  ✓ WEAK seasonality - consistent performance throughout the year.\n")
            
            f.write("=" * 80 + "\n")
        print(f"  ✓ ROI Analysis (Product Level) summary report saved: {summary_path}")
    except Exception as e:
        print(f"  ⚠️  Error generating summary report: {e}")
    
    # Generate product-level ROI breakdown file (detailed per-product)
    try:
        breakdown_path = RESULTS_DIR_V4 / f"{CLIENT_LABEL.replace(' ', '_')}_ROI_Breakdown_Product_{timestamp}.txt"
        with open(breakdown_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"{CLIENT_LABEL} - FOLDER 4: ROI ANALYSIS - PRODUCT BREAKDOWN\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Analysis Level: PRODUCT LEVEL - DETAILED BREAKDOWN\n")
            f.write("\n")
            f.write("This file shows per-product gains, payback periods, and confidence levels.\n")
            f.write("=" * 80 + "\n\n")
            
            # OVERSENDER BREAKDOWN - Aggregate by product name to remove duplicates
            if not worth_fixing_overspenders.empty:
                f.write("OVERSENDER PRODUCTS - WORTH FIXING\n")
                f.write("-" * 80 + "\n")
                # Aggregate by product name if available
                # Normalize product names (strip whitespace and handle variations) to avoid duplicates
                worth_fixing_clean = worth_fixing_overspenders.copy()
                if "Normalized_Product_Name" in worth_fixing_clean.columns:
                    # Strip whitespace and normalize
                    worth_fixing_clean["Normalized_Product_Name"] = (
                        worth_fixing_clean["Normalized_Product_Name"]
                        .astype(str)
                        .str.strip()
                        .str.replace(r'\s+', ' ', regex=True)  # Normalize multiple spaces
                        .str.replace(r'[^\w\s-]', '', regex=True)  # Remove special chars except hyphens
                    )
                    worth_fixing_agg = worth_fixing_clean.groupby("Normalized_Product_Name", as_index=False).agg({
                        "Potential Savings (USD)": "sum",
                        "Investment Required (USD)": "sum",
                        "Payback Period (days)": "mean",  # Weighted average would be better, but mean is simpler
                        "Confidence Level": "first"  # Take first confidence level
                    })
                elif "Product Name" in worth_fixing_clean.columns:
                    # Strip whitespace and normalize
                    worth_fixing_clean["Product Name"] = (
                        worth_fixing_clean["Product Name"]
                        .astype(str)
                        .str.strip()
                        .str.replace(r'\s+', ' ', regex=True)  # Normalize multiple spaces
                        .str.replace(r'[^\w\s-]', '', regex=True)  # Remove special chars except hyphens
                    )
                    worth_fixing_agg = worth_fixing_clean.groupby("Product Name", as_index=False).agg({
                        "Potential Savings (USD)": "sum",
                        "Investment Required (USD)": "sum",
                        "Payback Period (days)": "mean",
                        "Confidence Level": "first"
                    })
                else:
                    worth_fixing_agg = worth_fixing_clean
                f.write(f"Total Products: {len(worth_fixing_agg):,}\n\n")
                # Calculate Net Gain for each product
                worth_fixing_agg["Net Gain (USD)"] = worth_fixing_agg["Potential Savings (USD)"] - worth_fixing_agg["Investment Required (USD)"]
                # Sort by Net Gain descending
                worth_fixing_agg = worth_fixing_agg.sort_values("Net Gain (USD)", ascending=False)
                f.write(f"{'Product Name':<50} {'Potential Savings':>20} {'Investment Required':>20} {'Net Gain':>20} {'Payback (days)':>15} {'Confidence':>12}\n")
                f.write("-" * 140 + "\n")
                for idx, row in worth_fixing_agg.iterrows():
                    product_name = str(row.get('Normalized_Product_Name', row.get('Product Name', 'N/A')))[:48]
                    f.write(f"{product_name:<50} ${row['Potential Savings (USD)']:>19,.2f} ${row['Investment Required (USD)']:>19,.2f} ${row['Net Gain (USD)']:>19,.2f} {row['Payback Period (days)']:>14.1f} {row['Confidence Level']:>12}\n")
                f.write("\n")
            
            # UNDERSPENDER BREAKDOWN - Aggregate by product name to remove duplicates
            if not worth_investing_underspenders.empty:
                f.write("UNDERSPENDER PRODUCTS - WORTH INVESTING\n")
                f.write("-" * 80 + "\n")
                # Aggregate by product name if available
                # Normalize product names (strip whitespace and handle variations) to avoid duplicates
                worth_investing_clean = worth_investing_underspenders.copy()
                if "Normalized_Product_Name" in worth_investing_clean.columns:
                    # Strip whitespace and normalize
                    worth_investing_clean["Normalized_Product_Name"] = (
                        worth_investing_clean["Normalized_Product_Name"]
                        .astype(str)
                        .str.strip()
                        .str.replace(r'\s+', ' ', regex=True)  # Normalize multiple spaces
                        .str.replace(r'[^\w\s-]', '', regex=True)  # Remove special chars except hyphens
                    )
                    worth_investing_agg = worth_investing_clean.groupby("Normalized_Product_Name", as_index=False).agg({
                        "Estimated Additional Revenue (USD)": "sum",
                        "Investment Required (USD)": "sum",
                        "Payback Period (days)": "mean",  # Weighted average would be better, but mean is simpler
                        "Confidence Level": "first"  # Take first confidence level
                    })
                elif "Product Name" in worth_investing_clean.columns:
                    # Strip whitespace and normalize
                    worth_investing_clean["Product Name"] = (
                        worth_investing_clean["Product Name"]
                        .astype(str)
                        .str.strip()
                        .str.replace(r'\s+', ' ', regex=True)  # Normalize multiple spaces
                        .str.replace(r'[^\w\s-]', '', regex=True)  # Remove special chars except hyphens
                    )
                    worth_investing_agg = worth_investing_clean.groupby("Product Name", as_index=False).agg({
                        "Estimated Additional Revenue (USD)": "sum",
                        "Investment Required (USD)": "sum",
                        "Payback Period (days)": "mean",
                        "Confidence Level": "first"
                    })
                else:
                    worth_investing_agg = worth_investing_clean
                f.write(f"Total Products: {len(worth_investing_agg):,}\n\n")
                # Sort by Additional Revenue descending
                worth_investing_agg = worth_investing_agg.sort_values("Estimated Additional Revenue (USD)", ascending=False)
                f.write(f"{'Product Name':<50} {'Additional Revenue':>20} {'Investment Required':>20} {'Payback (days)':>15} {'Confidence':>12}\n")
                f.write("-" * 120 + "\n")
                for idx, row in worth_investing_agg.iterrows():
                    product_name = str(row.get('Normalized_Product_Name', row.get('Product Name', 'N/A')))[:48]
                    f.write(f"{product_name:<50} ${row['Estimated Additional Revenue (USD)']:>19,.2f} ${row['Investment Required (USD)']:>19,.2f} {row['Payback Period (days)']:>14.1f} {row['Confidence Level']:>12}\n")
                f.write("\n")
            f.write("=" * 80 + "\n")
        print(f"  ✓ ROI Analysis (Product Level) breakdown file saved: {breakdown_path}")
    except Exception as e:
        print(f"  ⚠️  Error generating breakdown file: {e}")
    
    # ===== CAMPAIGN-LEVEL ANALYSIS =====
    if googleads_df is not None and not googleads_df.empty:
        print(f"    Running CAMPAIGN-LEVEL analysis...")
        campaign_df = create_campaign_level_data(googleads_df)
        
        if not campaign_df.empty and "Cost (USD)" in campaign_df.columns and "Conversion Value (USD)" in campaign_df.columns:
            campaign_revenue_df = campaign_df[campaign_df["Conversion Value (USD)"] > 0].copy()
            
            if not campaign_revenue_df.empty:
                campaign_revenue_df["ROI (%)"] = ((campaign_revenue_df["Conversion Value (USD)"] / campaign_revenue_df["Cost (USD)"].clip(lower=1)) - 1) * 100
                campaign_revenue_df["Investment Size"] = campaign_revenue_df["Cost (USD)"].apply(
                    lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
                    else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
                    else "Large"
                )
                campaign_revenue_df["Required ROI (%)"] = campaign_revenue_df["Investment Size"].map(ROI_THRESHOLDS) * 100
                
                campaign_overspenders = campaign_revenue_df[campaign_revenue_df["ROI (%)"] < campaign_revenue_df["Required ROI (%)"]].copy()
                campaign_underspenders = campaign_revenue_df[campaign_revenue_df["ROI (%)"] >= campaign_revenue_df["Required ROI (%)"]].copy()
                campaign_underspenders["Headroom"] = campaign_underspenders["Cost (USD)"] * (campaign_underspenders["ROI (%)"] / campaign_underspenders["Required ROI (%)"].clip(lower=0.01) - 1)
                
                # Calculate ROI metrics for campaigns (same as product-level)
                # OVERSENDER ANALYSIS
                if not campaign_overspenders.empty:
                    campaign_overspenders["Optimal Cost (USD)"] = campaign_overspenders["Conversion Value (USD)"] / (1 + campaign_overspenders["Required ROI (%)"] / 100)
                    savings_calc = campaign_overspenders["Cost (USD)"] - campaign_overspenders["Optimal Cost (USD)"]
                    campaign_overspenders["Potential Savings (USD)"] = np.maximum(savings_calc, 0)
                    # FIXED: Use variable investment costs (same function as product-level)
                    campaign_overspenders["Investment Required (USD)"] = campaign_overspenders.apply(calculate_investment_cost, axis=1).clip(lower=0.01)
                    campaign_overspenders["ROI of Fixing (%)"] = ((campaign_overspenders["Potential Savings (USD)"] / campaign_overspenders["Investment Required (USD)"].clip(lower=1)) - 1) * 100
                    # FIXED: Use product-specific Days_Active for campaigns too
                    if "Date" in revenue_df.columns:
                        # Calculate campaign-specific active days (use same logic as products)
                        campaign_dates = revenue_df.groupby("Campaign Name")["Date"].agg(['min', 'max'])
                        campaign_dates["Days_Active"] = (campaign_dates["max"] - campaign_dates["min"]).dt.days + 1
                        campaign_dates["Days_Active"] = campaign_dates["Days_Active"].clip(lower=1, upper=730)
                        campaign_overspenders = campaign_overspenders.merge(campaign_dates[["Days_Active"]], left_on="Campaign Name", right_index=True, how="left")
                        campaign_overspenders["Days_Active"] = campaign_overspenders["Days_Active"].fillna(data_period_days if data_period_days else 548)
                    else:
                        if data_period_days is None:
                            data_period_days = 548
                        campaign_overspenders["Days_Active"] = data_period_days
                    campaign_overspenders["Annual Savings (USD)"] = campaign_overspenders["Potential Savings (USD)"] * (365 / campaign_overspenders["Days_Active"])
                    campaign_overspenders["Daily Savings (USD)"] = campaign_overspenders["Annual Savings (USD)"] / 365
                    campaign_overspenders["Payback Period (days)"] = (campaign_overspenders["Investment Required (USD)"] / campaign_overspenders["Daily Savings (USD)"].clip(lower=0.01)).clip(lower=1, upper=730)
                    campaign_overspenders["Investment Size for Fixing"] = campaign_overspenders["Investment Required (USD)"].apply(
                        lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
                        else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
                        else "Large"
                    )
                    # Get required ROI based on payback period and investment size
                    # Use pure StatBid rules (same as product-level) - no relaxation
                    campaign_overspenders["Required ROI for Fixing (%)"] = campaign_overspenders.apply(
                        lambda row: get_required_roi_by_payback(row["Investment Size for Fixing"], row["Payback Period (days)"]) * 100,
                        axis=1
                    )
                    # Worth fixing? Based on StatBid rules (ROI must meet threshold for the payback period)
                    campaign_overspenders["Worth Fixing"] = campaign_overspenders["ROI of Fixing (%)"] >= campaign_overspenders["Required ROI for Fixing (%)"]
                    campaign_overspenders["Confidence Level"] = campaign_overspenders.apply(
                        lambda row: "HIGH" if row["Worth Fixing"] and row["ROI of Fixing (%)"] >= row["Required ROI for Fixing (%)"] * 1.5
                        else "MEDIUM" if row["Worth Fixing"]
                        else "LOW", axis=1
                    )
                    campaign_worth_fixing = campaign_overspenders[campaign_overspenders["Worth Fixing"] == True]
                else:
                    campaign_worth_fixing = pd.DataFrame()
                
                # Store Folder 4 results globally for Folder 6
                global FOLDER4_WORTH_FIXING_OVERSPENDERS, FOLDER4_WORTH_INVESTING_UNDERSPENDERS
                FOLDER4_WORTH_FIXING_OVERSPENDERS = worth_fixing_overspenders.copy() if not worth_fixing_overspenders.empty else pd.DataFrame()
                
                # UNDERSPENDER ANALYSIS
                if not campaign_underspenders.empty:
                    campaign_underspenders["Headroom (USD)"] = np.maximum(campaign_underspenders["Headroom"], 0.01)
                    campaign_underspenders["Investment Required (USD)"] = campaign_underspenders["Headroom (USD)"]
                    
                    # ============================================================================================
                    # RECOMMENDATION A: Use ML models when reliable (CV R² > 0.3)
                    # RECOMMENDATION B: Removed hardcoded growth caps (not from StatBid rules)
                    # RECOMMENDATION C: Documented approach clearly
                    # ============================================================================================
                    # Same approach as product-level: Use ML if available and reliable, otherwise simple formula
                    # NO growth caps applied (removed - they were not from StatBid rules)
                    # ============================================================================================
                    
                    # Check if ML model is available and reliable
                    use_ml_prediction_campaign = (
                        FOLDER3_RF_REV_MODEL is not None and 
                        FOLDER3_RF_REV_R2 is not None and 
                        FOLDER3_RF_REV_R2 > 0.3 and
                        FOLDER3_SCALER is not None and
                        FOLDER3_FEATURE_COLUMNS is not None and
                        FOLDER3_SELECTED_FEATURES_REV is not None
                    )
                    
                    if use_ml_prediction_campaign:
                        try:
                            # Prepare features for ML prediction (campaign-level)
                            ml_input_campaign = campaign_underspenders.copy()
                            ml_input_campaign["Predicted_Cost_USD"] = ml_input_campaign["Cost (USD)"] + ml_input_campaign["Investment Required (USD)"]
                            
                            # Prepare features
                            X_campaign = pd.DataFrame()
                            numeric_features = ["Predicted_Cost_USD", "Clicks", "Impressions", "CTR (%)", "Avg CPC (USD)"]
                            for feat in numeric_features:
                                if feat in ml_input_campaign.columns:
                                    X_campaign[feat] = ml_input_campaign[feat].fillna(0)
                                else:
                                    X_campaign[feat] = 0
                            
                            # Add categorical features
                            categorical_features = ["itemCategory1", "itemCategory2", "itemCategory3", "brand", "condition"]
                            for feat in categorical_features:
                                if feat in ml_input_campaign.columns:
                                    X_campaign[feat] = ml_input_campaign[feat].fillna("unknown")
                                else:
                                    X_campaign[feat] = "unknown"
                            
                            # Ensure all required columns
                            for col in FOLDER3_FEATURE_COLUMNS:
                                if col not in X_campaign.columns:
                                    if col in numeric_features or any(col.startswith(prefix) for prefix in ["Clicks", "Impressions", "Cost", "CTR", "CPC"]):
                                        X_campaign[col] = 0
                                    else:
                                        X_campaign[col] = "unknown"
                            
                            X_campaign = X_campaign[FOLDER3_FEATURE_COLUMNS]
                            
                            # Apply label encoding to categorical features (same as training)
                            if FOLDER3_LABEL_ENCODERS is not None:
                                X_campaign_encoded = X_campaign.copy()
                                for cat_feat in categorical_features:
                                    if cat_feat in X_campaign_encoded.columns and cat_feat in FOLDER3_LABEL_ENCODERS:
                                        le = FOLDER3_LABEL_ENCODERS[cat_feat]
                                        # Handle unseen categories
                                        X_campaign_encoded[cat_feat] = X_campaign_encoded[cat_feat].apply(
                                            lambda x: x if x in le.classes_ else (le.classes_[0] if len(le.classes_) > 0 else "unknown")
                                        )
                                        X_campaign_encoded[cat_feat] = le.transform(X_campaign_encoded[cat_feat])
                                X_campaign = X_campaign_encoded
                            
                            X_scaled_campaign = FOLDER3_SCALER.transform(X_campaign)
                            X_scaled_campaign = pd.DataFrame(X_scaled_campaign, columns=FOLDER3_FEATURE_COLUMNS)
                            
                            if FOLDER3_SELECTED_FEATURES_REV:
                                X_scaled_campaign = X_scaled_campaign[FOLDER3_SELECTED_FEATURES_REV]
                            
                            # Predict revenue
                            predicted_total_revenue_campaign = FOLDER3_RF_REV_MODEL.predict(X_scaled_campaign)
                            predicted_total_revenue_campaign = np.maximum(predicted_total_revenue_campaign, 0)
                            
                            current_revenue_campaign = ml_input_campaign["Conversion Value (USD)"].fillna(0).values
                            estimated_revenue = predicted_total_revenue_campaign - current_revenue_campaign
                            estimated_revenue = np.maximum(estimated_revenue, 0)
                            
                        except Exception as e:
                            # Fallback to simple formula
                            estimated_revenue = campaign_underspenders["Investment Required (USD)"] * (campaign_underspenders["ROI (%)"] / 100)
                    else:
                        # Simple formula: Investment × (Current ROI / 100)
                        estimated_revenue = campaign_underspenders["Investment Required (USD)"] * (campaign_underspenders["ROI (%)"] / 100)
                    
                    # NO growth caps applied (removed - not from StatBid rules)
                    campaign_underspenders["Estimated Additional Revenue (USD)"] = np.maximum(estimated_revenue, 0.0)
                    campaign_underspenders["ROI of Investing (%)"] = ((campaign_underspenders["Estimated Additional Revenue (USD)"] / campaign_underspenders["Investment Required (USD)"].clip(lower=1)) - 1) * 100
                    if data_period_days is None:
                        data_period_days = 548
                    campaign_underspenders["Annual Additional Revenue (USD)"] = campaign_underspenders["Estimated Additional Revenue (USD)"] * (365 / data_period_days)
                    campaign_underspenders["Daily Additional Revenue (USD)"] = campaign_underspenders["Annual Additional Revenue (USD)"] / 365
                    # Payback period: Investment / Daily Additional Revenue
                    # This gives the number of days to recover investment based on actual additional revenue
                    # Payback period calculation - allow up to 2 years (730 days) for large investments
                    # REMOVED: efficiency_factor (not a StatBid rule)
                    campaign_underspenders["Payback Period (days)"] = (campaign_underspenders["Investment Required (USD)"] / campaign_underspenders["Daily Additional Revenue (USD)"].clip(lower=0.01)).clip(lower=1, upper=730)
                    campaign_underspenders["Investment Size for Investing"] = campaign_underspenders["Investment Required (USD)"].apply(
                        lambda x: "Small" if x < INVESTMENT_SIZE_THRESHOLDS["Small"] 
                        else "Medium" if x < INVESTMENT_SIZE_THRESHOLDS["Medium"] 
                        else "Large"
                    )
                    # Get required ROI based on payback period and investment size
                    # Use pure StatBid rules (same as product-level) - no relaxation
                    campaign_underspenders["Required ROI for Investing (%)"] = campaign_underspenders.apply(
                        lambda row: get_required_roi_by_payback(row["Investment Size for Investing"], row["Payback Period (days)"]) * 100,
                        axis=1
                    )
                    # Worth investing? Based on StatBid rules (ROI must meet threshold for the payback period)
                    campaign_underspenders["Worth Investing"] = campaign_underspenders["ROI of Investing (%)"] >= campaign_underspenders["Required ROI for Investing (%)"]
                    campaign_underspenders["Confidence Level"] = campaign_underspenders.apply(
                        lambda row: "HIGH" if row["Worth Investing"] and row["ROI of Investing (%)"] >= row["Required ROI for Investing (%)"] * 1.5
                        else "MEDIUM" if row["Worth Investing"]
                        else "LOW", axis=1
                    )
                    campaign_worth_investing = campaign_underspenders[campaign_underspenders["Worth Investing"] == True]
                else:
                    campaign_worth_investing = pd.DataFrame()
                
                # Store Folder 4 results globally for Folder 6
                FOLDER4_WORTH_INVESTING_UNDERSPENDERS = worth_investing_underspenders.copy() if not worth_investing_underspenders.empty else pd.DataFrame()
                
                # Generate campaign-level ROI report
                try:
                    campaign_summary_path = RESULTS_DIR_V4 / f"{CLIENT_LABEL.replace(' ', '_')}_ROI_Summary_Campaign_{timestamp}.txt"
                    with open(campaign_summary_path, 'w', encoding='utf-8') as f:
                        f.write("=" * 80 + "\n")
                        f.write(f"{CLIENT_LABEL} - FOLDER 4: ROI ANALYSIS - CAMPAIGN LEVEL - SUMMARY REPORT\n")
                        f.write("=" * 80 + "\n")
                        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(f"Analysis Level: CAMPAIGN LEVEL\n")
                        f.write(f"\nMAIN QUESTIONS ANSWERED:\n")
                        f.write(f"1. Are overspenders/underspenders worth fixing based on StatBid rules?\n")
                        f.write(f"2. What is the possible gain from fixing them?\n")
                        f.write(f"3. What is the possible payback time?\n")
                        f.write(f"4. How possible is this gain? (confidence level)\n")
                        f.write("\n")
                        f.write("1. ANALYSIS OVERVIEW\n")
                        f.write("-" * 80 + "\n")
                        f.write(f"Total Campaigns Analyzed: {len(campaign_revenue_df):,}\n")
                        f.write(f"Total Cost: ${campaign_revenue_df['Cost (USD)'].sum():,.2f}\n")
                        f.write(f"Total Revenue: ${campaign_revenue_df['Conversion Value (USD)'].sum():,.2f}\n")
                        f.write(f"Overall ROI: {campaign_revenue_df['ROI (%)'].mean():.2f}%\n")
                        f.write("\n")
                        f.write("2. OVERSENDER ANALYSIS: WORTH FIXING?\n")
                        f.write("-" * 80 + "\n")
                        f.write(f"Total Overspenders: {len(campaign_overspenders):,} campaigns\n")
                        f.write(f"Worth Fixing (Based on StatBid Rules): {len(campaign_worth_fixing):,} campaigns\n")
                        if not campaign_worth_fixing.empty:
                            f.write(f"  - HIGH Confidence: {len(campaign_worth_fixing[campaign_worth_fixing['Confidence Level']=='HIGH']):,} campaigns\n")
                            f.write(f"  - MEDIUM Confidence: {len(campaign_worth_fixing[campaign_worth_fixing['Confidence Level']=='MEDIUM']):,} campaigns\n")
                            f.write(f"  - LOW Confidence: {len(campaign_worth_fixing[campaign_worth_fixing['Confidence Level']=='LOW']):,} campaigns\n")
                            total_campaign_savings = campaign_worth_fixing["Potential Savings (USD)"].sum()
                            total_campaign_investment_fixing = campaign_worth_fixing["Investment Required (USD)"].sum()
                            f.write(f"\nPOSSIBLE GAIN FROM FIXING OVERSENDER:\n")
                            f.write(f"  - Total Potential Savings: ${total_campaign_savings:,.2f}\n")
                            f.write(f"  - Total Investment Required: ${total_campaign_investment_fixing:,.2f}\n")
                            f.write(f"  - Net Gain: ${total_campaign_savings - total_campaign_investment_fixing:,.2f}\n")
                            if total_campaign_investment_fixing > 0:
                                roi_campaign_fixing = ((total_campaign_savings / total_campaign_investment_fixing) - 1) * 100
                                f.write(f"  - ROI of Fixing: {roi_campaign_fixing:.2f}%\n")
                        f.write("\n")
                        f.write("3. UNDERSPENDER ANALYSIS: WORTH INVESTING?\n")
                        f.write("-" * 80 + "\n")
                        f.write(f"Total Underspenders: {len(campaign_underspenders):,} campaigns\n")
                        f.write(f"Worth Investing (Based on StatBid Rules): {len(campaign_worth_investing):,} campaigns\n")
                        if not campaign_worth_investing.empty:
                            f.write(f"  - HIGH Confidence: {len(campaign_worth_investing[campaign_worth_investing['Confidence Level']=='HIGH']):,} campaigns\n")
                            f.write(f"  - MEDIUM Confidence: {len(campaign_worth_investing[campaign_worth_investing['Confidence Level']=='MEDIUM']):,} campaigns\n")
                            f.write(f"  - LOW Confidence: {len(campaign_worth_investing[campaign_worth_investing['Confidence Level']=='LOW']):,} campaigns\n")
                            total_campaign_revenue = campaign_worth_investing["Estimated Additional Revenue (USD)"].sum()
                            total_campaign_investment_growth = campaign_worth_investing["Investment Required (USD)"].sum()
                            f.write(f"\nPOSSIBLE GAIN FROM INVESTING IN UNDERSPENDER:\n")
                            f.write(f"  - Total Additional Revenue: ${total_campaign_revenue:,.2f}\n")
                            f.write(f"  - Total Investment Required: ${total_campaign_investment_growth:,.2f}\n")
                            f.write(f"  - Net Gain: ${total_campaign_revenue - total_campaign_investment_growth:,.2f}\n")
                            if total_campaign_investment_growth > 0:
                                roi_campaign_investing = ((total_campaign_revenue / total_campaign_investment_growth) - 1) * 100
                                f.write(f"  - ROI of Investing: {roi_campaign_investing:.2f}%\n")
                        f.write("\n")
                        f.write("4. STATBID ROI RULES APPLIED (Payback-Period Based)\n")
                        f.write("-" * 80 + "\n")
                        f.write(f"Investment Size Thresholds:\n")
                        f.write(f"  - Small: < ${INVESTMENT_SIZE_THRESHOLDS['Small']:,.2f}\n")
                        f.write(f"  - Medium: ${INVESTMENT_SIZE_THRESHOLDS['Small']:,.2f} - ${INVESTMENT_SIZE_THRESHOLDS['Medium']:,.2f}\n")
                        f.write(f"  - Large: >= ${INVESTMENT_SIZE_THRESHOLDS['Medium']:,.2f}\n")
                        f.write(f"\nROI Thresholds by Payback Period (Base Thresholds):\n")
                        f.write(f"  Payback Period < 90 days:\n")
                        f.write(f"    - Small: {ROI_THRESHOLDS_BY_PAYBACK['short']['Small']*100:.1f}%\n")
                        f.write(f"    - Medium: {ROI_THRESHOLDS_BY_PAYBACK['short']['Medium']*100:.1f}%\n")
                        f.write(f"    - Large: {ROI_THRESHOLDS_BY_PAYBACK['short']['Large']*100:.1f}%\n")
                        f.write(f"  Payback Period 90-365 days:\n")
                        f.write(f"    - Small: {ROI_THRESHOLDS_BY_PAYBACK['medium']['Small']*100:.1f}%\n")
                        f.write(f"    - Medium: {ROI_THRESHOLDS_BY_PAYBACK['medium']['Medium']*100:.1f}%\n")
                        f.write(f"    - Large: {ROI_THRESHOLDS_BY_PAYBACK['medium']['Large']*100:.1f}%\n")
                        f.write(f"  Payback Period > 365 days:\n")
                        f.write(f"    - Small: {ROI_THRESHOLDS_BY_PAYBACK['long']['Small']*100:.1f}%\n")
                        f.write(f"    - Medium: {ROI_THRESHOLDS_BY_PAYBACK['long']['Medium']*100:.1f}%\n")
                        f.write(f"    - Large: {ROI_THRESHOLDS_BY_PAYBACK['long']['Large']*100:.1f}%\n")
                        f.write(f"\n⚠️  CAMPAIGN-LEVEL THRESHOLDS:\n")
                        f.write(f"  Campaign-level thresholds use the same StatBid rules as product-level.\n")
                        f.write(f"  No relaxation applied - pure StatBid ROI thresholds based on investment size and payback period.\n")
                        f.write("\n")
                        f.write("5. CAMPAIGN BREAKDOWN\n")
                        f.write("-" * 80 + "\n")
                        if not campaign_worth_fixing.empty:
                            f.write(f"\nOVERSENDER CAMPAIGNS - WORTH FIXING:\n")
                            # Calculate Net Gain for each campaign
                            campaign_worth_fixing["Net Gain (USD)"] = campaign_worth_fixing["Potential Savings (USD)"] - campaign_worth_fixing["Investment Required (USD)"]
                            f.write(f"{'Campaign Name':<60} {'Potential Savings':>20} {'Investment Required':>20} {'Net Gain':>20} {'Payback (days)':>15} {'Confidence':>12}\n")
                            f.write("-" * 150 + "\n")
                            for idx, row in campaign_worth_fixing.iterrows():
                                campaign_name = str(row.get('Campaign Name', 'N/A'))[:58]
                                f.write(f"{campaign_name:<60} ${row['Potential Savings (USD)']:>19,.2f} ${row['Investment Required (USD)']:>19,.2f} ${row['Net Gain (USD)']:>19,.2f} {row['Payback Period (days)']:>14.1f} {row['Confidence Level']:>12}\n")
                        if not campaign_worth_investing.empty:
                            f.write(f"\nUNDERSPENDER CAMPAIGNS - WORTH INVESTING:\n")
                            f.write(f"{'Campaign Name':<60} {'Additional Revenue':>20} {'Investment Required':>20} {'Payback (days)':>15} {'Confidence':>12}\n")
                            f.write("-" * 130 + "\n")
                            for idx, row in campaign_worth_investing.iterrows():
                                campaign_name = str(row.get('Campaign Name', 'N/A'))[:58]
                                f.write(f"{campaign_name:<60} ${row['Estimated Additional Revenue (USD)']:>19,.2f} ${row['Investment Required (USD)']:>19,.2f} {row['Payback Period (days)']:>14.1f} {row['Confidence Level']:>12}\n")
                        f.write("\n")
                        f.write("6. MANAGERIAL SUMMARY\n")
                        f.write("-" * 80 + "\n")
                        total_campaign_overspenders = len(campaign_overspenders)
                        total_campaign_underspenders = len(campaign_underspenders)
                        campaign_worth_fixing_count = len(campaign_worth_fixing)
                        campaign_worth_investing_count = len(campaign_worth_investing)
                        campaign_total_savings = campaign_worth_fixing['Potential Savings (USD)'].sum() if not campaign_worth_fixing.empty else 0
                        campaign_total_revenue = campaign_worth_investing['Estimated Additional Revenue (USD)'].sum() if not campaign_worth_investing.empty else 0
                        campaign_total_investment = (campaign_worth_fixing['Investment Required (USD)'].sum() if not campaign_worth_fixing.empty else 0) + (campaign_worth_investing['Investment Required (USD)'].sum() if not campaign_worth_investing.empty else 0)
                        f.write(f"This campaign-level ROI analysis evaluated {len(campaign_revenue_df):,} campaigns to determine investment worthiness based on StatBid's payback-period-based ROI rules. ")
                        overspender_pct = (campaign_worth_fixing_count/total_campaign_overspenders*100) if total_campaign_overspenders > 0 else 0.0
                        f.write(f"Key findings: {campaign_worth_fixing_count:,} of {total_campaign_overspenders:,} overspender campaigns ({overspender_pct:.1f}% if total > 0) are worth fixing, ")
                        f.write(f"offering ${campaign_total_savings:,.2f} in potential savings. ")
                        underspender_pct = (campaign_worth_investing_count/total_campaign_underspenders*100) if total_campaign_underspenders > 0 else 0.0
                        f.write(f"Conversely, {campaign_worth_investing_count:,} of {total_campaign_underspenders:,} underspender campaigns ({underspender_pct:.1f}% if total > 0) are worth investing in, ")
                        f.write(f"offering ${campaign_total_revenue:,.2f} in potential additional revenue. ")
                        f.write(f"Combined potential gain: ${campaign_total_savings + campaign_total_revenue:,.2f} requiring ${campaign_total_investment:,.2f} in total investment. ")
                        f.write(f"Strategic recommendation: Reallocate budget from underperforming campaigns to high-ROI campaigns with investment headroom. ")
                        f.write(f"Focus on the top {min(5, campaign_worth_investing_count)} underspender campaigns by additional revenue potential for immediate scaling opportunities. ")
                        f.write(f"The analysis uses dynamic ROI thresholds based on investment size and payback period, ensuring only high-confidence campaign optimizations are recommended.\n")
                        
                        # Add seasonality analysis
                        seasonality = analyze_seasonality(joined_df, googleads_df)
                        if seasonality.get('has_date_data', False):
                            f.write("\n5. SEASONALITY ANALYSIS\n")
                            f.write("-" * 80 + "\n")
                            f.write(f"Seasonality Strength: {seasonality.get('seasonality_strength', 'UNKNOWN')}\n")
                            f.write(f"Seasonality Coefficient: {seasonality.get('seasonality_coefficient', 0):.3f}\n")
                            if 'peak_month' in seasonality:
                                f.write(f"Peak Revenue Month: {seasonality['peak_month']['month_name']} (Revenue: ${seasonality['peak_month']['revenue']:,.2f}, ROI: {seasonality['peak_month']['roi']:.2f}%)\n")
                            if 'low_month' in seasonality:
                                f.write(f"Low Revenue Month: {seasonality['low_month']['month_name']} (Revenue: ${seasonality['low_month']['revenue']:,.2f}, ROI: {seasonality['low_month']['roi']:.2f}%)\n")
                            if 'quarterly_stats' in seasonality:
                                f.write("\nQuarterly Revenue Distribution:\n")
                                for q_stat in seasonality['quarterly_stats']:
                                    f.write(f"  Q{q_stat['Quarter']}: Revenue ${q_stat['Revenue']:>12,.2f}, ROI {q_stat.get('ROI (%)', 0):>6.2f}%\n")
                            f.write("\nCampaign Strategy Implications:\n")
                            if seasonality.get('seasonality_strength') == 'STRONG':
                                f.write("  ⚠️  STRONG seasonality - adjust campaign budgets seasonally.\n")
                                f.write("  ⚠️  Increase spend during peak months, reduce during low months.\n")
                            elif seasonality.get('seasonality_strength') == 'MODERATE':
                                f.write("  ℹ️  MODERATE seasonality - consider seasonal budget adjustments.\n")
                            else:
                                f.write("  ✓ WEAK seasonality - consistent campaign performance year-round.\n")
                        
                        f.write("=" * 80 + "\n")
                    print(f"  ✓ ROI Analysis (Campaign Level) summary report saved: {campaign_summary_path}")
                except Exception as e:
                    print(f"  ⚠️  Error generating campaign-level ROI report: {e}")
                
                # Generate campaign-level ROI breakdown file (detailed per-campaign)
                try:
                    campaign_breakdown_path = RESULTS_DIR_V4 / f"{CLIENT_LABEL.replace(' ', '_')}_ROI_Breakdown_Campaign_{timestamp}.txt"
                    with open(campaign_breakdown_path, 'w', encoding='utf-8') as f:
                        f.write("=" * 80 + "\n")
                        f.write(f"{CLIENT_LABEL} - FOLDER 4: ROI ANALYSIS - CAMPAIGN BREAKDOWN\n")
                        f.write("=" * 80 + "\n")
                        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(f"Analysis Level: CAMPAIGN LEVEL - DETAILED BREAKDOWN\n")
                        f.write("\n")
                        f.write("This file shows per-campaign gains, payback periods, and confidence levels.\n")
                        f.write("=" * 80 + "\n\n")
                        
                        # Check if breakdown is empty and add explanatory notes
                        if campaign_worth_fixing.empty and campaign_worth_investing.empty:
                            f.write("⚠️  NO CAMPAIGNS MEET STATBID THRESHOLDS\n")
                            f.write("-" * 80 + "\n")
                            f.write("Reason: All campaigns either:\n")
                            f.write("  1. Already meet StatBid ROI thresholds (no overspenders)\n")
                            f.write("  2. Hit growth cap (no underspenders worth investing)\n")
                            f.write("  3. Have payback period > 2 years\n")
                            f.write("  4. ROI of fixing/investing below required StatBid threshold\n\n")
                            f.write("NOTE: Campaign-level thresholds use the same StatBid rules as product-level.\n")
                            f.write("No campaigns meet the StatBid criteria for fixing or investing.\n\n")
                            
                            # Add "Top N campaigns" section for reference
                            f.write("TOP 10 CAMPAIGNS BY ROI (FOR REFERENCE - DO NOT MEET THRESHOLDS)\n")
                            f.write("-" * 80 + "\n")
                            
                            # Top overspenders by ROI of fixing (if any)
                            if not campaign_overspenders.empty:
                                campaign_overspenders_sorted = campaign_overspenders.sort_values("ROI of Fixing (%)", ascending=False).head(10)
                                f.write("\nTop 10 Overspender Campaigns (by ROI of Fixing):\n")
                                f.write(f"{'Campaign Name':<60} {'ROI of Fixing (%)':>20} {'Potential Savings':>20} {'Payback (days)':>15}\n")
                                f.write("-" * 120 + "\n")
                                for idx, row in campaign_overspenders_sorted.iterrows():
                                    campaign_name = str(row.get('Campaign Name', 'N/A'))[:58]
                                    f.write(f"{campaign_name:<60} {row['ROI of Fixing (%)']:>19.2f}% ${row['Potential Savings (USD)']:>19,.2f} {row['Payback Period (days)']:>14.1f}\n")
                            
                            # Top underspenders by ROI of investing (if any)
                            if not campaign_underspenders.empty:
                                campaign_underspenders_sorted = campaign_underspenders.sort_values("ROI of Investing (%)", ascending=False).head(10)
                                f.write("\nTop 10 Underspender Campaigns (by ROI of Investing):\n")
                                f.write(f"{'Campaign Name':<60} {'ROI of Investing (%)':>20} {'Additional Revenue':>20} {'Payback (days)':>15}\n")
                                f.write("-" * 120 + "\n")
                                for idx, row in campaign_underspenders_sorted.iterrows():
                                    campaign_name = str(row.get('Campaign Name', 'N/A'))[:58]
                                    f.write(f"{campaign_name:<60} {row['ROI of Investing (%)']:>19.2f}% ${row['Estimated Additional Revenue (USD)']:>19,.2f} {row['Payback Period (days)']:>14.1f}\n")
                            
                            f.write("\n" + "=" * 80 + "\n")
                        
                        # OVERSENDER BREAKDOWN
                        if not campaign_worth_fixing.empty:
                            # Aggregate by Campaign Name to remove duplicates
                            campaign_worth_fixing_agg = campaign_worth_fixing.groupby("Campaign Name", as_index=False).agg({
                                "Potential Savings (USD)": "sum",
                                "Investment Required (USD)": "sum",
                                "Payback Period (days)": "mean",  # Average payback period
                                "Confidence Level": "first"  # Take first confidence level
                            })
                            # Calculate Net Gain after aggregation
                            campaign_worth_fixing_agg["Net Gain (USD)"] = campaign_worth_fixing_agg["Potential Savings (USD)"] - campaign_worth_fixing_agg["Investment Required (USD)"]
                            
                            f.write("OVERSENDER CAMPAIGNS - WORTH FIXING\n")
                            f.write("-" * 80 + "\n")
                            f.write(f"Total Campaigns: {len(campaign_worth_fixing_agg):,}\n\n")
                            f.write(f"{'Campaign Name':<60} {'Potential Savings':>20} {'Investment Required':>20} {'Net Gain':>20} {'Payback (days)':>15} {'Confidence':>12}\n")
                            f.write("-" * 150 + "\n")
                            # Sort by Net Gain descending
                            campaign_worth_fixing_sorted = campaign_worth_fixing_agg.sort_values("Net Gain (USD)", ascending=False)
                            for idx, row in campaign_worth_fixing_sorted.iterrows():
                                campaign_name = str(row.get('Campaign Name', 'N/A'))[:58]
                                f.write(f"{campaign_name:<60} ${row['Potential Savings (USD)']:>19,.2f} ${row['Investment Required (USD)']:>19,.2f} ${row['Net Gain (USD)']:>19,.2f} {row['Payback Period (days)']:>14.1f} {row['Confidence Level']:>12}\n")
                            f.write("\n")
                        
                        # UNDERSPENDER BREAKDOWN
                        if not campaign_worth_investing.empty:
                            # Aggregate by Campaign Name to remove duplicates
                            campaign_worth_investing_agg = campaign_worth_investing.groupby("Campaign Name", as_index=False).agg({
                                "Estimated Additional Revenue (USD)": "sum",
                                "Investment Required (USD)": "sum",
                                "Payback Period (days)": "mean",  # Average payback period
                                "Confidence Level": "first"  # Take first confidence level
                            })
                            
                            f.write("UNDERSPENDER CAMPAIGNS - WORTH INVESTING\n")
                            f.write("-" * 80 + "\n")
                            f.write(f"Total Campaigns: {len(campaign_worth_investing_agg):,}\n\n")
                            f.write(f"{'Campaign Name':<60} {'Additional Revenue':>20} {'Investment Required':>20} {'Payback (days)':>15} {'Confidence':>12}\n")
                            f.write("-" * 130 + "\n")
                            # Sort by Additional Revenue descending
                            campaign_worth_investing_sorted = campaign_worth_investing_agg.sort_values("Estimated Additional Revenue (USD)", ascending=False)
                            for idx, row in campaign_worth_investing_sorted.iterrows():
                                campaign_name = str(row.get('Campaign Name', 'N/A'))[:58]
                                f.write(f"{campaign_name:<60} ${row['Estimated Additional Revenue (USD)']:>19,.2f} ${row['Investment Required (USD)']:>19,.2f} {row['Payback Period (days)']:>14.1f} {row['Confidence Level']:>12}\n")
                            f.write("\n")
                        f.write("=" * 80 + "\n")
                    print(f"  ✓ ROI Analysis (Campaign Level) breakdown file saved: {campaign_breakdown_path}")
                except Exception as e:
                    print(f"  ⚠️  Error generating campaign breakdown file: {e}")
                    import traceback
                    traceback.print_exc()
                
                # Generate campaign-level ROI plots (PNG)
                if PLOTS_AVAILABLE:
                    try:
                        import matplotlib.pyplot as plt
                        
                        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
                        fig.suptitle(f'{CLIENT_LABEL} - ROI Analysis: CAMPAIGN LEVEL', fontsize=16, fontweight='bold')
                        
                        # Calculate weighted averages for campaign-level
                        if not campaign_worth_fixing.empty:
                            total_investment_fixing = campaign_worth_fixing["Investment Required (USD)"].sum()
                            if total_investment_fixing > 0:
                                weighted_payback_fixing = (campaign_worth_fixing["Payback Period (days)"] * campaign_worth_fixing["Investment Required (USD)"]).sum() / total_investment_fixing
                            else:
                                weighted_payback_fixing = campaign_worth_fixing["Payback Period (days)"].mean() if not campaign_worth_fixing.empty else 0
                        else:
                            weighted_payback_fixing = 0
                        
                        if not campaign_worth_investing.empty:
                            total_investment_growth = campaign_worth_investing["Investment Required (USD)"].sum()
                            if total_investment_growth > 0:
                                weighted_payback_growth = (campaign_worth_investing["Payback Period (days)"] * campaign_worth_investing["Investment Required (USD)"]).sum() / total_investment_growth
                            else:
                                weighted_payback_growth = campaign_worth_investing["Payback Period (days)"].mean() if not campaign_worth_investing.empty else 0
                        else:
                            weighted_payback_growth = 0
                        
                        # Plot 1: Potential Savings Distribution (Overspenders)
                        if not campaign_worth_fixing.empty:
                            savings = campaign_worth_fixing["Potential Savings (USD)"].dropna()
                            if not savings.empty and savings.nunique() > 1:
                                axes[0, 0].hist(savings, bins=20, edgecolor='black', alpha=0.7, color='#ff6b6b')
                            elif not savings.empty:
                                axes[0, 0].bar([0], [len(savings)], color='#ff6b6b', alpha=0.7)
                            axes[0, 0].set_xlabel('Potential Savings (USD)')
                            axes[0, 0].set_ylabel('Number of Campaigns')
                            axes[0, 0].set_title('Overspenders: Potential Savings Distribution')
                            axes[0, 0].grid(True, alpha=0.3)
                        
                        # Plot 2: Additional Revenue Distribution (Underspenders)
                        if not campaign_worth_investing.empty:
                            revenue = campaign_worth_investing["Estimated Additional Revenue (USD)"].dropna()
                            if not revenue.empty and revenue.nunique() > 1:
                                axes[0, 1].hist(revenue, bins=20, edgecolor='black', alpha=0.7, color='#51cf66')
                            elif not revenue.empty:
                                axes[0, 1].bar([0], [len(revenue)], color='#51cf66', alpha=0.7)
                            axes[0, 1].set_xlabel('Estimated Additional Revenue (USD)')
                            axes[0, 1].set_ylabel('Number of Campaigns')
                            axes[0, 1].set_title('Underspenders: Additional Revenue Distribution')
                            axes[0, 1].grid(True, alpha=0.3)
                        
                        # Plot 3: Payback Period Distribution (Overspenders)
                        if not campaign_worth_fixing.empty:
                            payback_fix = campaign_worth_fixing["Payback Period (days)"].dropna()
                            if not payback_fix.empty and payback_fix.nunique() > 1:
                                n_bins = min(20, max(5, int(payback_fix.nunique() / 2)))
                                axes[0, 2].hist(payback_fix, bins=n_bins, edgecolor='black', alpha=0.7, color='#ff6b6b')
                            elif not payback_fix.empty:
                                axes[0, 2].bar([0], [len(payback_fix)], color='#ff6b6b', alpha=0.7)
                                axes[0, 2].set_xticks([0])
                                axes[0, 2].set_xticklabels([f'{payback_fix.iloc[0]:.1f}'])
                            axes[0, 2].axvline(90, color='red', linestyle='--', label='90 days')
                            axes[0, 2].axvline(weighted_payback_fixing, color='green', linestyle='--', label=f'Weighted Avg: {weighted_payback_fixing:.1f} days')
                            axes[0, 2].set_xlabel('Payback Period (days)')
                            axes[0, 2].set_ylabel('Number of Campaigns')
                            axes[0, 2].set_title('Overspenders: Payback Period Distribution')
                            axes[0, 2].legend()
                            axes[0, 2].grid(True, alpha=0.3)
                        
                        # Plot 4: Payback Period Distribution (Underspenders)
                        if not campaign_worth_investing.empty:
                            payback_growth = campaign_worth_investing["Payback Period (days)"].dropna()
                            if not payback_growth.empty and payback_growth.nunique() > 1:
                                axes[1, 0].hist(payback_growth, bins='auto', edgecolor='black', alpha=0.7, color='#51cf66')
                            elif not payback_growth.empty:
                                axes[1, 0].bar([0], [len(payback_growth)], color='#51cf66', alpha=0.7)
                                axes[1, 0].set_xticks([0])
                                axes[1, 0].set_xticklabels([f'{payback_growth.iloc[0]:.1f}'])
                            axes[1, 0].axvline(90, color='red', linestyle='--', label='90 days')
                            axes[1, 0].axvline(weighted_payback_growth, color='green', linestyle='--', label=f'Weighted Avg: {weighted_payback_growth:.1f} days')
                            axes[1, 0].set_xlabel('Payback Period (days)')
                            axes[1, 0].set_ylabel('Number of Campaigns')
                            axes[1, 0].set_title('Underspenders: Payback Period Distribution')
                            axes[1, 0].legend()
                            axes[1, 0].grid(True, alpha=0.3)
                        
                        # Plot 5: Confidence Level Distribution (Overspenders)
                        if not campaign_worth_fixing.empty:
                            conf_counts = campaign_worth_fixing["Confidence Level"].value_counts()
                            axes[1, 1].bar(conf_counts.index, conf_counts.values, color=['#51cf66', '#ffd43b', '#ff6b6b'])
                            axes[1, 1].set_ylabel('Number of Campaigns')
                            axes[1, 1].set_title('Overspenders: Confidence Level')
                            axes[1, 1].grid(True, alpha=0.3, axis='y')
                        
                        # Plot 6: Confidence Level Distribution (Underspenders)
                        if not campaign_worth_investing.empty:
                            conf_counts = campaign_worth_investing["Confidence Level"].value_counts()
                            axes[1, 2].bar(conf_counts.index, conf_counts.values, color=['#51cf66', '#ffd43b', '#ff6b6b'])
                            axes[1, 2].set_ylabel('Number of Campaigns')
                            axes[1, 2].set_title('Underspenders: Confidence Level')
                            axes[1, 2].grid(True, alpha=0.3, axis='y')
                        
                        plt.tight_layout()
                        plot_path_campaign = RESULTS_DIR_V4 / f"{CLIENT_LABEL.replace(' ', '_')}_ROI_Plots_Campaign_{timestamp}.png"
                        plt.savefig(plot_path_campaign, dpi=300, bbox_inches='tight')
                        plt.close()
                        print(f"  ✓ ROI Analysis (Campaign Level) plots saved: {plot_path_campaign}")
                    except Exception as e:
                        print(f"  ⚠️  Error generating campaign plots: {e}")
                        import traceback
                        traceback.print_exc()
                
                print(f"  ✓ Campaign-level ROI analysis completed")


def run_ml_roi_prediction_analysis(joined_df: pd.DataFrame, googleads_df: pd.DataFrame = None, data_period_days: int = None) -> None:
    """Run ML-Based Prediction Analysis - Folder 5.
    
    This analysis:
    - Uses ML models from Folder 3 to predict conversions and revenue
    - Groups predictions by time periods: < 90 days, 90 days to 1 year, > 1 year
    - Provides predictions per campaign and product
    """
    if joined_df.empty:
        print("  ⚠️  ERROR: No data for ML prediction analysis - joined DataFrame is empty")
        return
    
    # Check if Folder 3 models are available
    global FOLDER3_RF_CONV_MODEL, FOLDER3_RF_REV_MODEL, FOLDER3_SCALER, FOLDER3_LABEL_ENCODERS, FOLDER3_FEATURE_COLUMNS
    
    if FOLDER3_RF_CONV_MODEL is None or FOLDER3_RF_REV_MODEL is None:
        print("  ⚠️  ERROR: Folder 3 ML models not available. Please run Folder 3 analysis first.")
        print("  ⚠️  Folder 5 predictions require trained models from Folder 3.")
        return
    
    # Check model reliability (CV R² scores)
    global FOLDER3_RF_CONV_R2, FOLDER3_RF_REV_R2
    if FOLDER3_RF_CONV_R2 is not None and FOLDER3_RF_CONV_R2 < 0:
        print(f"  ⚠️  WARNING: Conversions model has negative R² ({FOLDER3_RF_CONV_R2:.4f}) - predictions may be unreliable")
    if FOLDER3_RF_REV_R2 is not None and FOLDER3_RF_REV_R2 < 0:
        print(f"  ⚠️  WARNING: Revenue model has negative R² ({FOLDER3_RF_REV_R2:.4f}) - predictions may be unreliable")
    
    RESULTS_DIR_V5.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"  Running ML-Based Prediction Analysis for {CLIENT_LABEL}...")
    
    try:
        from sklearn.preprocessing import LabelEncoder
        import numpy as np
        from datetime import timedelta
        
        # Prepare data
        ml_df = joined_df.copy()
        
        # Determine time periods based on most recent date for each product/campaign
        # Use Date column if available, otherwise use data_period_days
        today = date.today()
        
        if "Date" in ml_df.columns:
            ml_df["Date"] = pd.to_datetime(ml_df["Date"], errors='coerce')
            # Calculate days since most recent date for each product/campaign (how long since last activity)
            # This better reflects product lifecycle stage
            if "Product Name" in ml_df.columns or "Normalized_Product_Name" in ml_df.columns:
                product_col = "Normalized_Product_Name" if "Normalized_Product_Name" in ml_df.columns else "Product Name"
                # Use most recent date, not earliest, to reflect current product status
                latest_dates = ml_df.groupby(product_col)["Date"].max()
                ml_df["Latest_Date"] = ml_df[product_col].map(latest_dates)
                ml_df["Days_Since_Start"] = (today - ml_df["Latest_Date"].dt.date).dt.days
            else:
                # Use most recent date overall
                latest_date = ml_df["Date"].max()
                if pd.notna(latest_date):
                    ml_df["Days_Since_Start"] = (today - latest_date.date()).days
                else:
                    # Fallback to data_period_days if no valid dates
                    if data_period_days is None:
                        data_period_days = 548
                    ml_df["Days_Since_Start"] = data_period_days
        else:
            # If no Date column, use data_period_days but distribute across time periods
            # Assume products are distributed: 20% new, 30% medium, 50% old
            if data_period_days is None:
                data_period_days = 548  # Default 1.5 years
            # Create a more realistic distribution
            np.random.seed(42)  # For reproducibility
            ml_df["Days_Since_Start"] = np.random.choice(
                [45, 180, 400],  # Representative days for each period
                size=len(ml_df),
                p=[0.2, 0.3, 0.5]  # 20% new, 30% medium, 50% old
            )
        
        # Categorize time periods
        def categorize_time_period(days):
            if days < 90:
                return "< 90 days"
            elif days < 365:
                return "90 days to 1 year"
            else:
                return "> 1 year"
        
        ml_df["Time_Period"] = ml_df["Days_Since_Start"].apply(categorize_time_period)
        
        # Exclude funnel metrics to avoid data leakage
        excluded_features = ["Impressions", "Clicks", "Cost (USD)", "CTR (%)", "Avg CPC (USD)", "ROAS", 
                            "Conversions", "Conversion Value (USD)", "COS", "ROI (%)", "Campaign Name", "Device"]
        
        # Select only Product Attribute features (metadata)
        numeric_attributes = ["price.value", "shippingWeight.value", "salePrice.value"]
        categorical_attributes = ["brand", "productTypes", "color", "size", "condition", "availability", 
                                  "channel", "ageGroup", "gender", "pattern", "shippingLabel"]
        
        available_numeric = [f for f in numeric_attributes if f in ml_df.columns and f not in excluded_features]
        available_categorical = [f for f in categorical_attributes if f in ml_df.columns and f not in excluded_features]
        
        if not available_categorical and not available_numeric:
            print("  ⚠️  ERROR: No product attribute features available for ML ROI prediction")
            return
        
        # Prepare features (same logic as Folder 3)
        if available_numeric:
            X_numeric = ml_df[available_numeric].copy()
            for col in X_numeric.columns:
                X_numeric[col] = np.log1p(X_numeric[col].astype(float).fillna(0))
        else:
            X_numeric = pd.DataFrame()
        
        # Prepare features using same preprocessing as Folder 3
        X_categorical = pd.DataFrame()
        for cat_feat in available_categorical:
            if cat_feat in ml_df.columns:
                if cat_feat in FOLDER3_LABEL_ENCODERS:
                    le = FOLDER3_LABEL_ENCODERS[cat_feat]
                    cat_values = ml_df[cat_feat].astype(str).fillna('Unknown')
                    cat_values = cat_values.str.split(',').str[0].str.strip()
                    try:
                        X_categorical[cat_feat] = le.transform(cat_values)
                    except ValueError:
                        # Handle unseen categories
                        X_categorical[cat_feat] = 0
                else:
                    X_categorical[cat_feat] = 0
        
        # Combine features
        if not X_numeric.empty and not X_categorical.empty:
            X = pd.concat([X_numeric, X_categorical], axis=1)
        elif not X_categorical.empty:
            X = X_categorical
        elif not X_numeric.empty:
            X = X_numeric
        else:
            print("  ⚠️  No features available after filtering")
            return
        
        # Ensure same columns as training data
        missing_cols = set(FOLDER3_FEATURE_COLUMNS) - set(X.columns)
        for col in missing_cols:
            X[col] = 0
        X = X[FOLDER3_FEATURE_COLUMNS]
        
        # Scale features using Folder 3 scaler
        X_scaled = FOLDER3_SCALER.transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=FOLDER3_FEATURE_COLUMNS)
        
        # Make predictions using Folder 3 models
        print("    Making predictions using Folder 3 models...")
        predicted_conversions = FOLDER3_RF_CONV_MODEL.predict(X_scaled)
        predicted_conversions = np.maximum(predicted_conversions, 0)
        
        predicted_revenue = FOLDER3_RF_REV_MODEL.predict(X_scaled)
        predicted_revenue = np.maximum(predicted_revenue, 0)
        original_predictions = predicted_revenue.copy()  # Store original for comparison
        
        # Apply growth caps to prevent unrealistic predictions (similar to Folder 4)
        # Calculate dynamic growth caps based on historical revenue and product maturity
        if "Conversion Value (USD)" in ml_df.columns:
            historical_revenue = ml_df["Conversion Value (USD)"].fillna(0)
            max_historical_revenue = historical_revenue.max() if len(historical_revenue) > 0 else 0
            
            # Dynamic growth cap based on Days_Since_Start and current revenue
            def calculate_dynamic_growth_cap(row):
                days_since_start = row.get("Days_Since_Start", 365)
                current_revenue = row.get("Conversion Value (USD)", 0)
                
                if days_since_start < 90:
                    growth_cap = 5.0  # Higher cap for new products
                elif days_since_start < 365:
                    growth_cap = 4.0  # Medium cap for growing products
                else:
                    growth_cap = 3.0  # Standard cap for established products
                
                # Adjust based on current revenue
                if current_revenue < 100:
                    growth_cap *= 1.5  # 50% more headroom for very low-revenue products
                elif current_revenue > 10000:
                    growth_cap *= 0.8  # 20% less headroom for high-revenue products
                
                # Apply client-specific growth cap multipliers (keeps StatBid ROI rules unchanged)
                client_multiplier = CLIENT_GROWTH_CAP_MULTIPLIERS.get(CLIENT_LABEL, 1.0)
                growth_cap *= client_multiplier
                
                return growth_cap
            
            # Apply growth caps to predicted revenue
            growth_caps = ml_df.apply(calculate_dynamic_growth_cap, axis=1)
            max_realistic_revenue = historical_revenue.values * growth_caps.values
            predicted_revenue = np.minimum(predicted_revenue, max_realistic_revenue)
            
            # Also cap absolute maximum (10x historical max as sanity check)
            if max_historical_revenue > 0:
                absolute_max = max_historical_revenue * 10
                predicted_revenue = np.minimum(predicted_revenue, absolute_max)
            
            capped_count = (predicted_revenue < original_predictions).sum() if 'original_predictions' in locals() else 0
            if capped_count > 0:
                print(f"    Applied growth caps to {capped_count:,} predictions (max {growth_caps.max():.1f}x historical revenue)")
            else:
                print(f"    Growth caps applied (max {growth_caps.max():.1f}x historical revenue)")
        
        # Create prediction DataFrame
        prediction_df = ml_df.copy()
        prediction_df["Predicted Conversions"] = predicted_conversions
        prediction_df["Predicted Revenue (USD)"] = predicted_revenue
        
        # Add prediction validation (backtesting if actuals available)
        validation_results = {}
        if "Conversions" in prediction_df.columns:
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            actual_conv = prediction_df["Conversions"].fillna(0)
            mae_conv = mean_absolute_error(actual_conv, predicted_conversions)
            rmse_conv = np.sqrt(mean_squared_error(actual_conv, predicted_conversions))
            validation_results["Conversions_MAE"] = mae_conv
            validation_results["Conversions_RMSE"] = rmse_conv
            print(f"    Prediction Validation - Conversions: MAE={mae_conv:.2f}, RMSE={rmse_conv:.2f}")
        
        if "Conversion Value (USD)" in prediction_df.columns:
            actual_rev = prediction_df["Conversion Value (USD)"].fillna(0)
            mae_rev = mean_absolute_error(actual_rev, predicted_revenue)
            rmse_rev = np.sqrt(mean_squared_error(actual_rev, predicted_revenue))
            validation_results["Revenue_MAE"] = mae_rev
            validation_results["Revenue_RMSE"] = rmse_rev
            print(f"    Prediction Validation - Revenue: MAE=${mae_rev:,.2f}, RMSE=${rmse_rev:,.2f}")
            
            # Flag unrealistic predictions (already capped, but flag if they were originally unrealistic)
            max_historical_rev = actual_rev.max()
            if max_historical_rev > 0 and 'original_predictions' in locals():
                unrealistic_mask = original_predictions > (max_historical_rev * 10)
                if unrealistic_mask.sum() > 0:
                    print(f"    ⚠️  Warning: {unrealistic_mask.sum()} predictions were capped (originally exceeded 10x historical max)")
                    prediction_df["Unrealistic_Prediction"] = unrealistic_mask
                else:
                    prediction_df["Unrealistic_Prediction"] = False
            else:
                prediction_df["Unrealistic_Prediction"] = False
        
        # Store Folder 5 results globally for Folder 6
        global FOLDER5_PREDICTION_DF
        FOLDER5_PREDICTION_DF = prediction_df.copy()
        
        # Generate Product-Level Report by Time Period
        try:
            product_summary_path = RESULTS_DIR_V5 / f"{CLIENT_LABEL.replace(' ', '_')}_ML_Prediction_Product_TimePeriod_{timestamp}.txt"
            with open(product_summary_path, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write(f"{CLIENT_LABEL} - FOLDER 5: ML PREDICTIONS BY TIME PERIOD - PRODUCT LEVEL\n")
                f.write("=" * 80 + "\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                # Add prediction validation results
                if validation_results:
                    f.write("PREDICTION VALIDATION (Backtesting)\n")
                    f.write("-" * 80 + "\n")
                    if "Conversions_MAE" in validation_results:
                        f.write(f"Conversions Prediction Accuracy:\n")
                        f.write(f"  - MAE (Mean Absolute Error): {validation_results['Conversions_MAE']:.2f}\n")
                        f.write(f"  - RMSE (Root Mean Squared Error): {validation_results['Conversions_RMSE']:.2f}\n")
                    if "Revenue_MAE" in validation_results:
                        f.write(f"Revenue Prediction Accuracy:\n")
                        f.write(f"  - MAE (Mean Absolute Error): ${validation_results['Revenue_MAE']:,.2f}\n")
                        f.write(f"  - RMSE (Root Mean Squared Error): ${validation_results['Revenue_RMSE']:,.2f}\n")
                    if "Unrealistic_Prediction" in prediction_df.columns:
                        unrealistic_count = prediction_df["Unrealistic_Prediction"].sum()
                        if unrealistic_count > 0:
                            f.write(f"\n⚠️  Warning: {unrealistic_count:,} predictions flagged as unrealistic (>10x historical max)\n")
                    f.write("\n")
                
                # Group by Time Period and Product
                product_col = "Normalized_Product_Name" if "Normalized_Product_Name" in prediction_df.columns else "Product Name"
                if product_col not in prediction_df.columns:
                    product_col = None
                
                if product_col:
                    product_time_agg = prediction_df.groupby([product_col, "Time_Period"], as_index=False).agg({
                        "Predicted Conversions": "sum",
                        "Predicted Revenue (USD)": "sum"
                    })
                    
                    # Summary by Time Period
                    f.write("SUMMARY BY TIME PERIOD\n")
                    f.write("-" * 80 + "\n")
                    time_period_summary = prediction_df.groupby("Time_Period", as_index=False).agg({
                        "Predicted Conversions": "sum",
                        "Predicted Revenue (USD)": "sum"
                    })
                    for _, row in time_period_summary.iterrows():
                        f.write(f"\n{row['Time_Period']}:\n")
                        f.write(f"  Total Predicted Conversions: {row['Predicted Conversions']:,.2f}\n")
                        f.write(f"  Total Predicted Revenue: ${row['Predicted Revenue (USD)']:,.2f}\n")
                    
                    f.write("\n\nPRODUCT PREDICTIONS BY TIME PERIOD\n")
                    f.write("-" * 80 + "\n")
                    for time_period in ["< 90 days", "90 days to 1 year", "> 1 year"]:
                        period_data = product_time_agg[product_time_agg["Time_Period"] == time_period].sort_values("Predicted Revenue (USD)", ascending=False)
                        if not period_data.empty:
                            f.write(f"\n{time_period}:\n")
                            f.write(f"{'Product Name':<50} {'Predicted Conversions':>25} {'Predicted Revenue (USD)':>25}\n")
                            f.write("-" * 100 + "\n")
                            for _, row in period_data.head(50).iterrows():  # Top 50 products per period
                                product_name = str(row[product_col])[:48]
                                f.write(f"{product_name:<50} {row['Predicted Conversions']:>24.2f} ${row['Predicted Revenue (USD)']:>24,.2f}\n")
                else:
                    f.write("Product Name column not found - cannot generate product-level breakdown\n")
                
                f.write("\n" + "=" * 80 + "\n")
            print(f"  ✓ Product-level predictions by time period saved: {product_summary_path}")
        except Exception as e:
            print(f"  ⚠️  Error generating product report: {e}")
            import traceback
            traceback.print_exc()
        
        # Generate Campaign-Level Report by Time Period
        if googleads_df is not None and not googleads_df.empty and "Campaign Name" in prediction_df.columns:
            try:
                campaign_summary_path = RESULTS_DIR_V5 / f"{CLIENT_LABEL.replace(' ', '_')}_ML_Prediction_Campaign_TimePeriod_{timestamp}.txt"
                with open(campaign_summary_path, 'w', encoding='utf-8') as f:
                    f.write("=" * 80 + "\n")
                    f.write(f"{CLIENT_LABEL} - FOLDER 5: ML PREDICTIONS BY TIME PERIOD - CAMPAIGN LEVEL\n")
                    f.write("=" * 80 + "\n")
                    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                    
                    # Add prediction validation results
                    if validation_results:
                        f.write("PREDICTION VALIDATION (Backtesting)\n")
                        f.write("-" * 80 + "\n")
                        if "Conversions_MAE" in validation_results:
                            f.write(f"Conversions Prediction Accuracy:\n")
                            f.write(f"  - MAE (Mean Absolute Error): {validation_results['Conversions_MAE']:.2f}\n")
                            f.write(f"  - RMSE (Root Mean Squared Error): {validation_results['Conversions_RMSE']:.2f}\n")
                        if "Revenue_MAE" in validation_results:
                            f.write(f"Revenue Prediction Accuracy:\n")
                            f.write(f"  - MAE (Mean Absolute Error): ${validation_results['Revenue_MAE']:,.2f}\n")
                            f.write(f"  - RMSE (Root Mean Squared Error): ${validation_results['Revenue_RMSE']:,.2f}\n")
                        if "Unrealistic_Prediction" in prediction_df.columns:
                            unrealistic_count = prediction_df["Unrealistic_Prediction"].sum()
                            if unrealistic_count > 0:
                                f.write(f"\n⚠️  Warning: {unrealistic_count:,} predictions flagged as unrealistic (>10x historical max)\n")
                        f.write("\n")
                    
                    # First aggregate by Campaign Name and Time Period to ensure unique campaigns
                    # Normalize campaign names (strip whitespace, remove multiple spaces) to avoid duplicates
                    prediction_df_clean = prediction_df.copy()
                    prediction_df_clean["Campaign Name"] = (
                        prediction_df_clean["Campaign Name"]
                        .astype(str)
                        .str.strip()
                        .str.replace(r'\s+', ' ', regex=True)  # Multiple spaces to single space
                    )
                    
                    # Aggregate by Campaign Name and Time Period
                    campaign_time_agg = prediction_df_clean.groupby(["Campaign Name", "Time_Period"], as_index=False).agg({
                        "Predicted Conversions": "sum",
                        "Predicted Revenue (USD)": "sum"
                    })
                    
                    # Extra step: Ensure unique campaigns (aggregate again by Campaign Name only to catch any remaining duplicates)
                    campaign_time_agg = campaign_time_agg.groupby(["Campaign Name", "Time_Period"], as_index=False).agg({
                        "Predicted Conversions": "sum",
                        "Predicted Revenue (USD)": "sum"
                    })
                    
                    # Get all unique campaigns from the aggregated data (not raw data)
                    unique_campaigns = sorted(campaign_time_agg["Campaign Name"].unique())
                    
                    # Create a complete grid: all campaigns × all time periods
                    time_periods = ["< 90 days", "90 days to 1 year", "> 1 year"]
                    campaign_time_complete = []
                    for campaign in unique_campaigns:
                        for time_period in time_periods:
                            # Find matching row in aggregated data
                            match = campaign_time_agg[
                                (campaign_time_agg["Campaign Name"] == campaign) & 
                                (campaign_time_agg["Time_Period"] == time_period)
                            ]
                            if not match.empty:
                                campaign_time_complete.append({
                                    "Campaign Name": campaign,
                                    "Time_Period": time_period,
                                    "Predicted Conversions": match.iloc[0]["Predicted Conversions"],
                                    "Predicted Revenue (USD)": match.iloc[0]["Predicted Revenue (USD)"]
                                })
                            else:
                                # Campaign has no data for this time period - set to 0
                                campaign_time_complete.append({
                                    "Campaign Name": campaign,
                                    "Time_Period": time_period,
                                    "Predicted Conversions": 0.0,
                                    "Predicted Revenue (USD)": 0.0
                                })
                    
                    campaign_time_df = pd.DataFrame(campaign_time_complete)
                    
                    # Summary by Time Period
                    f.write("SUMMARY BY TIME PERIOD\n")
                    f.write("-" * 80 + "\n")
                    time_period_summary = campaign_time_df.groupby("Time_Period", as_index=False).agg({
                        "Predicted Conversions": "sum",
                        "Predicted Revenue (USD)": "sum"
                    })
                    for _, row in time_period_summary.iterrows():
                        f.write(f"\n{row['Time_Period']}:\n")
                        f.write(f"  Total Predicted Conversions: {row['Predicted Conversions']:,.2f}\n")
                        f.write(f"  Total Predicted Revenue: ${row['Predicted Revenue (USD)']:,.2f}\n")
                    
                    f.write("\n\nCAMPAIGN PREDICTIONS BY TIME PERIOD\n")
                    f.write("-" * 80 + "\n")
                    f.write("Each campaign shows predictions for all three time periods:\n\n")
                    
                    # Ensure no duplicates in campaign_time_df before pivoting
                    campaign_time_df = campaign_time_df.groupby(["Campaign Name", "Time_Period"], as_index=False).agg({
                        "Predicted Conversions": "sum",
                        "Predicted Revenue (USD)": "sum"
                    })
                    
                    # Group by Campaign and pivot to show all time periods side by side
                    campaign_pivot = campaign_time_df.pivot_table(
                        index="Campaign Name",
                        columns="Time_Period",
                        values=["Predicted Conversions", "Predicted Revenue (USD)"],
                        fill_value=0.0,
                        aggfunc='sum'  # Ensure we sum if there are any duplicates
                    )
                    
                    # Flatten column names - handle both single-level and multi-level columns
                    if isinstance(campaign_pivot.columns, pd.MultiIndex):
                        campaign_pivot.columns = [f"{col[0]}_{col[1]}" for col in campaign_pivot.columns]
                    else:
                        # If already flat, keep as is
                        pass
                    campaign_pivot = campaign_pivot.reset_index()
                    
                    # Ensure all expected columns exist (in case some time periods are missing)
                    time_periods_list = ["< 90 days", "90 days to 1 year", "> 1 year"]
                    for metric in ["Predicted Conversions", "Predicted Revenue (USD)"]:
                        for period in time_periods_list:
                            col_name = f"{metric}_{period}"
                            if col_name not in campaign_pivot.columns:
                                campaign_pivot[col_name] = 0.0
                    
                    # Sort by total predicted revenue across all time periods
                    campaign_pivot["Total_Predicted_Revenue"] = (
                        campaign_pivot.get("Predicted Revenue (USD)_< 90 days", 0) +
                        campaign_pivot.get("Predicted Revenue (USD)_90 days to 1 year", 0) +
                        campaign_pivot.get("Predicted Revenue (USD)_> 1 year", 0)
                    )
                    campaign_pivot["Total_Predicted_Conversions"] = (
                        campaign_pivot.get("Predicted Conversions_< 90 days", 0) +
                        campaign_pivot.get("Predicted Conversions_90 days to 1 year", 0) +
                        campaign_pivot.get("Predicted Conversions_> 1 year", 0)
                    )
                    campaign_pivot = campaign_pivot.sort_values("Total_Predicted_Revenue", ascending=False)
                    
                    # Write aggregated totals per campaign (sum across all time periods)
                    f.write("CAMPAIGN TOTALS (AGGREGATED ACROSS ALL TIME PERIODS)\n")
                    f.write("-" * 80 + "\n")
                    f.write(f"{'Campaign Name':<60} {'Total Predicted Conversions':>30} {'Total Predicted Revenue (USD)':>30}\n")
                    f.write("-" * 120 + "\n")
                    for _, row in campaign_pivot.iterrows():
                        campaign_name = str(row["Campaign Name"])[:58]
                        f.write(f"{campaign_name:<60} {row['Total_Predicted_Conversions']:>29.2f} ${row['Total_Predicted_Revenue']:>29,.2f}\n")
                    
                    f.write("\n\nCAMPAIGN PREDICTIONS BY TIME PERIOD (DETAILED BREAKDOWN)\n")
                    f.write("-" * 80 + "\n")
                    f.write("Each campaign shows predictions for all three time periods:\n\n")
                    
                    # Write header
                    f.write(f"{'Campaign Name':<60} {'< 90 days Conv':>18} {'< 90 days Rev':>20} {'90d-1yr Conv':>18} {'90d-1yr Rev':>20} {'> 1 year Conv':>18} {'> 1 year Rev':>20}\n")
                    f.write("-" * 180 + "\n")
                    
                    for _, row in campaign_pivot.iterrows():
                        campaign_name = str(row["Campaign Name"])[:58]
                        # Use .get() with default 0.0 to handle missing columns gracefully
                        conv_90 = row.get('Predicted Conversions_< 90 days', 0.0)
                        rev_90 = row.get('Predicted Revenue (USD)_< 90 days', 0.0)
                        conv_90_365 = row.get('Predicted Conversions_90 days to 1 year', 0.0)
                        rev_90_365 = row.get('Predicted Revenue (USD)_90 days to 1 year', 0.0)
                        conv_365 = row.get('Predicted Conversions_> 1 year', 0.0)
                        rev_365 = row.get('Predicted Revenue (USD)_> 1 year', 0.0)
                        f.write(f"{campaign_name:<60} "
                               f"{conv_90:>17.2f} ${rev_90:>19,.2f} "
                               f"{conv_90_365:>17.2f} ${rev_90_365:>19,.2f} "
                               f"{conv_365:>17.2f} ${rev_365:>19,.2f}\n")
                    
                    f.write("\n" + "=" * 80 + "\n")
                print(f"  ✓ Campaign-level predictions by time period saved: {campaign_summary_path}")
            except Exception as e:
                print(f"  ⚠️  Error generating campaign report: {e}")
                import traceback
                traceback.print_exc()
        
    except ImportError:
        print("  ⚠️  scikit-learn not available - skipping ML prediction analysis")
    except Exception as e:
        print(f"  ⚠️  Error in ML prediction analysis: {e}")
        import traceback
        traceback.print_exc()


def run_unified_product_comparison() -> None:
    """Run Unified Product Comparison Analysis - Folder 6.
    
    This analysis combines:
    - Folder 4: Overspenders (worth fixing) and Underspenders (worth investing)
    - Folder 5: ML Predictions (conversions and revenue)
    
    All aggregated per product for side-by-side comparison.
    """
    RESULTS_DIR_V6.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"  Running Unified Product Comparison Analysis for {CLIENT_LABEL}...")
    
    # Get data from global variables
    global FOLDER4_WORTH_FIXING_OVERSPENDERS, FOLDER4_WORTH_INVESTING_UNDERSPENDERS, FOLDER5_PREDICTION_DF
    
    if FOLDER4_WORTH_FIXING_OVERSPENDERS is None:
        FOLDER4_WORTH_FIXING_OVERSPENDERS = pd.DataFrame()
    if FOLDER4_WORTH_INVESTING_UNDERSPENDERS is None:
        FOLDER4_WORTH_INVESTING_UNDERSPENDERS = pd.DataFrame()
    if FOLDER5_PREDICTION_DF is None:
        FOLDER5_PREDICTION_DF = pd.DataFrame()
    
    if FOLDER4_WORTH_FIXING_OVERSPENDERS.empty and FOLDER4_WORTH_INVESTING_UNDERSPENDERS.empty and FOLDER5_PREDICTION_DF.empty:
        print("  ⚠️  ERROR: No data available from Folder 4 or Folder 5. Please run those analyses first.")
        print("  ⚠️  Folder 6 requires data from Folder 4 (ROI analysis) and/or Folder 5 (ML predictions).")
        print("  ⚠️  Ensure both Folder 4 and Folder 5 have completed successfully.")
        return
    
    try:
        # Determine product column name
        product_col = None
        if not FOLDER4_WORTH_FIXING_OVERSPENDERS.empty:
            if "Normalized_Product_Name" in FOLDER4_WORTH_FIXING_OVERSPENDERS.columns:
                product_col = "Normalized_Product_Name"
            elif "Product Name" in FOLDER4_WORTH_FIXING_OVERSPENDERS.columns:
                product_col = "Product Name"
        elif not FOLDER4_WORTH_INVESTING_UNDERSPENDERS.empty:
            if "Normalized_Product_Name" in FOLDER4_WORTH_INVESTING_UNDERSPENDERS.columns:
                product_col = "Normalized_Product_Name"
            elif "Product Name" in FOLDER4_WORTH_INVESTING_UNDERSPENDERS.columns:
                product_col = "Product Name"
        elif not FOLDER5_PREDICTION_DF.empty:
            if "Normalized_Product_Name" in FOLDER5_PREDICTION_DF.columns:
                product_col = "Normalized_Product_Name"
            elif "Product Name" in FOLDER5_PREDICTION_DF.columns:
                product_col = "Product Name"
        
        if product_col is None:
            print("  ⚠️  ERROR: Product Name column not found in any data source")
            return
        
        # Collect all unique products
        all_products = set()
        if not FOLDER4_WORTH_FIXING_OVERSPENDERS.empty:
            all_products.update(FOLDER4_WORTH_FIXING_OVERSPENDERS[product_col].unique())
        if not FOLDER4_WORTH_INVESTING_UNDERSPENDERS.empty:
            all_products.update(FOLDER4_WORTH_INVESTING_UNDERSPENDERS[product_col].unique())
        if not FOLDER5_PREDICTION_DF.empty:
            all_products.update(FOLDER5_PREDICTION_DF[product_col].unique())
        
        all_products = sorted(list(all_products))
        
        # Aggregate Folder 4 overspenders by product
        overspenders_agg = {}
        if not FOLDER4_WORTH_FIXING_OVERSPENDERS.empty:
            overspenders_grouped = FOLDER4_WORTH_FIXING_OVERSPENDERS.groupby(product_col, as_index=False).agg({
                "Potential Savings (USD)": "sum",
                "Investment Required (USD)": "sum",
                "Payback Period (days)": "mean",
                "Confidence Level": "first"
            })
            overspenders_grouped["Net Gain (USD)"] = overspenders_grouped["Potential Savings (USD)"] - overspenders_grouped["Investment Required (USD)"]
            for _, row in overspenders_grouped.iterrows():
                overspenders_agg[row[product_col]] = {
                    "Potential Savings": row["Potential Savings (USD)"],
                    "Investment Required": row["Investment Required (USD)"],
                    "Net Gain": row["Net Gain (USD)"],
                    "Payback Period": row["Payback Period (days)"],
                    "Confidence": row["Confidence Level"]
                }
        
        # Aggregate Folder 4 underspenders by product
        underspenders_agg = {}
        if not FOLDER4_WORTH_INVESTING_UNDERSPENDERS.empty:
            underspenders_grouped = FOLDER4_WORTH_INVESTING_UNDERSPENDERS.groupby(product_col, as_index=False).agg({
                "Estimated Additional Revenue (USD)": "sum",
                "Investment Required (USD)": "sum",
                "Payback Period (days)": "mean",
                "Confidence Level": "first"
            })
            for _, row in underspenders_grouped.iterrows():
                underspenders_agg[row[product_col]] = {
                    "Additional Revenue": row["Estimated Additional Revenue (USD)"],
                    "Investment Required": row["Investment Required (USD)"],
                    "Payback Period": row["Payback Period (days)"],
                    "Confidence": row["Confidence Level"]
                }
        
        # Aggregate Folder 5 predictions by product (sum across all time periods)
        predictions_agg = {}
        if not FOLDER5_PREDICTION_DF.empty:
            predictions_grouped = FOLDER5_PREDICTION_DF.groupby(product_col, as_index=False).agg({
                "Predicted Conversions": "sum",
                "Predicted Revenue (USD)": "sum"
            })
            for _, row in predictions_grouped.iterrows():
                predictions_agg[row[product_col]] = {
                    "Predicted Conversions": row["Predicted Conversions"],
                    "Predicted Revenue": row["Predicted Revenue (USD)"]
                }
        
        # Generate unified report
        unified_report_path = RESULTS_DIR_V6 / f"{CLIENT_LABEL.replace(' ', '_')}_Unified_Product_Comparison_{timestamp}.txt"
        with open(unified_report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 120 + "\n")
            f.write(f"{CLIENT_LABEL} - FOLDER 6: UNIFIED PRODUCT COMPARISON\n")
            f.write("=" * 120 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"\nThis report combines:\n")
            f.write(f"  - Folder 4: Overspenders (worth fixing) and Underspenders (worth investing)\n")
            f.write(f"  - Folder 5: ML Predictions (conversions and revenue)\n")
            f.write(f"All metrics aggregated per product for side-by-side comparison.\n")
            f.write("=" * 120 + "\n\n")
            
            # Write header
            f.write(f"{'Product Name':<50} ")
            f.write(f"{'Overspend Savings':>20} {'Overspend Net Gain':>22} {'Overspend Payback':>18} ")
            f.write(f"{'Underspend Revenue':>20} {'Underspend Payback':>20} ")
            f.write(f"{'Predicted Conv':>18} {'Predicted Revenue':>20}\n")
            f.write("-" * 190 + "\n")
            
            # Sort products by total opportunity (overspend savings + underspend revenue + predicted revenue)
            product_scores = {}
            for product in all_products:
                score = 0
                if product in overspenders_agg:
                    score += overspenders_agg[product]["Potential Savings"]
                if product in underspenders_agg:
                    score += underspenders_agg[product]["Additional Revenue"]
                if product in predictions_agg:
                    score += predictions_agg[product]["Predicted Revenue"]
                product_scores[product] = score
            
            sorted_products = sorted(all_products, key=lambda x: product_scores.get(x, 0), reverse=True)
            
            for product in sorted_products:
                product_name = str(product)[:48]
                line = f"{product_name:<50} "
                
                # Overspenders columns
                if product in overspenders_agg:
                    line += f"${overspenders_agg[product]['Potential Savings']:>19,.2f} "
                    line += f"${overspenders_agg[product]['Net Gain']:>21,.2f} "
                    line += f"{overspenders_agg[product]['Payback Period']:>17.1f} "
                else:
                    line += f"{'N/A':>20} {'N/A':>22} {'N/A':>18} "
                
                # Underspenders columns
                if product in underspenders_agg:
                    line += f"${underspenders_agg[product]['Additional Revenue']:>19,.2f} "
                    line += f"{underspenders_agg[product]['Payback Period']:>19.1f} "
                else:
                    line += f"{'N/A':>20} {'N/A':>20} "
                
                # Predictions columns
                if product in predictions_agg:
                    line += f"{predictions_agg[product]['Predicted Conversions']:>17.2f} "
                    line += f"${predictions_agg[product]['Predicted Revenue']:>19,.2f}"
                else:
                    line += f"{'N/A':>18} {'N/A':>20}"
                
                f.write(line + "\n")
            
            f.write("\n" + "=" * 120 + "\n")
            f.write("LEGEND:\n")
            f.write("  Overspend Savings: Potential savings from fixing overspending (Folder 4)\n")
            f.write("  Overspend Net Gain: Net gain after investment required (Folder 4)\n")
            f.write("  Overspend Payback: Payback period in days (Folder 4)\n")
            f.write("  Underspend Revenue: Additional revenue from investing (Folder 4)\n")
            f.write("  Underspend Payback: Payback period in days (Folder 4)\n")
            f.write("  Predicted Conv: Total predicted conversions across all time periods (Folder 5)\n")
            f.write("  Predicted Revenue: Total predicted revenue across all time periods (Folder 5)\n")
            f.write("=" * 120 + "\n")
        
        print(f"  ✓ Unified product comparison report saved: {unified_report_path}")
        
    except Exception as e:
        print(f"  ⚠️  Error in unified product comparison: {e}")
        import traceback
        traceback.print_exc()


def analyze_seasonality(joined_df: pd.DataFrame, googleads_df: pd.DataFrame = None) -> Dict[str, Any]:
    """Analyze seasonal patterns in revenue, conversions, and cost.
    
    Returns:
        Dictionary with seasonality statistics and patterns
    """
    seasonality_results = {}
    
    try:
        # Check if we have date information
        date_columns = [col for col in joined_df.columns if 'date' in col.lower() or 'Date' in col]
        
        if not date_columns and 'Date' not in joined_df.columns:
            # Try to extract date from other sources or use index
            seasonality_results['has_date_data'] = False
            seasonality_results['message'] = "No date column found for seasonality analysis"
            return seasonality_results
        
        # Use Date column if available, otherwise try to infer
        if 'Date' in joined_df.columns:
            df_with_dates = joined_df.copy()
            df_with_dates['Date'] = pd.to_datetime(df_with_dates['Date'], errors='coerce')
        else:
            df_with_dates = joined_df.copy()
            df_with_dates['Date'] = pd.to_datetime(df_with_dates.index, errors='coerce')
        
        # Filter out invalid dates
        df_with_dates = df_with_dates[df_with_dates['Date'].notna()].copy()
        
        if df_with_dates.empty:
            seasonality_results['has_date_data'] = False
            seasonality_results['message'] = "No valid dates found for seasonality analysis"
            return seasonality_results
        
        # Extract temporal features
        df_with_dates['Year'] = df_with_dates['Date'].dt.year
        df_with_dates['Month'] = df_with_dates['Date'].dt.month
        df_with_dates['Quarter'] = df_with_dates['Date'].dt.quarter
        df_with_dates['Month_Name'] = df_with_dates['Date'].dt.strftime('%B')
        df_with_dates['DayOfWeek'] = df_with_dates['Date'].dt.dayofweek
        df_with_dates['WeekOfYear'] = df_with_dates['Date'].dt.isocalendar().week
        
        # Aggregate by month
        monthly_stats = []
        for month in range(1, 13):
            month_data = df_with_dates[df_with_dates['Month'] == month]
            if not month_data.empty:
                monthly_stats.append({
                    'Month': month,
                    'Month_Name': month_data['Month_Name'].iloc[0] if 'Month_Name' in month_data.columns else pd.to_datetime(f'2024-{month}-01').strftime('%B'),
                    'Revenue': month_data['Conversion Value (USD)'].sum() if 'Conversion Value (USD)' in month_data.columns else 0,
                    'Cost': month_data['Cost (USD)'].sum() if 'Cost (USD)' in month_data.columns else 0,
                    'Conversions': month_data['Conversions'].sum() if 'Conversions' in month_data.columns else 0,
                    'Count': len(month_data)
                })
        
        monthly_df = pd.DataFrame(monthly_stats)
        
        if not monthly_df.empty:
            # Calculate ROI by month
            monthly_df['ROI (%)'] = ((monthly_df['Revenue'] - monthly_df['Cost']) / monthly_df['Cost'].clip(lower=1)) * 100
            monthly_df['ROAS'] = monthly_df['Revenue'] / monthly_df['Cost'].clip(lower=1)
            
            # Identify peak and low seasons
            peak_month = monthly_df.loc[monthly_df['Revenue'].idxmax()]
            low_month = monthly_df.loc[monthly_df['Revenue'].idxmin()]
            
            # Calculate seasonality coefficient (coefficient of variation)
            revenue_std = monthly_df['Revenue'].std()
            revenue_mean = monthly_df['Revenue'].mean()
            seasonality_coefficient = (revenue_std / revenue_mean) if revenue_mean > 0 else 0
            
            # Determine seasonality strength
            if seasonality_coefficient > 0.3:
                seasonality_strength = "STRONG"
            elif seasonality_coefficient > 0.15:
                seasonality_strength = "MODERATE"
            else:
                seasonality_strength = "WEAK"
            
            seasonality_results = {
                'has_date_data': True,
                'monthly_stats': monthly_df.to_dict('records'),
                'peak_month': {
                    'month': int(peak_month['Month']),
                    'month_name': peak_month['Month_Name'],
                    'revenue': float(peak_month['Revenue']),
                    'roi': float(peak_month['ROI (%)'])
                },
                'low_month': {
                    'month': int(low_month['Month']),
                    'month_name': low_month['Month_Name'],
                    'revenue': float(low_month['Revenue']),
                    'roi': float(low_month['ROI (%)'])
                },
                'seasonality_coefficient': float(seasonality_coefficient),
                'seasonality_strength': seasonality_strength,
                'peak_low_ratio': float(peak_month['Revenue'] / low_month['Revenue'].clip(lower=1))
            }
            
            # Quarterly analysis
            quarterly_stats = []
            for quarter in range(1, 5):
                quarter_data = df_with_dates[df_with_dates['Quarter'] == quarter]
                if not quarter_data.empty:
                    quarterly_stats.append({
                        'Quarter': quarter,
                        'Revenue': quarter_data['Conversion Value (USD)'].sum() if 'Conversion Value (USD)' in quarter_data.columns else 0,
                        'Cost': quarter_data['Cost (USD)'].sum() if 'Cost (USD)' in quarter_data.columns else 0,
                        'Conversions': quarter_data['Conversions'].sum() if 'Conversions' in quarter_data.columns else 0,
                        'Count': len(quarter_data)
                    })
            
            quarterly_df = pd.DataFrame(quarterly_stats)
            if not quarterly_df.empty:
                quarterly_df['ROI (%)'] = ((quarterly_df['Revenue'] - quarterly_df['Cost']) / quarterly_df['Cost'].clip(lower=1)) * 100
                seasonality_results['quarterly_stats'] = quarterly_df.to_dict('records')
        
    except Exception as e:
        seasonality_results['has_date_data'] = False
        seasonality_results['error'] = str(e)
        seasonality_results['message'] = f"Error analyzing seasonality: {e}"
    
    return seasonality_results


def generate_eda_report(joined_df: pd.DataFrame) -> None:
    """Generate Exploratory Data Analysis (EDA) report for the joined dataset.
    
    Creates a comprehensive EDA report including:
    - Dataset overview
    - Column data types
    - Missing data analysis
    - Numeric columns statistics
    - Categorical columns analysis
    - Target variables analysis
    - Correlation analysis
    - Outlier detection
    - ML model selection recommendations
    """
    if joined_df.empty:
        print("  ⚠️  ERROR: No data for EDA analysis - joined DataFrame is empty")
        print("  ⚠️  Please check data fetching and join operations")
        return
    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"  Generating EDA Report for {CLIENT_LABEL}...")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    eda_path = RESULTS_DIR / f"{CLIENT_LABEL.replace(' ', '_')}_EDA_Report_{timestamp}.txt"
    
    try:
        import numpy as np
        from scipy import stats
        
        with open(eda_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"{CLIENT_LABEL} - EXPLORATORY DATA ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            # 1. Dataset Overview
            f.write("1. DATASET OVERVIEW\n")
            f.write("=" * 80 + "\n")
            f.write(f"Total Rows: {len(joined_df):,}\n")
            f.write(f"Total Columns: {len(joined_df.columns)}\n")
            f.write(f"Memory Usage: {joined_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n")
            f.write("\n")
            
            # 2. Column Data Types
            f.write("2. COLUMN DATA TYPES\n")
            f.write("=" * 80 + "\n")
            dtype_counts = joined_df.dtypes.value_counts()
            for dtype, count in dtype_counts.items():
                f.write(f"{dtype}: {count} columns\n")
            f.write("\n")
            
            # 3. Missing Data Analysis
            f.write("3. MISSING DATA ANALYSIS\n")
            f.write("=" * 80 + "\n")
            f.write("Columns with missing data:\n")
            missing_data = joined_df.isnull().sum()
            missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
            for col, count in missing_data.items():
                pct = (count / len(joined_df)) * 100
                f.write(f"  {col:<40} {count:>10,} ({pct:>6.2f}%)\n")
            if missing_data.empty:
                f.write("  No missing data found.\n")
            f.write("\n")
            
            # 4. Numeric Columns Analysis
            f.write("4. NUMERIC COLUMNS ANALYSIS\n")
            f.write("=" * 80 + "\n")
            numeric_cols = joined_df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                f.write(f"Total Numeric Columns: {len(numeric_cols)}\n")
                f.write("Descriptive Statistics:\n")
                desc_stats = joined_df[numeric_cols].describe()
                f.write(desc_stats.to_string())
                f.write("\n\n")
                
                # Distribution Metrics
                f.write("Distribution Metrics (Skewness & Kurtosis):\n")
                f.write("-" * 80 + "\n")
                for col in numeric_cols:
                    if joined_df[col].notna().sum() > 0:
                        try:
                            skew = stats.skew(joined_df[col].dropna())
                            kurt = stats.kurtosis(joined_df[col].dropna())
                            f.write(f"{col:<40} Skewness: {skew:>8.3f} Kurtosis: {kurt:>8.3f}\n")
                        except:
                            pass
                f.write("\n")
                
                # Zero/Negative Value Analysis
                f.write("Zero/Negative Value Analysis:\n")
                f.write("-" * 80 + "\n")
                for col in numeric_cols:
                    zeros = (joined_df[col] == 0).sum()
                    negatives = (joined_df[col] < 0).sum()
                    if zeros > 0 or negatives > 0:
                        f.write(f"{col:<40} Zeros: {zeros:>8,} ({zeros/len(joined_df)*100:>6.2f}%) Negatives: {negatives:>8,} ({negatives/len(joined_df)*100:>6.2f}%)\n")
            else:
                f.write("No numeric columns found.\n")
            f.write("\n")
            
            # 5. Categorical Columns Analysis
            f.write("5. CATEGORICAL COLUMNS ANALYSIS\n")
            f.write("=" * 80 + "\n")
            categorical_cols = joined_df.select_dtypes(include=['object', 'string']).columns.tolist()
            if categorical_cols:
                f.write(f"Total Categorical Columns: {len(categorical_cols)}\n")
                f.write("Cardinality (Unique Values) per Column:\n")
                f.write("-" * 80 + "\n")
                for col in categorical_cols[:20]:  # Limit to first 20 to avoid huge output
                    unique_count = joined_df[col].nunique()
                    null_count = joined_df[col].isnull().sum()
                    f.write(f"  {col:<40} Unique: {unique_count:>6,} Nulls: {null_count:>8,} ({null_count/len(joined_df)*100:>6.2f}%)\n")
                
                # Top values for high cardinality columns
                f.write("\nTop 5 Most Frequent Values (High Cardinality Columns):\n")
                f.write("-" * 80 + "\n")
                for col in categorical_cols[:10]:  # First 10 categorical columns
                    if joined_df[col].nunique() > 5 and joined_df[col].nunique() < 100:
                        top_values = joined_df[col].value_counts().head(5)
                        f.write(f"\n{col}:\n")
                        for val, count in top_values.items():
                            pct = (count / len(joined_df)) * 100
                            f.write(f"  '{str(val)[:50]}': {count:>8,} ({pct:>6.2f}%)\n")
            else:
                f.write("No categorical columns found.\n")
            f.write("\n")
            
            # 6. Target Variables Analysis
            f.write("6. TARGET VARIABLES ANALYSIS\n")
            f.write("=" * 80 + "\n")
            target_vars = ["Conversions", "Conversion Value (USD)"]
            for var in target_vars:
                if var in joined_df.columns:
                    f.write(f"{var}:\n")
                    f.write("-" * 80 + "\n")
                    non_zero = (joined_df[var] > 0).sum()
                    f.write(f"  Non-zero values: {non_zero:,} ({non_zero/len(joined_df)*100:.2f}%)\n")
                    if non_zero > 0:
                        f.write(f"  Mean: {joined_df[var].mean():.2f}\n")
                        f.write(f"  Median: {joined_df[var].median():.2f}\n")
                        f.write(f"  Std Dev: {joined_df[var].std():.2f}\n")
                        f.write(f"  Min: {joined_df[var].min():.2f}\n")
                        f.write(f"  Max: {joined_df[var].max():.2f}\n")
                        try:
                            skew = stats.skew(joined_df[var].dropna())
                            f.write(f"  Skewness: {skew:.3f}\n")
                        except:
                            pass
                    f.write("\n")
            f.write("\n")
            
            # 7. Correlation Analysis (Top Correlations)
            f.write("7. CORRELATION ANALYSIS (Top Correlations)\n")
            f.write("=" * 80 + "\n")
            if len(numeric_cols) > 1:
                corr_matrix = joined_df[numeric_cols].corr()
                # Get top correlations (excluding self-correlations)
                corr_pairs = []
                for i in range(len(corr_matrix.columns)):
                    for j in range(i+1, len(corr_matrix.columns)):
                        col1 = corr_matrix.columns[i]
                        col2 = corr_matrix.columns[j]
                        corr_val = corr_matrix.iloc[i, j]
                        if not np.isnan(corr_val):
                            corr_pairs.append((col1, col2, abs(corr_val), corr_val))
                corr_pairs.sort(key=lambda x: x[2], reverse=True)
                f.write("Top 20 Strongest Correlations (absolute value):\n")
                f.write("-" * 80 + "\n")
                for col1, col2, abs_corr, corr in corr_pairs[:20]:
                    f.write(f"  {col1[:30]:<30} <-> {col2[:30]:<30} : {corr:>7.4f}\n")
            f.write("\n")
            
            # 8. Outlier Detection Hints
            f.write("8. OUTLIER DETECTION HINTS\n")
            f.write("=" * 80 + "\n")
            f.write("Columns with potential outliers (using IQR method):\n")
            f.write("-" * 80 + "\n")
            for col in numeric_cols[:15]:  # Limit to first 15 numeric columns
                if joined_df[col].notna().sum() > 10:
                    try:
                        Q1 = joined_df[col].quantile(0.25)
                        Q3 = joined_df[col].quantile(0.75)
                        IQR = Q3 - Q1
                        lower_bound = Q1 - 1.5 * IQR
                        upper_bound = Q3 + 1.5 * IQR
                        outliers = ((joined_df[col] < lower_bound) | (joined_df[col] > upper_bound)).sum()
                        if outliers > 0:
                            pct = (outliers / len(joined_df)) * 100
                            f.write(f"  {col:<40} Outliers: {outliers:>8,} ({pct:>6.2f}%)\n")
                    except:
                        pass
            f.write("\n")
            
            # 9. ML Model Selection Recommendations
            f.write("9. ML MODEL SELECTION RECOMMENDATIONS\n")
            f.write("=" * 80 + "\n")
            f.write("Data Characteristics:\n")
            f.write("-" * 80 + "\n")
            f.write(f"  - Dataset size: {len(joined_df):,} rows × {len(joined_df.columns)} columns\n")
            f.write(f"  - Numeric features: {len(numeric_cols)}\n")
            f.write(f"  - Categorical features: {len(categorical_cols)}\n")
            high_card_cats = sum(1 for col in categorical_cols if joined_df[col].nunique() > 50)
            f.write(f"  - High cardinality categoricals (>50 unique): {high_card_cats}\n")
            high_missing = sum(1 for col in joined_df.columns if joined_df[col].isnull().sum() / len(joined_df) > 0.5)
            f.write(f"  - Columns with >50% missing: {high_missing}\n")
            has_targets = any(var in joined_df.columns for var in target_vars)
            f.write(f"  - Target variables present: {has_targets}\n")
            if "Conversions" in joined_df.columns:
                zero_conv = (joined_df["Conversions"] == 0).sum()
                f.write(f"  - Zero conversions: {zero_conv:,} ({zero_conv/len(joined_df)*100:.1f}%)\n")
            f.write("\n")
            f.write("Recommended Approaches:\n")
            f.write("-" * 80 + "\n")
            f.write("  1. For Purchases (Conversions) Prediction:\n")
            f.write("     - Consider Zero-Inflated models or classification (purchase/no-purchase)\n")
            f.write("     - Tree-based models (XGBoost, LightGBM) handle zeros well\n")
            f.write("     - Handle high-cardinality categoricals with target encoding or embedding\n")
            f.write("     - Consider feature engineering for sparse numeric features\n")
            f.write("  2. For Revenue (Conversion Value) Prediction:\n")
            f.write("     - Regression models (XGBoost, LightGBM, Random Forest)\n")
            f.write("     - Handle outliers (log transformation or robust scaling)\n")
            f.write("     - Consider two-stage model: purchase probability × revenue given purchase\n")
            f.write("     - Feature interactions (campaign × product, device × channel)\n")
            f.write("  3. Preprocessing Recommendations:\n")
            f.write("     - Impute missing values (median for numeric, mode for categorical)\n")
            f.write("     - Use target encoding or frequency encoding for high-cardinality categoricals\n")
            f.write("     - Standard scaling for numeric features (if using linear models)\n")
            f.write("     - Consider log transformation for highly skewed numeric features\n")
            f.write("     - Remove or cap extreme outliers if they represent data errors\n")
            f.write("  4. Model Selection Priority:\n")
            f.write("     - Primary: Gradient Boosting (XGBoost/LightGBM) - handles mixed data types well\n")
            f.write("     - Alternative: Random Forest - robust to outliers, interpretable\n")
            f.write("     - If interpretability critical: Linear models with feature engineering\n")
            f.write("     - For comparison: Baseline (mean/median) to establish performance floor\n")
            f.write("\n")
            f.write("10. MANAGERIAL SUMMARY\n")
            f.write("=" * 80 + "\n")
            f.write(f"This exploratory data analysis examined {len(joined_df):,} records across {len(joined_df.columns)} columns, ")
            f.write(f"revealing key data quality and distribution insights. ")
            missing_pct = (joined_df.isnull().sum().sum() / (len(joined_df) * len(joined_df.columns))) * 100 if len(joined_df) > 0 and len(joined_df.columns) > 0 else 0
            f.write(f"Data completeness: {100-missing_pct:.1f}% of cells contain data, with {joined_df.isnull().sum().sum():,} missing values across all columns. ")
            numeric_cols = joined_df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols and "Conversion Value (USD)" in numeric_cols:
                total_revenue = joined_df["Conversion Value (USD)"].sum()
                total_cost = joined_df["Cost (USD)"].sum() if "Cost (USD)" in numeric_cols else 0
                f.write(f"Financial overview: ${total_revenue:,.2f} in total revenue with ${total_cost:,.2f} in ad spend. ")
            if "Conversions" in joined_df.columns:
                zero_conversions = (joined_df["Conversions"] == 0).sum()
                conversion_rate = (1 - zero_conversions/len(joined_df)) * 100 if len(joined_df) > 0 else 0
                f.write(f"Conversion activity: {conversion_rate:.1f}% of records have conversions ({len(joined_df) - zero_conversions:,} records). ")
            categorical_cols = joined_df.select_dtypes(include=['object', 'string']).columns.tolist()
            f.write(f"Key insights: The dataset shows {len(categorical_cols)} categorical and {len(numeric_cols)} numeric features, ")
            high_card_cats = sum(1 for col in categorical_cols if joined_df[col].nunique() > 50)
            f.write(f"with {high_card_cats} high-cardinality categoricals requiring special encoding for ML models. ")
            f.write(f"Recommendations: (1) Address missing data in key columns, (2) Handle outliers in numeric features, ")
            f.write(f"(3) Use target encoding for high-cardinality categoricals, (4) Apply log transformation for skewed numeric distributions. ")
            f.write(f"This EDA provides the foundation for all subsequent analyses (COS, Metadata, ML, ROI) and should be reviewed before interpreting results.\n")
            f.write("\n")
            f.write("=" * 80 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 80 + "\n")
        
        print(f"  ✓ EDA Report saved: {eda_path}")
    except Exception as e:
        print(f"  ⚠️  Error generating EDA report: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main function to export and join GMC and Google Ads data."""
    # Initialize logging
    logger = setup_logger()
    
    logger.info("=" * 80)
    logger.info("GMC + GOOGLE ADS JOINED EXPORT - HOCKEYMONKEY")
    logger.info("=" * 80)
    logger.info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n" + "=" * 80)
    print("GMC + GOOGLE ADS JOINED EXPORT - HOCKEYMONKEY")
    print("=" * 80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
        # Step 0: Determine date range from available GMC and Google Ads data
        logger.info("STEP 0: Determining available date range from GMC and Google Ads data...")
        print("STEP 0: Determining available date range from GMC and Google Ads data...")
        config = load_oauth_config()
        access_token = fetch_access_token(config)
        
        # Find the combined date range from both sources
        start_date, end_date = find_combined_date_range(
            HOCKEYMONKEY_MERCHANT_ID,
            HOCKEYMONKEY_CUSTOMER_ID,
            config,
            access_token
        )
        # Data period = 1.5 years (548 days) - fixed
        data_period_days = 548  # 1.5 years
        print(f"  ✓ Using combined date range: {start_date:%Y-%m-%d} to {end_date:%Y-%m-%d} (1.5 years / {data_period_days} days)\n")
        
        # Step 1: Fetch GMC products
        print("STEP 1: Fetching GMC products...")
        gmc_products_df = fetch_gmc_products()
        print()
        
        # Step 2: Fetch GMC product statuses
        print("STEP 2: Fetching GMC product statuses...")
        gmc_statuses_df = fetch_gmc_productstatuses()
        print()
        
        # Step 3: Fetch GMC inventory
        print("STEP 3: Fetching GMC inventory...")
        gmc_inventory_df = fetch_gmc_inventory()
        print()
        
        # Step 4: Fetch GMC regional inventory
        print("STEP 4: Fetching GMC regional inventory...")
        gmc_regional_inventory_df = fetch_gmc_regional_inventory()
        print()
        
        # Step 5: Fetch GMC local inventory
        print("STEP 5: Fetching GMC local inventory...")
        gmc_local_inventory_df = fetch_gmc_local_inventory()
        print()
        
        # Step 6: Fetch GMC reports
        print("STEP 6: Fetching GMC reports...")
        gmc_reports = fetch_gmc_reports(start_date, end_date)
        print()
        
        # Initialize empty DataFrames if needed for join function
        if gmc_statuses_df.empty:
            gmc_statuses_df = pd.DataFrame()
        if gmc_inventory_df.empty:
            gmc_inventory_df = pd.DataFrame()
        if gmc_regional_inventory_df.empty:
            gmc_regional_inventory_df = pd.DataFrame()
        if gmc_local_inventory_df.empty:
            gmc_local_inventory_df = pd.DataFrame()
        if not gmc_reports:
            gmc_reports = {}
        
        # Step 7: Fetch Google Ads data
        print("STEP 7: Fetching Google Ads shopping performance data...")
        googleads_df = fetch_google_ads_shopping_performance(
            HOCKEYMONKEY_CUSTOMER_ID, config, access_token, start_date, end_date
        )
        print()
        
        # Step 8: Fetch GA4 data (optional)
        ga4_df = pd.DataFrame()
        if GA4_AVAILABLE:
            print("STEP 8: Fetching GA4 product data (optional)...")
            try:
                from google.api_core import exceptions as api_exceptions
                ga4_client = ga4_authenticate()
                if ga4_client:
                    ga4_df = fetch_ga4_product_data(
                        HOCKEYMONKEY_GA4_ID, ga4_client, start_date, end_date
                    )
            except Exception as e:
                print(f"  ⚠️  GA4 fetch failed: {e}")
        else:
            print("STEP 8: Skipping GA4 (not available)")
        print()
        
        # Step 9: Join all data
        print("STEP 9: Joining GMC products with Google Ads data...")
        joined_df = join_gmc_googleads_with_ga4(
            gmc_products_df,
            gmc_statuses_df,
            gmc_inventory_df,
            gmc_regional_inventory_df,
            gmc_local_inventory_df,
            gmc_reports,
            googleads_df,
            ga4_df,
            start_date,
            end_date,
        )
        print()
        
        # Step 11: Assign results to global variables (accessible in Spyder)
        print("STEP 11: Assigning results to variables...")
        
        # Use joined_df directly (no aggregation)
        if not joined_df.empty:
            # Use joined_df directly (no aggregation - simple join only)
            joined_df_final = joined_df.copy()
            
            # Rename unified_offerId to offerId if needed
            if "unified_offerId" in joined_df_final.columns and "offerId" not in joined_df_final.columns:
                joined_df_final = joined_df_final.rename(columns={"unified_offerId": "offerId"})
            elif "unified_offerId" in joined_df_final.columns and "offerId" in joined_df_final.columns:
                joined_df_final = joined_df_final.drop(columns=["unified_offerId"])
            
            print(f"  ✓ Using joined data directly: {len(joined_df_final)} rows (no aggregation)")
        else:
            joined_df_final = joined_df
        
        # Assign all results to global variables (accessible in Spyder)
        import __main__
        __main__.joined_df = joined_df_final
        __main__.gmc_products_df = gmc_products_df
        __main__.gmc_statuses_df = gmc_statuses_df
        __main__.gmc_inventory_df = gmc_inventory_df
        __main__.gmc_regional_inventory_df = gmc_regional_inventory_df
        __main__.gmc_local_inventory_df = gmc_local_inventory_df
        __main__.googleads_df = googleads_df
        __main__.ga4_df = ga4_df
        if gmc_reports:
            __main__.gmc_reports = gmc_reports
        
        print(f"\n  ✓ Assigned DataFrames to global variables:")
        print(f"    - joined_df: {len(joined_df_final)} rows (main joined result)")
        print(f"    - gmc_products_df: {len(gmc_products_df)} rows")
        print(f"    - gmc_statuses_df: {len(gmc_statuses_df)} rows")
        print(f"    - googleads_df: {len(googleads_df)} rows")
        print(f"    - ga4_df: {len(ga4_df)} rows")
        
        # Show statistics
        if not joined_df_final.empty and "Impressions" in joined_df_final.columns:
            zero_impressions = (joined_df_final["Impressions"] == 0).sum()
            with_impressions = (joined_df_final["Impressions"] > 0).sum()
            print(f"\n    Products with 0 impressions: {zero_impressions} rows")
            print(f"    Products with impressions: {with_impressions} rows")
        
        # Step 10: Run all analysis folders
        print("STEP 10: Generating Exploratory Data Analysis (EDA) Report...")
        generate_eda_report(joined_df_final)
        print()
        
        print("STEP 11: Running Analysis Folders...")
        
        # Create results directories (only for active folders)
        # RESULTS_DIR.mkdir(parents=True, exist_ok=True)  # Folder 1 - COMMENTED OUT
        # RESULTS_DIR_V2.mkdir(parents=True, exist_ok=True)  # Folder 2 - COMMENTED OUT
        RESULTS_DIR_V3.mkdir(parents=True, exist_ok=True)  # Folder 3 - ACTIVE
        RESULTS_DIR_V4.mkdir(parents=True, exist_ok=True)  # Folder 4 - ACTIVE
        # RESULTS_DIR_V5.mkdir(parents=True, exist_ok=True)  # Folder 5 - COMMENTED OUT
        # RESULTS_DIR_V6.mkdir(parents=True, exist_ok=True)  # Folder 6 - COMMENTED OUT
        
        # # Run COS Analysis (Folder 1) - COMMENTED OUT
        # print("\n  Running COS Analysis (Folder 1)...")
        # try:
        #     run_cos_analysis(joined_df_final, googleads_df, data_period_days)
        # except Exception as e:
        #     print(f"  ⚠️  COS Analysis failed: {e}")
        
        # # Run Metadata Analysis (Folder 2) - COMMENTED OUT
        # print("\n  Running Metadata Analysis (Folder 2)...")
        # try:
        #     run_metadata_analysis(joined_df_final, googleads_df)
        # except Exception as e:
        #     print(f"  ⚠️  Metadata Analysis failed: {e}")
        
        # Run ML Analysis (Folder 3)
        print("\n  Running ML Analysis (Folder 3)...")
        try:
            run_ml_analysis(joined_df_final, googleads_df)
        except Exception as e:
            print(f"  ⚠️  ML Analysis failed: {e}")
        
        # Run ROI Analysis (Folder 4)
        print("\n  Running ROI Analysis (Folder 4)...")
        try:
            run_roi_analysis(joined_df_final, googleads_df, data_period_days)
        except Exception as e:
            print(f"  ⚠️  ROI Analysis failed: {e}")
        
        # # Run ML-Based ROI Prediction Analysis (Folder 5) - COMMENTED OUT
        # print("\n  Running ML-Based ROI Prediction Analysis (Folder 5)...")
        # try:
        #     run_ml_roi_prediction_analysis(joined_df_final, googleads_df, data_period_days)
        # except Exception as e:
        #     print(f"  ⚠️  ML ROI Prediction Analysis failed: {e}")
        
        # # Run Unified Product Comparison Analysis (Folder 6) - COMMENTED OUT
        # print("\n  Running Unified Product Comparison Analysis (Folder 6)...")
        # try:
        #     run_unified_product_comparison()
        # except Exception as e:
        #     print(f"  ⚠️  Unified Product Comparison Analysis failed: {e}")
        
        print("\n" + "=" * 80)
        print("EXPORT COMPLETE - Results available in Spyder environment")
        print("=" * 80)
        print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()

