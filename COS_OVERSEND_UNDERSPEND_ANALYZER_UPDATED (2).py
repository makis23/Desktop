"""
COS Overspend/Underspend Analyzer
==================================
Main script for analyzing Cost of Sale (COS) and identifying overspenders and underspenders.
Uses data from Google Merchant Center (GMC), Google Ads, and GA4.

Features:
- Brand priority (Option 3: Date+Brand only) for now; product-level skipped
- Dynamic column detection
- Comprehensive logging
- Statistical analysis with multiple models
- HTML report generation
"""

import sys
import os
import json
import yaml
import pickle
import re
import html
import logging
import time
import warnings
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from collections import defaultdict

import pandas as pd
import numpy as np

# Optional imports for multivariate modeling.  If scikit‑learn is not available,
# SKLEARN_AVAILABLE will be set to False and multivariate analysis will be skipped.
try:
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression, Ridge, Lasso
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.metrics import r2_score, mean_squared_error
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    try:
        from sklearn.metrics import silhouette_score
        SILHOUETTE_AVAILABLE = True
    except ImportError:
        silhouette_score = None  # type: ignore[misc, assignment]
        SILHOUETTE_AVAILABLE = False
    SKLEARN_AVAILABLE = True
except ImportError:
    StandardScaler = None  # type: ignore[misc, assignment]
    KMeans = None  # type: ignore[misc, assignment]
    silhouette_score = None
    SILHOUETTE_AVAILABLE = False
    SKLEARN_AVAILABLE = False

# Optional imports for statistical analysis
try:
    from scipy import stats
    from scipy.optimize import curve_fit
    from scipy.stats import f as f_dist
    SCIPY_AVAILABLE = True
except ImportError:
    stats = None
    f_dist = None
    SCIPY_AVAILABLE = False
    warnings.warn("scipy not available - statistical analysis will be limited")

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score, mean_squared_error
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    warnings.warn("sklearn not available - ML analysis will be limited")

# Optional imports for GMC
try:
    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    GMC_AVAILABLE = True
except ImportError:
    GMC_AVAILABLE = False
    warnings.warn("Google API libraries not available - GMC fetching will not work")

# Optional imports for GA4
try:
    from google.analytics.data_v1beta import BetaAnalyticsDataClient
    from google.analytics.data_v1beta.types import (
        RunReportRequest, Dimension, Metric, DateRange
    )
    from google.oauth2.credentials import Credentials
    GA4_AVAILABLE = True
except ImportError:
    GA4_AVAILABLE = False
    warnings.warn("GA4 libraries not available - GA4 fetching will not work")

from typing import List  # ensure List is available for simplified Ads fetch

# Optional imports for visualization
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    warnings.warn("matplotlib not available - visualizations will not be generated")

import requests

warnings.filterwarnings('ignore')

# ============================================================================
# CONSTANTS AND CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).parent if Path(__file__).parent.exists() else Path(r"C:\Users\User\Documents\GeoStatbidPython")
RESULTS_DIR = BASE_DIR / "results" / "COS_Analysis"
CACHE_DIR = BASE_DIR / "cache"
# Cache concept: save 3 source datasets (GMC, Ads, GA4) + 2 joined stages for immediate use without fresh start.
# Joined stages: joined_base = GMC+Ads+GA4 (before rawdata margin); joined_data = joined_base + rawdata margin when available.
REPORTS_DIR = RESULTS_DIR / "Reports"
EXCEL_DIR = RESULTS_DIR / "Excel"
SAVED_COS_DIR = REPORTS_DIR / "saved_cos_results"
WHOLISTIC_SAVED_PATH = SAVED_COS_DIR / "All_Clients_Wholistic_cos_results.pkl"
WHOLISTIC_LOOKBACK_DAYS = 365  # last 1 year for wholistic analysis

# Rows with missing/empty brand are tagged with this and included in main analysis as "No brand".
UNMATCHED_BRAND_LABEL = "#N/A (Missing Brand)"

# Create directories
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
EXCEL_DIR.mkdir(parents=True, exist_ok=True)

# Configuration paths
CREDENTIALS_PATH = BASE_DIR / "credentials.json"
CONFIG_PATH = BASE_DIR / "google-ads.yaml"
GMC_CREDENTIALS = BASE_DIR / "gmc_credentials.json"

# API endpoints
TOKEN_URL = "https://accounts.google.com/o/oauth2/token"
GOOGLE_ADS_BASE = "https://googleads.googleapis.com/v19"
GMC_SCOPE = "https://www.googleapis.com/auth/content"

# Client IDs - Dictionary mapping client names to their IDs (same set as ALLCLIENTS.py).
# Order of keys = order in select menu. Add new clients here with merchant_id, customer_id, ga4_id.
CLIENT_IDS = {
    "Microscope": {"merchant_id": "9032503", "customer_id": "1317845210", "ga4_id": "332946043"},
    "Simply Seattle": {"merchant_id": "145364643", "customer_id": "2230355745", "ga4_id": "314888812"},
    "Grovemade": {"merchant_id": "112090882", "customer_id": "7628371067", "ga4_id": "316843262"},
    "HockeyMonkey": {"merchant_id": "5630726", "customer_id": "8349021709", "ga4_id": "338496321"},
    "GoalieMonkey": {"merchant_id": "6027366", "customer_id": "6278923025", "ga4_id": "314709220"},
    "BaseballMonkey": {"merchant_id": "6153786", "customer_id": "8050129282", "ga4_id": "314681190"},
    "LacrosseMonkey": {"merchant_id": "5630446", "customer_id": "8730313021", "ga4_id": "314664061"},
    "HockeyMonkey CA": {"merchant_id": "123140838", "customer_id": "7378211911", "ga4_id": "314721579"},
    "Dungarees": {"merchant_id": "1162823", "customer_id": "7768735979", "ga4_id": "321286219"},
    "TackleDirect": {"merchant_id": None, "customer_id": "2535347594", "ga4_id": "306388981"},
    "Outdoor Research": {"merchant_id": "10093030", "customer_id": "3071397038", "ga4_id": "359642707"},
    "RoyalSwimmingPools.com": {"merchant_id": "385770", "customer_id": "9744442392", "ga4_id": "333681847"},
    "Skid Steer Solutions": {"merchant_id": "100003059", "customer_id": "5299282160", "ga4_id": "347386050"},
    "MojoMotoSport": {"merchant_id": "7189068", "customer_id": "4627964051", "ga4_id": "385380170"},
    "People's Choice Beef Jerky": {"merchant_id": "100835897", "customer_id": "9100328406", "ga4_id": "320579204"},
    "Weaver Leather Supply": {"merchant_id": "11022658", "customer_id": "4247630085", "ga4_id": "316832699"},
    "123Inkjets.com": {"merchant_id": "5289177", "customer_id": "2601934797", "ga4_id": "375678135"},
    "QuickShipToner.com": {"merchant_id": "2798429", "customer_id": "8793810935", "ga4_id": "376174326"},
    "orchardvalleysupply.com": {"merchant_id": "319563374", "customer_id": "4656339546", "ga4_id": "312463414"},
    "Chantelle US": {"merchant_id": "9478567", "customer_id": "7815676732", "ga4_id": "330975747"},
    # "Adventure Wagon": former client, removed from credentials
    "ScaffoldMart": {"merchant_id": "100542550", "customer_id": "3672071092", "ga4_id": "378355568"},
    "Daniel House Club": {"merchant_id": "528306214", "customer_id": "8879181709", "ga4_id": "341449667"},
    "Revo": {"merchant_id": "134557187", "customer_id": "4680780528", "ga4_id": "325627509"},
    "Taylor Toolworks": {"merchant_id": "142439541", "customer_id": "1908446271", "ga4_id": "343877510"},
    "Weaver Livestock": {"merchant_id": "125924953", "customer_id": "4247630085", "ga4_id": "316836036"},
    "Weaver Equine": {"merchant_id": "571127580", "customer_id": "4247630085", "ga4_id": "316893385"},
    # "Burts Powersports": dead site from MojoMotoSport client, removed from credentials
    "LocalMonkey": {"merchant_id": None, "customer_id": "1038901390", "ga4_id": None},
}

# Customer IDs with limited field support (use SIMPLIFIED query)
LIMITED_FIELDS_CUSTOMERS = {
    "6278923025",  # GoalieMonkey
    "7378211911",  # HockeyMonkeyCA
    "8349021709"   # HockeyMonkeyUS
}

# One-time: clear cache for these clients so they run fresh and get new joined_data (multivariate script).
# After the clear runs once, they use cache normally.
SKIP_CACHE_ONCE_CLIENTS = ("GoalieMonkey", "HockeyMonkey", "HockeyMonkey CA")

# One-time: re-gather from start and re-cache for these clients (they may have old/broken cache).
# First run after this: script fetches GMC/Ads/GA4 fresh and rebuilds the join, then saves to cache.
# After that, a sentinel file is created so these clients use cache normally like the rest.
RE_GATHER_ONCE_CLIENTS = ("Microscope", "Simply Seattle", "Grovemade")

# Google Ads fetch: cap range and chunk to avoid MemoryError on large accounts (e.g. HockeyMonkey CA/US)
# Max range = 3.5 years; actual start may be later per client (OLDEST_DATE_BY_CLIENT or cache)
GOOGLE_ADS_MAX_DAYS = int(3.5 * 365)  # 1277 days
GOOGLE_ADS_CHUNK_DAYS = 180

# When using EDA-style fresh fetch (no cache), use per-client oldest available date (from oldest_dates_discovery.py).
# Fallback: 1 year lookback when client not in dict.
LOOKBACK_DAYS = 365  # fallback when OLDEST_DATE_BY_CLIENT has no entry
OLDEST_DATE_BY_CLIENT = {
    "Microscope": date(2023, 7, 1),
    "Simply Seattle": date(2023, 7, 1),
    "Grovemade": date(2023, 7, 1),
    "HockeyMonkey": date(2023, 7, 13),
    "GoalieMonkey": date(2023, 7, 13),
    "BaseballMonkey": date(2023, 6, 5),
    "LacrosseMonkey": date(2023, 7, 26),
    "HockeyMonkey CA": date(2023, 7, 26),
}
# Chunk size for Google Ads EDA-style fetch. 1.5 years in one request causes 500 Internal Server Error
# for HockeyMonkey, LacrosseMonkey, HockeyMonkey CA. 6 months (~186 days) works for all clients.
ADS_EDA_CHUNK_DAYS = 186  # ~6 months per chunk
OLDEST_AVAILABLE_START_DATE = date(2015, 1, 1)  # used only when use_cache=True and determining start from cache

# HTML report: exclude products with unreliable Actual COS. Thresholds are DATA-DRIVEN (computed from percentiles).
# Fallbacks when insufficient data to compute:
HTML_MIN_REVENUE_FALLBACK = 5.0  # fallback min revenue ($) when < 20 products with revenue > 0
HTML_MAX_ACTUAL_COS_FALLBACK = 500.0  # fallback max Actual COS (%) when < 20 valid values
# Percentiles used for data-driven thresholds:
HTML_MIN_REVENUE_PERCENTILE = 5  # exclude revenue below this percentile of positive revenues
HTML_MAX_ACTUAL_COS_PERCENTILE = 99  # exclude Actual COS above this percentile

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logger(name: str = "COS_OVERSEND", log_file: Optional[Path] = None) -> logging.Logger:
    """Set up logger with file and console handlers. Console output appears in Spyder (or terminal) while the script runs."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Console handler — so you see log messages in Spyder console while the script runs
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler (if log_file provided); accept str or Path
    if log_file:
        log_path = Path(log_file) if isinstance(log_file, str) else log_file
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger

# Create main logger
logger = setup_logger("COS_OVERSEND")


def _print_dataset_columns_and_samples(
    df: pd.DataFrame, name: str, file_path: Optional[Union[Path, str]] = None
) -> None:
    """Print all columns of a DataFrame with sample values. Optionally write to file."""
    sep = "=" * 70
    lines = [
        "",
        sep,
        f"  DATASET: {name}",
        f"  Rows: {len(df):,} | Columns: {len(df.columns)}",
        sep,
    ]
    if df.empty:
        lines.append("  (empty)")
        lines.append("")
    else:
        for col in df.columns:
            s = df[col]
            sample = s.dropna().head(3)
            sample_str = sample.astype(str).tolist() if len(sample) > 0 else ["(all null)"]
            lines.append(f"  • {col!r}")
            lines.append(f"      sample: {sample_str}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if file_path is not None:
        path = Path(file_path) if isinstance(file_path, str) else file_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)


def write_joined_with_rawdata_structure_report(joined_df: pd.DataFrame, client_name: str) -> Optional[Path]:
    """
    Write a .txt report with the structure of the joined dataset (GMC + Ads + GA4, with rawdata margin
    merged when available). Includes rows, columns, and sample values per column.
    Returns the report path, or None on error.
    """
    if joined_df.empty:
        return None
    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = client_name.replace(" ", "_")
        report_path = REPORTS_DIR / f"{safe_name}_Joined_With_Rawdata_Structure_{timestamp}.txt"
        sep = "=" * 70
        lines = [
            f"JOINED DATASET STRUCTURE (GMC + Ads + GA4 + Rawdata Margin) - {client_name}",
            f"Generated: {datetime.now().isoformat()}",
            "",
            "This is the structure of the dataset after joining GMC, Google Ads, and GA4,",
            "and merging per-product margin from rawdata (*_rawdata.txt) when available.",
            "",
            sep,
            f"  Rows: {len(joined_df):,} | Columns: {len(joined_df.columns)}",
            sep,
            "",
            "JOIN KEY COVERAGE (common IDs and product names)",
            "-" * 70,
        ]
        total = len(joined_df)
        n_id = 0
        def _pct(n, d):
            return (100.0 * n / d) if d else 0.0
        if "Normalized_Product_ID" in joined_df.columns:
            id_str = joined_df["Normalized_Product_ID"].astype(str).str.strip().replace(["", "nan", "none"], np.nan)
            n_id = id_str.notna().sum()
            lines.append(f"  Rows with Normalized_Product_ID (join key for rawdata): {n_id:,} ({_pct(n_id, total):.1f}%)")
        if "Normalized_Product_Name" in joined_df.columns:
            n_name = joined_df["Normalized_Product_Name"].astype(str).str.strip().replace(["", "nan", "none"], np.nan).notna().sum()
            lines.append(f"  Rows with Normalized_Product_Name (join key for GA4): {n_name:,} ({_pct(n_name, total):.1f}%)")
        if "Margin_Pct_Product" in joined_df.columns:
            n_raw = joined_df["Margin_Pct_Product"].notna().sum()
            lines.append(f"  Common IDs (joined matched rawdata on Normalized_Product_ID): {n_raw:,} ({_pct(n_raw, total):.1f}%)")
            if "Normalized_Product_ID" in joined_df.columns and n_id > 0:
                lines.append(f"  Of rows with Normalized_Product_ID present, matched rawdata: {_pct(n_raw, n_id):.1f}%")
        if "Cost_Product" in joined_df.columns:
            n_cost = joined_df["Cost_Product"].notna().sum()
            lines.append(f"  Rows with Cost_Product (COGS from rawdata): {n_cost:,} ({_pct(n_cost, total):.1f}%)")
        if "GA4 Revenue" in joined_df.columns:
            ga4_vals = pd.to_numeric(joined_df["GA4 Revenue"], errors="coerce")
            n_ga4 = (ga4_vals.notna() & (ga4_vals > 0)).sum()
            lines.append(f"  Common (GA4 match on Date+Product Name or Date): {n_ga4:,} rows with GA4 Revenue ({_pct(n_ga4, total):.1f}%)")
        lines.append("")
        lines.append(sep)
        lines.append("")
        for col in joined_df.columns:
            s = joined_df[col]
            sample = s.dropna().head(3)
            sample_str = sample.astype(str).tolist() if len(sample) > 0 else ["(all null)"]
            lines.append(f"  • {col!r}")
            lines.append(f"      sample: {sample_str}")
        lines.append("")
        # with open(report_path, "w", encoding="utf-8") as f:
        #     f.write("\n".join(lines))
        # logger.info(f"  📄 Joined + Rawdata structure report: {report_path}")
        return report_path
    except Exception as e:
        logger.warning(f"  ⚠️  Failed to write joined+rawdata structure report: {e}")
        return None


# ============================================================================
# DYNAMIC COLUMN DETECTION HELPER FUNCTIONS
# ============================================================================

def detect_product_columns(df: pd.DataFrame, source: str = "unknown") -> dict:
    """
    Dynamically detect product-related columns in a DataFrame.
    
    Returns dict with:
    - 'product_name_col': Column containing product names/titles
    - 'product_id_col': Column containing product IDs
    - 'all_candidates': List of all candidate columns found
    """
    if df.empty:
        return {'product_name_col': None, 'product_id_col': None, 'all_candidates': []}
    
    # Patterns to search for (case-insensitive)
    product_name_patterns = [
        r'product.*title', r'product.*name', r'^title$', r'^name$',
        r'item.*title', r'item.*name', r'product.*title', r'product.*name',
        r'^title$', r'^name$', r'product_title', r'product_name',
        r'item_title', r'item_name', r'brand_actual'  # Google Ads sometimes uses this
    ]
    
    product_id_patterns = [
        r'product.*id', r'item.*id', r'offer.*id', r'product_id',
        r'item_id', r'offer_id', r'sku', r'product.*item.*id'
    ]
    
    product_name_col = None
    product_id_col = None
    all_candidates = []
    
    # Search for product name column
    for col in df.columns:
        col_lower = str(col).lower()
        for pattern in product_name_patterns:
            if re.search(pattern, col_lower):
                # Check if column has non-empty values
                non_empty = df[col].notna().sum()
                if non_empty > 0:
                    all_candidates.append({
                        'column': col,
                        'type': 'product_name',
                        'non_empty': non_empty,
                        'unique': df[col].nunique(),
                        'sample': list(df[col].dropna().head(3).astype(str))
                    })
                    if product_name_col is None:  # Take first match
                        product_name_col = col
                break
    
    # Search for product ID column
    for col in df.columns:
        col_lower = str(col).lower()
        for pattern in product_id_patterns:
            if re.search(pattern, col_lower):
                non_empty = df[col].notna().sum()
                if non_empty > 0:
                    all_candidates.append({
                        'column': col,
                        'type': 'product_id',
                        'non_empty': non_empty,
                        'unique': df[col].nunique()
                    })
                    if product_id_col is None:
                        product_id_col = col
                break
    
    return {
        'product_name_col': product_name_col,
        'product_id_col': product_id_col,
        'all_candidates': all_candidates
    }


def detect_brand_columns(df: pd.DataFrame, source: str = "unknown") -> dict:
    """
    Dynamically detect brand-related columns in a DataFrame.
    
    Returns dict with:
    - 'brand_col': Column containing brand information
    - 'all_candidates': List of all candidate columns found
    """
    if df.empty:
        return {'brand_col': None, 'all_candidates': []}
    
    brand_patterns = [
        r'^brand$', r'product.*brand', r'item.*brand', r'brand.*name',
        r'manufacturer', r'maker', r'vendor'
    ]
    
    brand_col = None
    all_candidates = []
    
    for col in df.columns:
        col_lower = str(col).lower()
        for pattern in brand_patterns:
            if re.search(pattern, col_lower):
                non_empty = df[col].notna().sum()
                if non_empty > 0:
                    all_candidates.append({
                        'column': col,
                        'type': 'brand',
                        'non_empty': non_empty,
                        'unique': df[col].nunique(),
                        'sample': list(df[col].dropna().head(5).astype(str))
                    })
                    if brand_col is None:
                        brand_col = col
                break
    
    return {
        'brand_col': brand_col,
        'all_candidates': all_candidates
    }


def detect_date_columns(df: pd.DataFrame, source: str = "unknown") -> dict:
    """
    Dynamically detect date-related columns in a DataFrame.
    
    Returns dict with:
    - 'date_col': Primary date column
    - 'all_candidates': List of all candidate columns found
    """
    if df.empty:
        return {'date_col': None, 'all_candidates': []}
    
    date_patterns = [
        r'^date$', r'segments\.date', r'date.*time', r'timestamp',
        r'day', r'period', r'start.*date', r'end.*date'
    ]
    
    date_col = None
    all_candidates = []
    
    for col in df.columns:
        col_lower = str(col).lower()
        for pattern in date_patterns:
            if re.search(pattern, col_lower):
                # Check if it's actually a date-like column
                try:
                    sample = df[col].dropna().head(10)
                    if len(sample) > 0:
                        # Try to parse as date
                        pd.to_datetime(sample.iloc[0], errors='raise')
                        all_candidates.append({
                            'column': col,
                            'type': 'date',
                            'non_empty': df[col].notna().sum(),
                            'unique': df[col].nunique(),
                            'sample_dates': list(sample.head(3).astype(str))
                        })
                        if date_col is None:
                            date_col = col
                except:
                    pass
                break
    
    # Fallback: check if column name is exactly "Date"
    if date_col is None and "Date" in df.columns:
        date_col = "Date"
        all_candidates.append({
            'column': 'Date',
            'type': 'date',
            'non_empty': df['Date'].notna().sum(),
            'unique': df['Date'].nunique()
        })
    
    return {
        'date_col': date_col,
        'all_candidates': all_candidates
    }


def detect_metric_columns(df: pd.DataFrame, source: str = "unknown") -> dict:
    """
    Dynamically detect metric columns (cost, revenue, clicks, etc.) in a DataFrame.
    
    Returns dict with metric column names by category.
    """
    if df.empty:
        return {
            'cost_cols': [],
            'revenue_cols': [],
            'click_cols': [],
            'conversion_cols': [],
            'impression_cols': [],
            'all_metrics': []
        }
    
    cost_patterns = [r'cost', r'spend', r'expense', r'price.*cost']
    revenue_patterns = [r'revenue', r'sales', r'conversion.*value', r'value.*usd']
    click_patterns = [r'click', r'ctr']
    conversion_patterns = [r'conversion', r'purchase', r'purchases']
    impression_patterns = [r'impression', r'view', r'views']
    
    metrics = {
        'cost_cols': [],
        'revenue_cols': [],
        'click_cols': [],
        'conversion_cols': [],
        'impression_cols': [],
        'all_metrics': []
    }
    
    for col in df.columns:
        col_lower = str(col).lower()
        
        # Check each category
        for pattern in cost_patterns:
            if re.search(pattern, col_lower):
                metrics['cost_cols'].append(col)
                metrics['all_metrics'].append({'column': col, 'type': 'cost'})
                break
        
        for pattern in revenue_patterns:
            if re.search(pattern, col_lower):
                metrics['revenue_cols'].append(col)
                metrics['all_metrics'].append({'column': col, 'type': 'revenue'})
                break
        
        for pattern in click_patterns:
            if re.search(pattern, col_lower):
                metrics['click_cols'].append(col)
                metrics['all_metrics'].append({'column': col, 'type': 'click'})
                break
        
        for pattern in conversion_patterns:
            if re.search(pattern, col_lower):
                metrics['conversion_cols'].append(col)
                metrics['all_metrics'].append({'column': col, 'type': 'conversion'})
                break
        
        for pattern in impression_patterns:
            if re.search(pattern, col_lower):
                metrics['impression_cols'].append(col)
                metrics['all_metrics'].append({'column': col, 'type': 'impression'})
                break
    
    return metrics


def log_data_source_columns(df: pd.DataFrame, source_name: str, logger):
    """
    Comprehensive logging of all columns in a data source.
    This is like an EDA - shows what we have before making assumptions.
    """
    logger.info("  " + "="*80)
    logger.info(f"  📊 DATA SOURCE COLUMN ANALYSIS: {source_name}")
    logger.info("  " + "="*80)
    
    if df.empty:
        logger.warning(f"  ⚠️  {source_name} DataFrame is EMPTY")
        return
    
    logger.info(f"  📋 BASIC INFO:")
    logger.info(f"     • Total rows: {len(df):,}")
    logger.info(f"     • Total columns: {len(df.columns)}")
    logger.info(f"  ")
    
    logger.info(f"  📋 ALL COLUMNS ({len(df.columns)} total):")
    for i, col in enumerate(df.columns, 1):
        dtype = df[col].dtype
        non_null = df[col].notna().sum()
        null_count = df[col].isna().sum()
        unique_count = df[col].nunique()
        
        logger.info(f"     {i:3d}. '{col}'")
        logger.info(f"         • Data type: {dtype}")
        logger.info(f"         • Non-null: {non_null:,} ({non_null/len(df)*100:.1f}%)")
        logger.info(f"         • Null: {null_count:,} ({null_count/len(df)*100:.1f}%)")
        logger.info(f"         • Unique values: {unique_count:,}")
        
        # Show sample values for non-numeric columns
        if dtype == 'object' and non_null > 0:
            sample = df[col].dropna().head(3).astype(str).tolist()
            logger.info(f"         • Sample values: {sample}")
        elif pd.api.types.is_numeric_dtype(dtype) and non_null > 0:
            min_val = df[col].min()
            max_val = df[col].max()
            mean_val = df[col].mean()
            logger.info(f"         • Range: {min_val:.2f} to {max_val:.2f} (mean: {mean_val:.2f})")
        logger.info(f"  ")
    
    # Now detect key columns
    logger.info(f"  " + "="*80)
    logger.info(f"  🔍 DETECTED KEY COLUMNS:")
    logger.info(f"  " + "="*80)
    
    # Detect product columns
    product_info = detect_product_columns(df, source_name)
    logger.info(f"  📦 PRODUCT COLUMNS:")
    if product_info['product_name_col']:
        logger.info(f"     ✅ Product Name/Title: '{product_info['product_name_col']}'")
        logger.info(f"        • Non-empty: {df[product_info['product_name_col']].notna().sum():,}")
        logger.info(f"        • Unique: {df[product_info['product_name_col']].nunique():,}")
    else:
        logger.warning(f"     ❌ No product name/title column detected")
    
    if product_info['product_id_col']:
        logger.info(f"     ✅ Product ID: '{product_info['product_id_col']}'")
    else:
        logger.info(f"     ℹ️  No product ID column detected")
    
    if product_info['all_candidates']:
        logger.info(f"     📋 All product-related candidates found:")
        for cand in product_info['all_candidates']:
            logger.info(f"        • '{cand['column']}' ({cand['type']}): {cand['non_empty']:,} non-empty, {cand['unique']:,} unique")
    
    # Detect brand columns
    brand_info = detect_brand_columns(df, source_name)
    logger.info(f"  ")
    logger.info(f"  🏷️  BRAND COLUMNS:")
    if brand_info['brand_col']:
        logger.info(f"     ✅ Brand: '{brand_info['brand_col']}'")
        logger.info(f"        • Non-empty: {df[brand_info['brand_col']].notna().sum():,}")
        logger.info(f"        • Unique: {df[brand_info['brand_col']].nunique():,}")
        sample_brands = list(df[brand_info['brand_col']].dropna().head(5).astype(str))
        logger.info(f"        • Sample: {sample_brands}")
    else:
        logger.warning(f"     ❌ No brand column detected")
    
    if brand_info['all_candidates']:
        logger.info(f"     📋 All brand-related candidates found:")
        for cand in brand_info['all_candidates']:
            logger.info(f"        • '{cand['column']}': {cand['non_empty']:,} non-empty, {cand['unique']:,} unique")
    
    # Detect date columns
    date_info = detect_date_columns(df, source_name)
    logger.info(f"  ")
    logger.info(f"  📅 DATE COLUMNS:")
    if date_info['date_col']:
        logger.info(f"     ✅ Date: '{date_info['date_col']}'")
        logger.info(f"        • Non-empty: {df[date_info['date_col']].notna().sum():,}")
        logger.info(f"        • Unique: {df[date_info['date_col']].nunique():,}")
        if df[date_info['date_col']].notna().sum() > 0:
            date_range = f"{df[date_info['date_col']].min()} to {df[date_info['date_col']].max()}"
            logger.info(f"        • Range: {date_range}")
    else:
        logger.warning(f"     ❌ No date column detected")
    
    # Detect metric columns
    metrics_info = detect_metric_columns(df, source_name)
    logger.info(f"  ")
    logger.info(f"  📊 METRIC COLUMNS:")
    if metrics_info['cost_cols']:
        logger.info(f"     ✅ Cost columns: {metrics_info['cost_cols']}")
    if metrics_info['revenue_cols']:
        logger.info(f"     ✅ Revenue columns: {metrics_info['revenue_cols']}")
    if metrics_info['click_cols']:
        logger.info(f"     ✅ Click columns: {metrics_info['click_cols']}")
    if metrics_info['conversion_cols']:
        logger.info(f"     ✅ Conversion columns: {metrics_info['conversion_cols']}")
    if metrics_info['impression_cols']:
        logger.info(f"     ✅ Impression columns: {metrics_info['impression_cols']}")
    
    if not any([metrics_info['cost_cols'], metrics_info['revenue_cols'], 
                metrics_info['click_cols'], metrics_info['conversion_cols'], 
                metrics_info['impression_cols']]):
        logger.warning(f"     ❌ No metric columns detected")
    
    logger.info("  " + "="*80)
    
    return {
        'product': product_info,
        'brand': brand_info,
        'date': date_info,
        'metrics': metrics_info
    }


def log_product_name_overlap(
    gmc_df: pd.DataFrame,
    googleads_df: pd.DataFrame,
    ga4_df: pd.DataFrame,
    client_label: str = "Unknown",
) -> None:
    """
    Compute and log the number of common product names between GA4 and the other two
    datasets (GMC and Google Ads). Uses normalized product names (lowercase, stripped).
    """
    logger.info("  " + "="*80)
    logger.info(f"  📊 PRODUCT NAME OVERLAP: GA4 vs GMC & Google Ads — {client_label}")
    logger.info("  " + "="*80)

    def _normalize_and_unique(df: pd.DataFrame, col: Optional[str]) -> set:
        """Extract unique normalized product names from a column."""
        if df is None or df.empty or col is None or col not in df.columns:
            return set()
        vals = df[col].astype(str).str.strip().str.lower()
        vals = vals.replace(["", "nan", "none"], pd.NA).dropna()
        return set(vals.unique())

    # GA4 product name column
    ga4_pn_col = None
    for c in ["Product Name", "itemName", "product_name"]:
        if ga4_df is not None and not ga4_df.empty and c in ga4_df.columns:
            ga4_pn_col = c
            break
    if ga4_pn_col is None and ga4_df is not None and not ga4_df.empty:
        pinfo = detect_product_columns(ga4_df, "GA4")
        ga4_pn_col = pinfo.get("product_name_col")

    ga4_names = _normalize_and_unique(ga4_df, ga4_pn_col) if ga4_df is not None and not ga4_df.empty else set()

    # GMC product name column
    gmc_pn_col = None
    for c in ["title", "Title", "product.title", "product_title"]:
        if gmc_df is not None and not gmc_df.empty and c in gmc_df.columns:
            gmc_pn_col = c
            break
    if gmc_pn_col is None and gmc_df is not None and not gmc_df.empty:
        pinfo = detect_product_columns(gmc_df, "GMC")
        gmc_pn_col = pinfo.get("product_name_col")

    gmc_names = _normalize_and_unique(gmc_df, gmc_pn_col) if gmc_df is not None and not gmc_df.empty else set()

    # Google Ads product name column
    ads_pn_col = None
    for c in ["Product Title", "Product Name", "product_title", "product_name"]:
        if googleads_df is not None and not googleads_df.empty and c in googleads_df.columns:
            ads_pn_col = c
            break
    if ads_pn_col is None and googleads_df is not None and not googleads_df.empty:
        pinfo = detect_product_columns(googleads_df, "Google Ads")
        ads_pn_col = pinfo.get("product_name_col")

    ads_names = _normalize_and_unique(googleads_df, ads_pn_col) if googleads_df is not None and not googleads_df.empty else set()

    # Compute overlaps
    ga4_gmc_common = ga4_names & gmc_names if ga4_names and gmc_names else set()
    ga4_ads_common = ga4_names & ads_names if ga4_names and ads_names else set()
    gmc_ads_joined = gmc_names | ads_names
    ga4_joined_common = ga4_names & gmc_ads_joined if ga4_names and gmc_ads_joined else set()

    # Log results
    logger.info(f"  📋 Unique product names (normalized):")
    logger.info(f"     • GA4:        {len(ga4_names):,}")
    logger.info(f"     • GMC:        {len(gmc_names):,}")
    logger.info(f"     • Google Ads: {len(ads_names):,}")
    logger.info(f"     • GMC ∪ Ads (joined): {len(gmc_ads_joined):,}")
    logger.info(f"  ")
    logger.info(f"  🔗 Common product names (GA4 ∩ other):")
    logger.info(f"     • GA4 ∩ GMC:        {len(ga4_gmc_common):,}  ({100*len(ga4_gmc_common)/len(ga4_names):.1f}% of GA4)" if ga4_names else "     • GA4 ∩ GMC:        N/A (GA4 empty)")
    logger.info(f"     • GA4 ∩ Google Ads: {len(ga4_ads_common):,}  ({100*len(ga4_ads_common)/len(ga4_names):.1f}% of GA4)" if ga4_names else "     • GA4 ∩ Google Ads: N/A (GA4 empty)")
    logger.info(f"     • GA4 ∩ (GMC ∪ Ads): {len(ga4_joined_common):,}  ({100*len(ga4_joined_common)/len(ga4_names):.1f}% of GA4)" if ga4_names else "     • GA4 ∩ (GMC ∪ Ads): N/A (GA4 empty)")
    logger.info("  " + "="*80)


def generate_pre_join_eda_report(
    gmc_df: pd.DataFrame,
    googleads_df: pd.DataFrame,
    ga4_df: pd.DataFrame,
    client_label: str = "Unknown",
    output_dir: Optional[Path] = None,
    googleads_diagnostics: Optional[Dict[str, Any]] = None
) -> Path:
    """
    Generate comprehensive EDA report for all 3 data sources before joining.
    
    This helps verify what data was actually downloaded from each source.
    
    Args:
        gmc_df: GMC products DataFrame
        googleads_df: Google Ads performance DataFrame
        ga4_df: GA4 revenue DataFrame
        client_label: Client name
        output_dir: Output directory (defaults to REPORTS_DIR)
    
    Returns:
        Path to generated EDA report file
    """
    if output_dir is None:
        output_dir = REPORTS_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"{client_label.replace(' ', '_')}_Pre_Join_EDA_{timestamp}.txt"
    
    logger.info("  " + "="*80)
    logger.info(f"  📊 GENERATING PRE-JOIN EDA REPORT: {client_label}")
    logger.info("  " + "="*80)
    
    report_lines = []
    report_lines.append("="*80)
    report_lines.append(f"PRE-JOIN EXPLORATORY DATA ANALYSIS (EDA) REPORT")
    report_lines.append(f"Client: {client_label}")
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("="*80)
    report_lines.append("")
    report_lines.append("This report analyzes the 3 data sources BEFORE joining:")
    report_lines.append("  1. GMC (Google Merchant Center) Products")
    report_lines.append("  2. Google Ads Shopping Performance")
    report_lines.append("  3. GA4 (Google Analytics 4) Product Revenue")
    report_lines.append("")
    report_lines.append("="*80)
    report_lines.append("")
    
    # ========================================================================
    # 1. GMC PRODUCTS ANALYSIS
    # ========================================================================
    report_lines.append("="*80)
    report_lines.append("1. GMC (Google Merchant Center) PRODUCTS")
    report_lines.append("="*80)
    report_lines.append("")
    
    if gmc_df.empty:
        report_lines.append("  ❌ GMC DataFrame is EMPTY")

        # Explain how GA4 revenue is used in the COS pipeline
        report_lines.append("")
        report_lines.append("  ℹ️  GA4 revenue is downloaded but is not joined directly into the main dataset.")
        report_lines.append("  Instead, GA4 revenue values are used to override the Ads conversion value on a per-product basis without reducing the data.")
        report_lines.append("  Revenue for each row is calculated as follows (in priority order):")
        report_lines.append("    1. Ads Conversion Value (USD), if present.")
        report_lines.append("    2. Price × Conversions (approximate), when Ads conversion value is missing and price and conversions are available.")
        report_lines.append("    3. GA4 Revenue override, applied only when GA4 has matching product/date information; no rows are dropped.")
        report_lines.append("    4. Estimated revenue is not used; only join/override and Price × Conversions. Products without revenue for Actual COS are excluded from display unless they have Target COS.")
        report_lines.append("  The column 'Revenue Source' in the joined data indicates which method was used for each row.")
    else:
        report_lines.append(f"  ✅ GMC DataFrame: {len(gmc_df):,} rows, {len(gmc_df.columns)} columns")
        report_lines.append("")
        
        # Basic info
        report_lines.append("  📋 BASIC INFORMATION:")
        report_lines.append(f"     • Total products: {len(gmc_df):,}")
        report_lines.append(f"     • Total columns: {len(gmc_df.columns)}")
        report_lines.append("")
        
        # All columns
        report_lines.append("  📋 ALL COLUMNS:")
        for i, col in enumerate(gmc_df.columns, 1):
            dtype = gmc_df[col].dtype
            non_null = gmc_df[col].notna().sum()
            null_count = gmc_df[col].isna().sum()
            unique_count = gmc_df[col].nunique()
            
            report_lines.append(f"     {i:3d}. '{col}'")
            report_lines.append(f"         • Data type: {dtype}")
            report_lines.append(f"         • Non-null: {non_null:,} ({non_null/len(gmc_df)*100:.1f}%)")
            report_lines.append(f"         • Null: {null_count:,} ({null_count/len(gmc_df)*100:.1f}%)")
            report_lines.append(f"         • Unique values: {unique_count:,}")
            
            # Coverage and sample/range
            if pd.api.types.is_numeric_dtype(dtype) and non_null > 0:
                s = pd.to_numeric(gmc_df[col], errors="coerce")
                non_zero = int((s.fillna(0) != 0).sum())
                report_lines.append(f"         • Coverage (non-zero): {non_zero:,} ({100.0 * non_zero / len(gmc_df):.1f}%)")
                min_val = gmc_df[col].min()
                max_val = gmc_df[col].max()
                mean_val = gmc_df[col].mean()
                report_lines.append(f"         • Range: {min_val:.2f} to {max_val:.2f} (mean: {mean_val:.2f})")
            elif dtype == 'object' and non_null > 0:
                blank = (gmc_df[col].isna() | gmc_df[col].astype(str).str.strip().isin(["", "nan", "None"])).sum()
                non_blank = len(gmc_df) - int(blank)
                report_lines.append(f"         • Coverage (non-blank): {non_blank:,} ({100.0 * non_blank / len(gmc_df):.1f}%)")
                sample = gmc_df[col].dropna().head(3).astype(str).tolist()
                report_lines.append(f"         • Sample: {sample}")
            report_lines.append("")
        
        # Detected key columns
        gmc_product_info = detect_product_columns(gmc_df, "GMC")
        gmc_brand_info = detect_brand_columns(gmc_df, "GMC")
        gmc_date_info = detect_date_columns(gmc_df, "GMC")
        
        report_lines.append("  🔍 DETECTED KEY COLUMNS:")
        report_lines.append("")
        
        report_lines.append("  📦 PRODUCT COLUMNS:")
        if gmc_product_info['product_name_col']:
            report_lines.append(f"     ✅ Product Name/Title: '{gmc_product_info['product_name_col']}'")
            report_lines.append(f"        • Non-empty: {gmc_df[gmc_product_info['product_name_col']].notna().sum():,}")
            report_lines.append(f"        • Unique: {gmc_df[gmc_product_info['product_name_col']].nunique():,}")
        else:
            report_lines.append("     ❌ No product name/title column detected")
        
        if gmc_product_info['product_id_col']:
            report_lines.append(f"     ✅ Product ID: '{gmc_product_info['product_id_col']}'")
        else:
            report_lines.append("     ℹ️  No product ID column detected")
        report_lines.append("")
        
        report_lines.append("  🏷️  BRAND COLUMNS:")
        if gmc_brand_info['brand_col']:
            report_lines.append(f"     ✅ Brand: '{gmc_brand_info['brand_col']}'")
            report_lines.append(f"        • Non-empty: {gmc_df[gmc_brand_info['brand_col']].notna().sum():,}")
            report_lines.append(f"        • Unique brands: {gmc_df[gmc_brand_info['brand_col']].nunique():,}")
            if gmc_df[gmc_brand_info['brand_col']].notna().sum() > 0:
                sample_brands = list(gmc_df[gmc_brand_info['brand_col']].dropna().head(10).astype(str))
                report_lines.append(f"        • Sample brands: {sample_brands}")
        else:
            report_lines.append("     ❌ No brand column detected")
        report_lines.append("")
        
        report_lines.append("  📅 DATE COLUMNS:")
        if gmc_date_info['date_col']:
            report_lines.append(f"     ✅ Date: '{gmc_date_info['date_col']}'")
            report_lines.append(f"        • Non-empty: {gmc_df[gmc_date_info['date_col']].notna().sum():,}")
        else:
            report_lines.append("     ℹ️  No date column (expected - GMC products don't have dates)")
        report_lines.append("")
        # GMC costOfGoodsSold (P1 #10); flattened GMC uses costOfGoodsSold.value
        cog_col = next((c for c in gmc_df.columns if str(c) in ("costOfGoodsSold", "costOfGoodsSold.value") or "cost_of_goods_sold" in str(c).lower()), None)
        has_cogs = False
        if cog_col is not None:
            has_cogs = (gmc_df[cog_col].notna() & (pd.to_numeric(gmc_df[cog_col], errors="coerce").fillna(0) > 0)).any()
        report_lines.append("  💰 GMC costOfGoodsSold:")
        report_lines.append(f"     • GMC has costOfGoodsSold: {'Yes' if has_cogs else 'No'}")
        report_lines.append("")
    
    # ========================================================================
    # 2. GOOGLE ADS ANALYSIS
    # ========================================================================
    report_lines.append("="*80)
    report_lines.append("2. GOOGLE ADS SHOPPING PERFORMANCE")
    report_lines.append("="*80)
    report_lines.append("")
    
    if googleads_df.empty:
        report_lines.append("  ❌ Google Ads DataFrame is EMPTY")
        diag_empty = (googleads_diagnostics or {}) if isinstance(googleads_diagnostics, dict) else {}
        if diag_empty:
            report_lines.append(f"     • Query type: {diag_empty.get('query_type') or 'N/A'}")
            if diag_empty.get("is_limited_fields_account"):
                report_lines.append("     • is_limited_fields_account: True")
            report_lines.append("     (Shopping returned 0 rows and campaign/customer fallbacks did not yield data.)")
        report_lines.append("")
    else:
        report_lines.append(f"  ✅ Google Ads DataFrame: {len(googleads_df):,} rows, {len(googleads_df.columns)} columns")
        report_lines.append("")
        
        # Basic info
        report_lines.append("  📋 BASIC INFORMATION:")
        report_lines.append(f"     • Total rows: {len(googleads_df):,}")
        report_lines.append(f"     • Total columns: {len(googleads_df.columns)}")
        report_lines.append("")
        
        # All columns
        report_lines.append("  📋 ALL COLUMNS:")
        for i, col in enumerate(googleads_df.columns, 1):
            dtype = googleads_df[col].dtype
            non_null = googleads_df[col].notna().sum()
            null_count = googleads_df[col].isna().sum()
            unique_count = googleads_df[col].nunique()
            
            report_lines.append(f"     {i:3d}. '{col}'")
            report_lines.append(f"         • Data type: {dtype}")
            report_lines.append(f"         • Non-null: {non_null:,} ({non_null/len(googleads_df)*100:.1f}%)")
            report_lines.append(f"         • Null: {null_count:,} ({null_count/len(googleads_df)*100:.1f}%)")
            report_lines.append(f"         • Unique values: {unique_count:,}")
            
            # Coverage and sample/range
            if pd.api.types.is_numeric_dtype(dtype) and non_null > 0:
                s = pd.to_numeric(googleads_df[col], errors="coerce")
                non_zero = int((s.fillna(0) != 0).sum())
                report_lines.append(f"         • Coverage (non-zero): {non_zero:,} ({100.0 * non_zero / len(googleads_df):.1f}%)")
                min_val = googleads_df[col].min()
                max_val = googleads_df[col].max()
                mean_val = googleads_df[col].mean()
                report_lines.append(f"         • Range: {min_val:.2f} to {max_val:.2f} (mean: {mean_val:.2f})")
            elif dtype == 'object' and non_null > 0:
                blank = (googleads_df[col].isna() | googleads_df[col].astype(str).str.strip().isin(["", "nan", "None"])).sum()
                non_blank = len(googleads_df) - int(blank)
                report_lines.append(f"         • Coverage (non-blank): {non_blank:,} ({100.0 * non_blank / len(googleads_df):.1f}%)")
                sample = googleads_df[col].dropna().head(3).astype(str).tolist()
                report_lines.append(f"         • Sample: {sample}")
            report_lines.append("")
        
        # Detected key columns
        googleads_product_info = detect_product_columns(googleads_df, "Google Ads")
        googleads_date_info = detect_date_columns(googleads_df, "Google Ads")
        googleads_metrics_info = detect_metric_columns(googleads_df, "Google Ads")
        
        report_lines.append("  🔍 DETECTED KEY COLUMNS:")
        report_lines.append("")
        
        report_lines.append("  📦 PRODUCT COLUMNS:")
        if googleads_product_info['product_name_col']:
            pn_col = googleads_product_info['product_name_col']
            non_empty = googleads_df[pn_col].notna().sum()
            pn_check = googleads_df[pn_col].astype(str).str.strip()
            non_empty_str = (pn_check != "").sum()
            unique_products = googleads_df[pn_col].nunique()
            
            report_lines.append(f"     ✅ Product Name/Title: '{pn_col}'")
            report_lines.append(f"        • Non-null: {non_empty:,}")
            report_lines.append(f"        • Non-empty strings: {non_empty_str:,}")
            report_lines.append(f"        • Unique products: {unique_products:,}")
            
            if non_empty_str > 0:
                sample_products = list(googleads_df[pn_col].dropna().head(5).astype(str))
                report_lines.append(f"        • Sample products: {sample_products}")
            else:
                report_lines.append("        ⚠️  WARNING: Product names are all empty!")
        else:
            report_lines.append("     ❌ No product name/title column detected")
        report_lines.append("")
        
        report_lines.append("  📅 DATE COLUMNS:")
        if googleads_date_info['date_col']:
            date_col = googleads_date_info['date_col']
            report_lines.append(f"     ✅ Date: '{date_col}'")
            report_lines.append(f"        • Non-empty: {googleads_df[date_col].notna().sum():,}")
            report_lines.append(f"        • Unique dates: {googleads_df[date_col].nunique():,}")
            if googleads_df[date_col].notna().sum() > 0:
                date_range = f"{googleads_df[date_col].min()} to {googleads_df[date_col].max()}"
                report_lines.append(f"        • Date range: {date_range}")
        else:
            report_lines.append("     ❌ No date column detected")
        report_lines.append("")
        
        # Query type, fetch diagnostics, and key column presence (P1 #12)
        diag = (googleads_diagnostics or {}) if isinstance(googleads_diagnostics, dict) else {}
        qtype = str(diag.get("query_type") or "not available")
        report_lines.append("  📡 QUERY TYPE AND KEY COLUMNS:")
        report_lines.append(f"     • Query type: {qtype}")
        # Surface fetch path: LIMITED_FIELDS, fallbacks, built_from
        if diag.get("is_limited_fields_account"):
            report_lines.append(f"     • is_limited_fields_account: True")
        if diag.get("query_switched"):
            report_lines.append(f"     • query_switched: True ({diag.get('switch_reason') or 'N/A'})")
        if diag.get("campaign_fallback_applied"):
            report_lines.append(f"     • campaign_fallback_applied: True (cost_total=${float(diag.get('campaign_fallback_cost_total') or 0):,.2f})")
            if diag.get("campaign_fallback_unfiltered"):
                report_lines.append(f"     • campaign_fallback_unfiltered: True (all campaign types)")
        if diag.get("customer_fallback_applied"):
            report_lines.append(f"     • customer_fallback_applied: True (cost_total=${float(diag.get('customer_fallback_cost_total') or 0):,.2f})")
        if diag.get("built_from_campaign_fallback"):
            report_lines.append(f"     • built_from_campaign_fallback: True (Shopping returned 0 rows)")
            if diag.get("built_from_campaign_unfiltered"):
                report_lines.append(f"     • built_from_campaign_unfiltered: True")
        if diag.get("built_from_customer_fallback"):
            report_lines.append(f"     • built_from_customer_fallback: True (Shopping returned 0 rows)")
        pid_ok = "Product Item ID" in googleads_df.columns and (googleads_df["Product Item ID"].astype(str).str.strip() != "").any()
        pt_ok = "Product Title" in googleads_df.columns and (googleads_df["Product Title"].astype(str).str.strip() != "").any()
        cost_ok = "Cost (USD)" in googleads_df.columns and (pd.to_numeric(googleads_df["Cost (USD)"], errors="coerce") > 0).any()
        conv_ok = "Conversion Value (USD)" in googleads_df.columns and (pd.to_numeric(googleads_df["Conversion Value (USD)"], errors="coerce") > 0).any()
        report_lines.append(f"     • Product Item ID: {'present' if pid_ok else 'empty'}")
        report_lines.append(f"     • Product Title: {'present' if pt_ok else 'empty'}")
        report_lines.append(f"     • Cost (USD): {'present' if cost_ok else 'empty'}")
        report_lines.append(f"     • Conversion Value (USD): {'present' if conv_ok else 'empty'}")
        report_lines.append("")
        
        # COS impact: when both Cost and Conversion Value are all zero, models and Actual COS will be empty
        if not cost_ok and not conv_ok:
            report_lines.append("  ⚠️  COS IMPACT (Google Ads):")
            report_lines.append("     Cost (USD) and Conversion Value (USD) are ALL ZERO (or missing).")
            report_lines.append("     The COS pipeline cannot fit spend–revenue models; Statistical Methods will show")
            report_lines.append("     'Brands with Selected Models: 0' and 'N/A Actual COS'. Check: Google Ads query,")
            report_lines.append("     date range, Shopping campaign structure, and cache (use fresh fetch or a cache")
            report_lines.append("     from a run that had non-zero Ads). Product Title with 1 unique is OK: we use")
            report_lines.append("     Option 3 (Date+Brand); the blocker is zero spend/revenue from Ads.")
            report_lines.append("")
        
        report_lines.append("  📊 METRIC COLUMNS:")
        n_ads = len(googleads_df)
        if googleads_metrics_info['cost_cols']:
            cost_col = googleads_metrics_info['cost_cols'][0]
            s_cost = pd.to_numeric(googleads_df[cost_col], errors='coerce')
            total_cost = s_cost.sum()
            nz_cost = int((s_cost > 0).sum())
            report_lines.append(f"     ✅ Cost: '{cost_col}'")
            report_lines.append(f"        • Total cost: ${total_cost:,.2f}")
            report_lines.append(f"        • Non-zero rows: {nz_cost:,} | Coverage: {100.0 * nz_cost / n_ads:.2f}%")
        
        if googleads_metrics_info['revenue_cols']:
            rev_col = googleads_metrics_info['revenue_cols'][0]
            s_rev = pd.to_numeric(googleads_df[rev_col], errors='coerce')
            total_rev = s_rev.sum()
            nz_rev = int((s_rev > 0).sum())
            report_lines.append(f"     ✅ Revenue: '{rev_col}'")
            report_lines.append(f"        • Total revenue: ${total_rev:,.2f}")
            report_lines.append(f"        • Non-zero rows: {nz_rev:,} | Coverage: {100.0 * nz_rev / n_ads:.2f}%")
        
        if "Conversions" in googleads_df.columns:
            s_conv = pd.to_numeric(googleads_df["Conversions"], errors='coerce')
            total_conv = s_conv.sum()
            nz_conv = int((s_conv > 0).sum())
            report_lines.append(f"     ✅ Conversions: 'Conversions'")
            report_lines.append(f"        • Total conversions: {total_conv:,.2f}")
            report_lines.append(f"        • Non-zero rows: {nz_conv:,} | Coverage: {100.0 * nz_conv / n_ads:.2f}%")
        
        if googleads_metrics_info['click_cols']:
            click_col = googleads_metrics_info['click_cols'][0]
            s_clicks = pd.to_numeric(googleads_df[click_col], errors='coerce')
            total_clicks = s_clicks.sum()
            nz_clicks = int((s_clicks > 0).sum())
            report_lines.append(f"     ✅ Clicks: '{click_col}'")
            report_lines.append(f"        • Total clicks: {total_clicks:,.0f}")
            report_lines.append(f"        • Non-zero rows: {nz_clicks:,} | Coverage: {100.0 * nz_clicks / n_ads:.2f}%")
        report_lines.append("")
    
    # ========================================================================
    # 3. GA4 ANALYSIS
    # ========================================================================
    report_lines.append("="*80)
    report_lines.append("3. GA4 (Google Analytics 4) PRODUCT REVENUE")
    report_lines.append("="*80)
    report_lines.append("")
    
    if ga4_df.empty:
        report_lines.append("  ❌ GA4 DataFrame is EMPTY")
        report_lines.append("")
    else:
        report_lines.append(f"  ✅ GA4 DataFrame: {len(ga4_df):,} rows, {len(ga4_df.columns)} columns")
        report_lines.append("")
        
        # Basic info
        report_lines.append("  📋 BASIC INFORMATION:")
        report_lines.append(f"     • Total rows: {len(ga4_df):,}")
        report_lines.append(f"     • Total columns: {len(ga4_df.columns)}")
        report_lines.append("")
        
        # All columns
        report_lines.append("  📋 ALL COLUMNS:")
        for i, col in enumerate(ga4_df.columns, 1):
            dtype = ga4_df[col].dtype
            non_null = ga4_df[col].notna().sum()
            null_count = ga4_df[col].isna().sum()
            unique_count = ga4_df[col].nunique()
            
            report_lines.append(f"     {i:3d}. '{col}'")
            report_lines.append(f"         • Data type: {dtype}")
            report_lines.append(f"         • Non-null: {non_null:,} ({non_null/len(ga4_df)*100:.1f}%)")
            report_lines.append(f"         • Null: {null_count:,} ({null_count/len(ga4_df)*100:.1f}%)")
            report_lines.append(f"         • Unique values: {unique_count:,}")
            
            # Coverage and sample/range
            if pd.api.types.is_numeric_dtype(dtype) and non_null > 0:
                s = pd.to_numeric(ga4_df[col], errors="coerce")
                non_zero = int((s.fillna(0) != 0).sum())
                report_lines.append(f"         • Coverage (non-zero): {non_zero:,} ({100.0 * non_zero / len(ga4_df):.1f}%)")
                min_val = ga4_df[col].min()
                max_val = ga4_df[col].max()
                mean_val = ga4_df[col].mean()
                report_lines.append(f"         • Range: {min_val:.2f} to {max_val:.2f} (mean: {mean_val:.2f})")
            elif dtype == 'object' and non_null > 0:
                blank = (ga4_df[col].isna() | ga4_df[col].astype(str).str.strip().isin(["", "nan", "None"])).sum()
                non_blank = len(ga4_df) - int(blank)
                report_lines.append(f"         • Coverage (non-blank): {non_blank:,} ({100.0 * non_blank / len(ga4_df):.1f}%)")
                sample = ga4_df[col].dropna().head(3).astype(str).tolist()
                report_lines.append(f"         • Sample: {sample}")
            report_lines.append("")
        
        # Detected key columns
        ga4_product_info = detect_product_columns(ga4_df, "GA4")
        ga4_date_info = detect_date_columns(ga4_df, "GA4")
        ga4_metrics_info = detect_metric_columns(ga4_df, "GA4")
        
        report_lines.append("  🔍 DETECTED KEY COLUMNS:")
        report_lines.append("")
        
        report_lines.append("  📦 PRODUCT COLUMNS:")
        if ga4_product_info['product_name_col']:
            pn_col = ga4_product_info['product_name_col']
            non_empty = ga4_df[pn_col].notna().sum()
            unique_products = ga4_df[pn_col].nunique()
            
            report_lines.append(f"     ✅ Product Name: '{pn_col}'")
            report_lines.append(f"        • Non-empty: {non_empty:,}")
            report_lines.append(f"        • Unique products: {unique_products:,}")
            
            if non_empty > 0:
                sample_products = list(ga4_df[pn_col].dropna().head(5).astype(str))
                report_lines.append(f"        • Sample products: {sample_products}")
        else:
            report_lines.append("     ⚠️  No product name column (date-only data)")
        report_lines.append("")
        
        report_lines.append("  📅 DATE COLUMNS:")
        if ga4_date_info['date_col']:
            date_col = ga4_date_info['date_col']
            report_lines.append(f"     ✅ Date: '{date_col}'")
            report_lines.append(f"        • Non-empty: {ga4_df[date_col].notna().sum():,}")
            report_lines.append(f"        • Unique dates: {ga4_df[date_col].nunique():,}")
            if ga4_df[date_col].notna().sum() > 0:
                date_range = f"{ga4_df[date_col].min()} to {ga4_df[date_col].max()}"
                report_lines.append(f"        • Date range: {date_range}")
        else:
            report_lines.append("     ❌ No date column detected")
        report_lines.append("")
        
        report_lines.append("  📊 METRIC COLUMNS:")
        n_ga4 = len(ga4_df)
        if ga4_metrics_info['revenue_cols']:
            rev_col = ga4_metrics_info['revenue_cols'][0]
            s_rev = pd.to_numeric(ga4_df[rev_col], errors='coerce')
            total_rev = s_rev.sum()
            nz_rev = int((s_rev > 0).sum())
            report_lines.append(f"     ✅ Revenue: '{rev_col}'")
            report_lines.append(f"        • Total revenue: ${total_rev:,.2f}")
            report_lines.append(f"        • Non-zero rows: {nz_rev:,} | Coverage: {100.0 * nz_rev / n_ga4:.2f}%")
        if "GA4 Purchases" in ga4_df.columns:
            s_pur = pd.to_numeric(ga4_df["GA4 Purchases"], errors='coerce')
            total_pur = s_pur.sum()
            nz_pur = int((s_pur > 0).sum())
            report_lines.append(f"     ✅ Purchases: 'GA4 Purchases'")
            report_lines.append(f"        • Total purchases: {total_pur:,.2f}")
            report_lines.append(f"        • Non-zero rows: {nz_pur:,} | Coverage: {100.0 * nz_pur / n_ga4:.2f}%")
        report_lines.append("")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    report_lines.append("="*80)
    report_lines.append("SUMMARY")
    report_lines.append("="*80)
    report_lines.append("")
    
    report_lines.append("  📊 DATA SOURCE STATUS:")
    report_lines.append(f"     • GMC: {'✅ Available' if not gmc_df.empty else '❌ Empty'} ({len(gmc_df):,} rows)")
    report_lines.append(f"     • Google Ads: {'✅ Available' if not googleads_df.empty else '❌ Empty'} ({len(googleads_df):,} rows)")
    report_lines.append(f"     • GA4: {'✅ Available' if not ga4_df.empty else '❌ Empty'} ({len(ga4_df):,} rows)")
    report_lines.append("")
    
    report_lines.append("  🔍 KEY FINDINGS:")
    
    # GMC findings
    if not gmc_df.empty:
        gmc_brand_info = detect_brand_columns(gmc_df, "GMC")
        if gmc_brand_info['brand_col']:
            unique_brands = gmc_df[gmc_brand_info['brand_col']].nunique()
            report_lines.append(f"     • GMC has brand data: ✅ ({unique_brands} unique brands)")
        else:
            report_lines.append("     • GMC has brand data: ❌ (no brand column found)")
    
    # Google Ads findings
    if not googleads_df.empty:
        googleads_product_info = detect_product_columns(googleads_df, "Google Ads")
        if googleads_product_info['product_name_col']:
            pn_col = googleads_product_info['product_name_col']
            pn_check = googleads_df[pn_col].astype(str).str.strip()
            non_empty_str = (pn_check != "").sum()
            if non_empty_str > 0:
                unique_products = googleads_df[pn_col].nunique()
                report_lines.append(f"     • Google Ads has product-level data: ✅ ({unique_products:,} unique products)")
            else:
                report_lines.append("     • Google Ads has product-level data: ❌ (Product Title column is empty)")
        else:
            report_lines.append("     • Google Ads has product-level data: ❌ (no Product Title column)")
    
    # GA4 findings
    if not ga4_df.empty:
        ga4_product_info = detect_product_columns(ga4_df, "GA4")
        if ga4_product_info['product_name_col']:
            report_lines.append("     • GA4 has product-level data: ✅ (itemName dimension available)")
        else:
            report_lines.append("     • GA4 has product-level data: ⚠️  (date-only data, no itemName)")
    
    report_lines.append("")
    
    # DATA SOURCES: Cost and Conversion Value (P1 #8, #10)
    report_lines.append("="*80)
    report_lines.append("DATA SOURCES: COST AND CONVERSION VALUE")
    report_lines.append("="*80)
    report_lines.append("")
    report_lines.append("  • In the raw Google Ads Shopping export, Cost (USD) and Conversion Value (USD) may be $0.")
    report_lines.append("    The joined/cached pipeline uses: Cost (USD) and Conversion Value (USD) from Google Ads;")
    report_lines.append("    GA4 Revenue and GA4 Purchases from GA4. When Ads has $0, joined data may have $0 unless from cache.")
    report_lines.append("  • A unified revenue column is created after joining: it starts with the Google Ads Conversion Value (USD).")
    report_lines.append("    If that value is missing or zero, revenue is estimated by multiplying the product price from GMC (price.value) by")
    report_lines.append("    the number of conversions from Google Ads. For any product/date combination present in the GA4 dataset, this")
    report_lines.append("    unified revenue is overridden by the GA4 revenue. GA4 is not joined directly, so the dataset size remains unchanged.")
    report_lines.append("  • See join logic and Console Log for which columns feed Cost, Conversion Value and Revenue in the joined output.")
    report_lines.append("")
    
    # DATA LIMITATIONS (bullets)
    report_lines.append("="*80)
    report_lines.append("DATA LIMITATIONS")
    report_lines.append("="*80)
    report_lines.append("")
    report_lines.append("  • Google Ads: Product Item ID, Product Title, Cost (USD), and Conversion Value (USD) are often empty or $0")
    report_lines.append("    when the API returns 400 and the SIMPLIFIED query is used, or for limited-fields accounts (GoalieMonkey,")
    report_lines.append("    HockeyMonkey CA/US). Product-level join is then not possible.")
    report_lines.append("  • When Google Ads product-level is empty: the pipeline uses Date+Brand (Option 3) with GMC brand. Cost and")
    report_lines.append("    Conversion Value in joined data come from non–product-level Ads rows when available; otherwise $0 unless")
    report_lines.append("    from cache.")
    report_lines.append("  • No brand: row-level rows with missing/empty brand are tagged and included in main analysis as 'No brand'")
    report_lines.append("    (modeled, COS, oversend/underspend like any other brand). See Console for row counts and %.")
    report_lines.append("  • Cached vs fresh: a fresh Google Ads fetch may return $0 and empty product columns. Cached joined/Ads")
    report_lines.append("    data can contain legacy product-level and non-zero Cost/Conversion Value.")
    report_lines.append("  • GMC costOfGoodsSold: often not present. Mathematical COS uses the margin file, a COGS override, or a")
    report_lines.append("    fallback (e.g. 50% COGS).")
    report_lines.append("  • Join cache: the joined_data cache key does not include date range. A new Ads/GA4 fetch with a different")
    report_lines.append("    range can be ignored if an existing joined cache exists.")
    report_lines.append("  • GA4: product-level when itemName (or equivalent) exists in purchase events; otherwise revenue is date-only")
    report_lines.append("    and we rely on Date+Brand aggregation.")
    report_lines.append("")
    
    # NOTE FOR MODELING: date range and seasonality
    date_ranges = []
    if not googleads_df.empty and 'Date' in googleads_df.columns:
        d = pd.to_datetime(googleads_df['Date'], errors='coerce').dropna()
        if len(d) > 0:
            date_ranges.append(("Google Ads", d.min(), d.max()))
    if not ga4_df.empty and 'Date' in ga4_df.columns:
        d = pd.to_datetime(ga4_df['Date'], errors='coerce').dropna()
        if len(d) > 0:
            date_ranges.append(("GA4", d.min(), d.max()))
    report_lines.append("="*80)
    report_lines.append("NOTE FOR MODELING")
    report_lines.append("="*80)
    report_lines.append("")
    if date_ranges:
        report_lines.append("  📅 Date range (for spend–revenue and time-based holdout):")
        for name, t0, t1 in date_ranges:
            report_lines.append(f"     • {name}: {t0} to {t1}")
        report_lines.append("")
    report_lines.append("  📌 When fitting spend–revenue models, consider seasonality: add month, Fourier terms")
    report_lines.append("     (month_sin, month_cos), or use deseasonalized series if prepared. Use time-based")
    report_lines.append("     train/test (e.g. last 20% as holdout) when n≥10 and dates are available.")
    report_lines.append("  📌 Modeling uses the full date range available in the joined data (oldest to newest)")
    report_lines.append("     to maximize data. This can be wider than the config fetch window when using cached data.")
    report_lines.append("")
    report_lines.append("="*80)
    report_lines.append("NO VALID MODEL AND N/A ACTUAL COS")
    report_lines.append("="*80)
    report_lines.append("")
    report_lines.append("  • No valid model: Brands with no selected spend–revenue model use Mathematical COS only.")
    report_lines.append("    They appear in the Excel COS Analysis sheet and in the Statistical Methods report.")
    report_lines.append("  • N/A Actual COS: Zero revenue or missing spend/revenue; Actual_COS cannot be computed.")
    report_lines.append("    They appear in the Excel COS Analysis sheet and in the Console Log; they are excluded")
    report_lines.append("    from the HTML report main table.")
    report_lines.append("")
    report_lines.append("="*80)
    report_lines.append("END OF PRE-JOIN EDA REPORT")
    report_lines.append("="*80)
    
    # output_file.write_text("\n".join(report_lines), encoding='utf-8')
    # logger.info(f"  ✅ Pre-join EDA report saved: {output_file.name}")
    return output_file


def generate_post_join_eda_report(
    joined_df: pd.DataFrame,
    client_label: str = "Unknown",
    output_dir: Optional[Path] = None,
) -> Path:
    """Generate an EDA report AFTER the join (and after revenue enrichment).

    This complements the pre-join EDA and helps you understand exactly what
    the modeling/targeting pipeline will see.
    """
    if output_dir is None:
        output_dir = REPORTS_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_client = client_label.replace(" ", "_").replace("/", "_")
    output_file = output_dir / f"{safe_client}_Post_Join_EDA_{ts}.txt"

    df = joined_df.copy()

    def _pct(n, d):
        try:
            return (100.0 * float(n) / float(d)) if d else 0.0
        except Exception:
            return 0.0

    # Candidate columns
    date_col = next((c for c in ["Date", "date"] if c in df.columns), None)
    brand_col = next((c for c in ["Brand", "brand"] if c in df.columns), None)
    product_col = next((c for c in [
        "Product", "Normalized_Product_Name", "Product Name", "Product Title",
        "product_name", "product_title"
    ] if c in df.columns), None)

    cost_col = next((c for c in ["Cost (USD)", "Cost", "cost"] if c in df.columns), None)
    conv_col = next((c for c in ["Conversions", "conversions"] if c in df.columns), None)
    conv_value_col = next((c for c in ["Conversion Value (USD)", "Conversion Value", "conversion_value"] if c in df.columns), None)
    revenue_col = next((c for c in ["Revenue (USD)", "Revenue", "revenue"] if c in df.columns), None)
    revenue_src_col = "Revenue Source" if "Revenue Source" in df.columns else None

    lines: List[str] = []
    lines.append("=" * 80)
    lines.append(f"POST-JOIN EDA REPORT - {client_label}")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")

    # Basic shape
    lines.append("DATASET SHAPE")
    lines.append("-" * 80)
    lines.append(f"Rows: {len(df):,}")
    lines.append(f"Columns: {len(df.columns):,}")
    lines.append("")

    # Date coverage
    if date_col:
        _d = pd.to_datetime(df[date_col], errors="coerce")
        lines.append("DATE COVERAGE")
        lines.append("-" * 80)
        lines.append(f"Date column: {date_col}")
        lines.append(f"Min date: {_d.min()}")
        lines.append(f"Max date: {_d.max()}")
        lines.append(f"Unique days: {_d.nunique(dropna=True):,}")
        lines.append("")

    # Entity coverage
    lines.append("ENTITY COVERAGE")
    lines.append("-" * 80)
    if brand_col:
        b = df[brand_col].astype(str).replace(["None", "nan", ""], pd.NA)
        non_empty = b.notna().sum()
        lines.append(f"Brand column: {brand_col}")
        lines.append(f"Non-empty brands: {non_empty:,} ({_pct(non_empty, len(df)):.2f}%)")
        lines.append(f"Unique brands: {b.dropna().nunique():,}")
    else:
        lines.append("Brand column: (missing)")

    if product_col:
        p = df[product_col].astype(str).replace(["None", "nan", ""], pd.NA)
        non_empty = p.notna().sum()
        lines.append(f"Product column: {product_col}")
        lines.append(f"Non-empty products: {non_empty:,} ({_pct(non_empty, len(df)):.2f}%)")
        lines.append(f"Unique products: {p.dropna().nunique():,}")
    else:
        lines.append("Product column: (missing)")
    lines.append("")

    # Metric health helper
    def metric_block(col_name: Optional[str], label: str):
        lines.append(f"{label}")
        lines.append("-" * 80)
        if not col_name:
            lines.append("(missing)")
            lines.append("")
            return
        s = pd.to_numeric(df[col_name], errors="coerce")
        non_null = s.notna().sum()
        zero = (s.fillna(0) == 0).sum()
        non_zero = len(df) - zero
        lines.append(f"Column: {col_name}")
        lines.append(f"Non-null: {non_null:,} ({_pct(non_null, len(df)):.2f}%)")
        lines.append(f"Coverage (non-zero): {non_zero:,} ({_pct(non_zero, len(df)):.2f}%)")
        lines.append(f"Zero: {zero:,} ({_pct(zero, len(df)):.2f}%)")
        lines.append(f"Sum: {s.sum(skipna=True):,.4f}")
        lines.append(f"Mean: {s.mean(skipna=True):,.4f}")
        lines.append(f"Median: {s.median(skipna=True):,.4f}")
        lines.append(f"Min/Max: {s.min(skipna=True):,.4f} / {s.max(skipna=True):,.4f}")
        lines.append("")

    metric_block(cost_col, "COST HEALTH")
    metric_block(conv_col, "CONVERSIONS HEALTH")
    metric_block(conv_value_col, "CONVERSION VALUE HEALTH")
    metric_block(revenue_col, "REVENUE HEALTH")

    # Revenue source distribution
    if revenue_src_col:
        lines.append("REVENUE SOURCE DISTRIBUTION")
        lines.append("-" * 80)
        vc = df[revenue_src_col].fillna("(missing)").astype(str).value_counts()
        for k, v in vc.head(20).items():
            lines.append(f"{k}: {v:,} ({_pct(v, len(df)):.2f}%)")
        lines.append("")

    # Top entities by spend/revenue
    def top_entities(by_col: Optional[str], title: str):
        if not by_col:
            return
        group_col = product_col or brand_col
        if not group_col:
            return
        tmp = df.copy()
        tmp[group_col] = tmp[group_col].astype(str).replace(["None", "nan", ""], pd.NA)
        tmp = tmp[tmp[group_col].notna()].copy()
        tmp[by_col] = pd.to_numeric(tmp[by_col], errors="coerce").fillna(0)
        top = tmp.groupby(group_col, dropna=True)[by_col].sum().sort_values(ascending=False).head(15)
        lines.append(title)
        lines.append("-" * 80)
        for idx, val in top.items():
            lines.append(f"{idx}: {val:,.4f}")
        lines.append("")

    top_entities(cost_col, "TOP ENTITIES BY TOTAL COST")
    top_entities(revenue_col, "TOP ENTITIES BY TOTAL REVENUE")

    # Column inventory
    lines.append("COLUMN INVENTORY (first 80)")
    lines.append("-" * 80)
    for c in list(df.columns)[:80]:
        nn = df[c].notna().sum()
        if pd.api.types.is_numeric_dtype(df[c]):
            s = pd.to_numeric(df[c], errors="coerce")
            nz = int((s.fillna(0) != 0).sum())
            lines.append(f"{c}: {nn:,} non-null ({_pct(nn, len(df)):.2f}%) | Coverage (non-zero): {nz:,} ({_pct(nz, len(df)):.2f}%)")
        else:
            blank = (df[c].isna() | df[c].astype(str).str.strip().isin(["", "nan", "None"])).sum()
            non_blank = len(df) - int(blank)
            lines.append(f"{c}: {nn:,} non-null ({_pct(nn, len(df)):.2f}%) | Coverage (non-blank): {non_blank:,} ({_pct(non_blank, len(df)):.2f}%)")
    if len(df.columns) > 80:
        lines.append(f"... +{len(df.columns) - 80} more columns")
    lines.append("")

    # Sample rows
    lines.append("SAMPLE ROWS (first 10)")
    lines.append("-" * 80)
    keep_cols = [c for c in [date_col, brand_col, product_col, cost_col, conv_col, revenue_col, revenue_src_col] if c and c in df.columns]
    sample = df[keep_cols].head(10) if keep_cols else df.head(10)
    lines.append(sample.to_string(index=False))
    lines.append("")
    lines.append("=" * 80)
    lines.append("END OF POST-JOIN EDA REPORT")
    lines.append("=" * 80)

    # output_file.write_text("\n".join(lines), encoding="utf-8")
    # logger.info(f"  ✅ Post-join EDA report saved: {output_file.name}")
    return output_file


def generate_post_join_with_rawdata_eda_report(
    joined_df: pd.DataFrame,
    client_label: str = "Unknown",
    output_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Generate an EDA report for the dataset AFTER the rawdata has been joined with the first join (GMC + Ads + GA4).

    This report describes the state of the data right after merging per-product margin/COGS from
    the client's rawdata file (*_rawdata.txt) into the joined dataset. It is produced before
    revenue enrichment and complements the generic Post-Join EDA (which runs after revenue enrichment).
    """
    if joined_df is None or joined_df.empty:
        return None
    if output_dir is None:
        output_dir = REPORTS_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_client = client_label.replace(" ", "_").replace("/", "_")
    output_file = output_dir / f"{safe_client}_Post_Join_With_Rawdata_EDA_{ts}.txt"

    df = joined_df.copy()

    def _pct(n, d):
        try:
            return (100.0 * float(n) / float(d)) if d else 0.0
        except Exception:
            return 0.0

    date_col = next((c for c in ["Date", "date"] if c in df.columns), None)
    brand_col = next((c for c in ["Brand", "brand"] if c in df.columns), None)
    product_col = next((c for c in [
        "Product", "Normalized_Product_Name", "Product Name", "Product Title",
        "product_name", "product_title"
    ] if c in df.columns), None)
    cost_col = next((c for c in ["Cost (USD)", "Cost", "cost"] if c in df.columns), None)
    conv_col = next((c for c in ["Conversions", "conversions"] if c in df.columns), None)
    conv_value_col = next((c for c in ["Conversion Value (USD)", "Conversion Value", "conversion_value"] if c in df.columns), None)

    lines: List[str] = []
    lines.append("=" * 80)
    lines.append(f"POST-JOIN (WITH RAWDATA) EDA REPORT - {client_label}")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")
    lines.append("This report describes the dataset AFTER joining the client's rawdata")
    lines.append("(product feed) with the first join (GMC + Google Ads + GA4). Per-product")
    lines.append("margin (Margin_Pct_Product) and COGS (Cost_Product) from rawdata are merged")
    lines.append("on Normalized_Product_ID. Produced before revenue enrichment.")
    lines.append("")

    # Basic shape
    lines.append("DATASET SHAPE")
    lines.append("-" * 80)
    lines.append(f"Rows: {len(df):,}")
    lines.append(f"Columns: {len(df.columns):,}")
    lines.append("")

    # Join key coverage: % common IDs and product names
    lines.append("JOIN KEY COVERAGE (common IDs and product names)")
    lines.append("-" * 80)
    total = len(df)
    n_id = 0
    if "Normalized_Product_ID" in df.columns:
        id_str = df["Normalized_Product_ID"].astype(str).str.strip().replace(["", "nan", "none"], np.nan)
        n_id = id_str.notna().sum()
        lines.append(f"  Rows with Normalized_Product_ID (join key for rawdata): {n_id:,} ({_pct(n_id, total):.2f}%)")
    if "Normalized_Product_Name" in df.columns:
        name_str = df["Normalized_Product_Name"].astype(str).str.strip().replace(["", "nan", "none"], np.nan)
        n_name = name_str.notna().sum()
        lines.append(f"  Rows with Normalized_Product_Name (join key for GA4): {n_name:,} ({_pct(n_name, total):.2f}%)")
    if "Margin_Pct_Product" in df.columns:
        n_raw = df["Margin_Pct_Product"].notna().sum()
        lines.append(f"  Common IDs (joined matched rawdata on Normalized_Product_ID): {n_raw:,} ({_pct(n_raw, total):.2f}% of joined rows)")
        if "Normalized_Product_ID" in df.columns and n_id > 0:
            lines.append(f"  Of rows with Normalized_Product_ID present, matched rawdata: {_pct(n_raw, n_id):.2f}%")
    if "GA4 Revenue" in df.columns:
        ga4_vals = pd.to_numeric(df["GA4 Revenue"], errors="coerce")
        n_ga4 = (ga4_vals.notna() & (ga4_vals > 0)).sum()
        lines.append(f"  Common (GA4 match on Date+Product Name or Date): {n_ga4:,} rows with GA4 Revenue ({_pct(n_ga4, total):.2f}%)")
    lines.append("")

    # Rawdata merge coverage (key differentiator)
    lines.append("RAWDATA MERGE COVERAGE")
    lines.append("-" * 80)
    if "Margin_Pct_Product" in df.columns:
        s = pd.to_numeric(df["Margin_Pct_Product"], errors="coerce")
        nn = s.notna().sum()
        lines.append(f"Margin_Pct_Product (from rawdata):")
        lines.append(f"  Non-null: {nn:,} ({_pct(nn, len(df)):.2f}%)")
        if nn > 0:
            lines.append(f"  Min: {s.min(skipna=True):.2f}%  Max: {s.max(skipna=True):.2f}%  Mean: {s.mean(skipna=True):.2f}%")
        lines.append("")
    else:
        lines.append("Margin_Pct_Product: (not present — rawdata not merged or no margin in rawdata)")
        lines.append("")

    if "Cost_Product" in df.columns:
        s = pd.to_numeric(df["Cost_Product"], errors="coerce")
        nn = s.notna().sum()
        lines.append(f"Cost_Product (COGS from rawdata):")
        lines.append(f"  Non-null: {nn:,} ({_pct(nn, len(df)):.2f}%)")
        if nn > 0:
            lines.append(f"  Min: {s.min(skipna=True):,.4f}  Max: {s.max(skipna=True):,.4f}  Mean: {s.mean(skipna=True):,.4f}")
        lines.append("")
    else:
        lines.append("Cost_Product: (not present)")
        lines.append("")

    if "Normalized_Product_ID" in df.columns:
        nid = df["Normalized_Product_ID"].astype(str).str.strip().replace(["", "nan", "none"], np.nan)
        nn = nid.notna().sum()
        lines.append(f"Normalized_Product_ID (join key with rawdata): {nn:,} non-null ({_pct(nn, len(df)):.2f}%)")
    lines.append("")

    # Date coverage
    if date_col:
        _d = pd.to_datetime(df[date_col], errors="coerce")
        lines.append("DATE COVERAGE")
        lines.append("-" * 80)
        lines.append(f"Date column: {date_col}")
        lines.append(f"Min date: {_d.min()}")
        lines.append(f"Max date: {_d.max()}")
        lines.append(f"Unique days: {_d.nunique(dropna=True):,}")
        lines.append("")

    # Entity coverage
    lines.append("ENTITY COVERAGE")
    lines.append("-" * 80)
    if brand_col:
        b = df[brand_col].astype(str).replace(["None", "nan", ""], pd.NA)
        non_empty = b.notna().sum()
        lines.append(f"Brand column: {brand_col}")
        lines.append(f"Non-empty brands: {non_empty:,} ({_pct(non_empty, len(df)):.2f}%)")
        lines.append(f"Unique brands: {b.dropna().nunique():,}")
    else:
        lines.append("Brand column: (missing)")
    if product_col:
        p = df[product_col].astype(str).replace(["None", "nan", ""], pd.NA)
        non_empty = p.notna().sum()
        lines.append(f"Product column: {product_col}")
        lines.append(f"Non-empty products: {non_empty:,} ({_pct(non_empty, len(df)):.2f}%)")
        lines.append(f"Unique products: {p.dropna().nunique():,}")
    else:
        lines.append("Product column: (missing)")
    lines.append("")

    # Metric health
    def metric_block(col_name: Optional[str], label: str):
        lines.append(label)
        lines.append("-" * 80)
        if not col_name:
            lines.append("(missing)")
            lines.append("")
            return
        s = pd.to_numeric(df[col_name], errors="coerce")
        non_null = s.notna().sum()
        zero = (s.fillna(0) == 0).sum()
        non_zero = len(df) - zero
        lines.append(f"Column: {col_name}")
        lines.append(f"Non-null: {non_null:,} ({_pct(non_null, len(df)):.2f}%)")
        lines.append(f"Coverage (non-zero): {non_zero:,} ({_pct(non_zero, len(df)):.2f}%)")
        lines.append(f"Sum: {s.sum(skipna=True):,.4f}")
        if non_null > 0:
            lines.append(f"Mean: {s.mean(skipna=True):,.4f}  Min/Max: {s.min(skipna=True):,.4f} / {s.max(skipna=True):,.4f}")
        lines.append("")

    metric_block(cost_col, "COST HEALTH")
    metric_block(conv_col, "CONVERSIONS HEALTH")
    metric_block(conv_value_col, "CONVERSION VALUE HEALTH")

    # Column inventory (first 80)
    lines.append("COLUMN INVENTORY (first 80)")
    lines.append("-" * 80)
    for c in list(df.columns)[:80]:
        nn = df[c].notna().sum()
        if pd.api.types.is_numeric_dtype(df[c]):
            s = pd.to_numeric(df[c], errors="coerce")
            nz = int((s.fillna(0) != 0).sum())
            lines.append(f"{c}: {nn:,} non-null ({_pct(nn, len(df)):.2f}%) | non-zero: {nz:,}")
        else:
            blank = (df[c].isna() | df[c].astype(str).str.strip().isin(["", "nan", "None"])).sum()
            non_blank = len(df) - int(blank)
            lines.append(f"{c}: {nn:,} non-null ({_pct(nn, len(df)):.2f}%) | non-blank: {non_blank:,}")
    if len(df.columns) > 80:
        lines.append(f"... +{len(df.columns) - 80} more columns")
    lines.append("")

    # Sample rows
    lines.append("SAMPLE ROWS (first 10)")
    lines.append("-" * 80)
    keep_cols = [c for c in [date_col, brand_col, product_col, cost_col, conv_col, conv_value_col,
                              "Margin_Pct_Product", "Cost_Product", "Normalized_Product_ID"] if c and c in df.columns]
    sample = df[keep_cols].head(10) if keep_cols else df.head(10)
    lines.append(sample.to_string(index=False))
    lines.append("")
    lines.append("=" * 80)
    lines.append("END OF POST-JOIN (WITH RAWDATA) EDA REPORT")
    lines.append("=" * 80)

    try:
        # output_file.write_text("\n".join(lines), encoding="utf-8")
        # logger.info(f"  ✅ Post-join (with rawdata) EDA report saved: {output_file.name}")
        return output_file
    except Exception as e:
        logger.warning(f"  ⚠️  Failed to write post-join-with-rawdata EDA report: {e}")
        return None


# ============================================================================
# API FUNCTIONS
# ============================================================================

def flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Flatten nested dictionary for DataFrame conversion."""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten_dict(v, key))
        elif isinstance(v, list):
            if v and isinstance(v[0], dict):
                out[key] = json.dumps(v)
            else:
                out[key] = ", ".join(str(x) for x in v) if v else ""
        else:
            out[key] = v
    return out


def load_oauth_config() -> Dict[str, str]:
    """
    Load OAuth configuration from credentials.json and google-ads.yaml.
    
    Supports two YAML layouts:
    - Legacy: refresh_token, developer_token, login_customer_id at top level; client_id/secret from credentials.json.
    - Unified: ads.client_id, ads.client_secret, ads.refresh_token, ads.developer_token, ads.login_customer_id.
    """
    if not CREDENTIALS_PATH.exists():
        raise FileNotFoundError(f"Missing credentials.json at {CREDENTIALS_PATH}")
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing google-ads.yaml at {CONFIG_PATH}")
    
    try:
        creds = json.loads(CREDENTIALS_PATH.read_text())
    except Exception as e:
        raise RuntimeError(f"Failed to parse credentials.json: {e}")
    
    try:
        config = yaml.safe_load(CONFIG_PATH.read_text())
    except Exception as e:
        raise RuntimeError(f"Failed to parse google-ads.yaml: {e}")
    
    if not config:
        raise RuntimeError("google-ads.yaml is empty or invalid")
    
    # Check for unified format (ads section) or legacy format
    ads = config.get("ads") or {}
    
    # refresh_token, developer_token, login_customer_id: top-level or ads section
    refresh_token = (config.get("refresh_token") or ads.get("refresh_token") or "").strip()
    developer_token = config.get("developer_token") or ads.get("developer_token")
    login_customer_id = config.get("login_customer_id") or ads.get("login_customer_id")
    
    if not developer_token:
        raise RuntimeError("google-ads.yaml is missing developer_token (top-level or under ads).")
    if not refresh_token or "NEED_TO_RUN" in str(refresh_token).upper():
        raise RuntimeError(
            f"google-ads.yaml is missing a valid refresh_token (top-level or under ads).\n"
            f"Current value: '{refresh_token[:50] if refresh_token else 'MISSING'}...' (truncated)"
        )
    
    # client_id, client_secret: from ads section if present, else credentials.json
    if ads.get("client_id") and ads.get("client_secret"):
        # Unified format: credentials in google-ads.yaml
        client_id = ads["client_id"]
        client_secret = ads["client_secret"]
    else:
        # Legacy format: credentials from credentials.json
        if "installed" not in creds:
            raise RuntimeError("credentials.json missing 'installed' section")
        
        client_id = creds["installed"].get("client_id")
        client_secret = creds["installed"].get("client_secret")
        if not client_id or not client_secret:
            raise RuntimeError("credentials.json missing client_id or client_secret in 'installed' section")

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


def get_cache_path(data_type: str, client_label: str, identifier: str = "") -> Path:
    """Get cache file path for a data type."""
    safe_label = client_label.replace(" ", "_").replace("/", "_")
    if identifier:
        filename = f"{safe_label}_{data_type}_{identifier}.pkl"
    else:
        filename = f"{safe_label}_{data_type}.pkl"
    return CACHE_DIR / filename


def get_cache_metadata_path(data_type: str, client_label: str) -> Path:
    """Get cache metadata file path."""
    safe_label = client_label.replace(" ", "_").replace("/", "_")
    return CACHE_DIR / f"{safe_label}_{data_type}_metadata.json"


def load_cached_data(cache_path: Path) -> Optional[pd.DataFrame]:
    """Load data from cache file."""
    if not cache_path.exists():
        return None
    try:
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        logger.warning(f"  ⚠️  Error loading cache {cache_path.name}: {e}")
        return None


def save_cached_data(data: pd.DataFrame, cache_path: Path) -> None:
    """Save data to cache file."""
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f)
    except Exception as e:
        logger.warning(f"  ⚠️  Error saving cache {cache_path.name}: {e}")


def check_cache_for_all_clients(
    client_list: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Check which cache files exist for each client (GMC, Google Ads, GA4, joined_base, joined_data).
    Returns a DataFrame with one row per client and columns: Client, GMC, Ads, GA4, Joined_Base, Joined.
    """
    if client_list is None:
        client_list = list(CLIENT_IDS.keys())
    rows = []
    for client_name in client_list:
        safe = client_name.replace(" ", "_").replace("/", "_")
        # GMC: exact path with merchant_id
        gmc_ok = False
        if client_name in CLIENT_IDS:
            mid = CLIENT_IDS[client_name].get("merchant_id")
            if mid:
                gmc_path = get_cache_path("gmc_products", client_name, str(mid))
                gmc_ok = gmc_path.exists()
        # Ads: at least one file matching {safe}_googleads_*.pkl
        ads_files = list(CACHE_DIR.glob(f"{safe}_googleads_*.pkl"))
        ads_ok = len(ads_files) > 0
        # GA4: at least one file matching {safe}_ga4_product_*.pkl
        ga4_files = list(CACHE_DIR.glob(f"{safe}_ga4_product_*.pkl"))
        ga4_ok = len(ga4_files) > 0
        # Joined_Base: GMC+Ads+GA4 before rawdata margin
        joined_base_path = get_cache_path("joined_base", client_name)
        joined_base_ok = joined_base_path.exists()
        # Joined: full joined_data (with rawdata margin when available)
        joined_path = get_cache_path("joined_data", client_name)
        joined_ok = joined_path.exists()
        rows.append({
            "Client": client_name,
            "GMC": "Yes" if gmc_ok else "No",
            "Ads": "Yes" if ads_ok else "No",
            "GA4": "Yes" if ga4_ok else "No",
            "Joined_Base": "Yes" if joined_base_ok else "No",
            "Joined": "Yes" if joined_ok else "No",
        })
    return pd.DataFrame(rows)


def fetch_gmc_products_standalone(
    merchant_id: str,
    use_cache: bool = True,
    client_label: str = "Unknown",
    gmc_cfg_from_yaml: Optional[Dict[str, Any]] = None
) -> Optional[pd.DataFrame]:
    """
    Fetch GMC products with caching support. Uses same method as EDA standalone when
    gmc_cfg_from_yaml is provided (service account from YAML); otherwise uses GMC_CREDENTIALS file.
    
    Args:
        merchant_id: GMC merchant ID
        use_cache: Whether to use cached data if available
        client_label: Client name for logging and cache file naming
        gmc_cfg_from_yaml: Optional dict from google-ads.yaml "gmc" key (same as EDA standalone)
    
    Returns:
        DataFrame with GMC products or None if error
    """
    if not GMC_AVAILABLE:
        logger.warning("  ⚠️  GMC libraries not available - cannot fetch GMC products")
        return None
    
    if not gmc_cfg_from_yaml and not GMC_CREDENTIALS.exists():
        logger.warning(f"  ⚠️  GMC credentials not found (no gmc in YAML and no {GMC_CREDENTIALS})")
        return None
    
    # Check cache
    cache_path = get_cache_path("gmc_products", client_label, str(merchant_id))
    if use_cache:
        cached_data = load_cached_data(cache_path)
        if cached_data is not None:
            logger.info(f"  [GMC] Cache hit — using {len(cached_data):,} products from cache.")
            return cached_data
    
    if gmc_cfg_from_yaml and isinstance(gmc_cfg_from_yaml, dict):
        logger.info("  [GMC] Authenticating via Service Account from YAML (same as EDA standalone)...")
        creds = service_account.Credentials.from_service_account_info(gmc_cfg_from_yaml, scopes=[GMC_SCOPE])
    else:
        creds = service_account.Credentials.from_service_account_file(str(GMC_CREDENTIALS), scopes=[GMC_SCOPE])
    logger.info(f"  [GMC] Fetching from Content API (merchant_id={merchant_id})...")
    
    try:
        api = build("content", "v2.1", credentials=creds)
        
        all_products = []
        request = api.products().list(merchantId=merchant_id, maxResults=250)
        page = 0
        max_retries = 5
        retry_delay = 2
        
        while request is not None:
            retry_count = 0
            success = False
            
            while retry_count < max_retries and not success:
                try:
                    response = request.execute()
                    products = response.get('resources', [])
                    all_products.extend(products)
                    page += 1
                    if page == 1 or page % 10 == 0:
                        logger.info(f"  [GMC] Page {page}: {len(products)} products (total so far: {len(all_products):,})")
                    request = api.products().list_next(request, response)
                    success = True
                except Exception as e:
                    is_retryable = False
                    status_code = None
                    
                    if hasattr(e, 'resp') and hasattr(e.resp, 'status'):
                        status_code = e.resp.status
                        if status_code in [500, 503, 429]:
                            is_retryable = True
                    elif "503" in str(e) or "Backend Error" in str(e) or "500" in str(e):
                        is_retryable = True
                    
                    if is_retryable and retry_count < max_retries - 1:
                        retry_count += 1
                        wait_time = retry_delay * (2 ** (retry_count - 1))
                        logger.warning(f"  [GMC] HTTP {status_code} — retry {retry_count}/{max_retries}...")
                        time.sleep(wait_time)
                        continue
                    else:
                        logger.error(f"  [GMC] Error: {e}")
                        if retry_count >= max_retries - 1:
                            logger.warning(f"  [GMC] Max retries reached — {len(all_products):,} products so far.")
                        request = None
                        break
        
        if not all_products:
            logger.warning("  [GMC] No products returned from API.")
            return pd.DataFrame()
        
        logger.info("  [GMC] Flattening product records and building DataFrame...")
        flattened = [flatten_dict(product) for product in all_products]
        df = pd.DataFrame(flattened)
        
        logger.info(f"  [GMC] Retrieved {len(df):,} products, {len(df.columns)} columns.")
        
        save_cached_data(df, cache_path)
        logger.info("  [GMC] Saved to cache.")
        
        return df

    except Exception as e:
        # Catch any errors that occur during GMC fetching to prevent uncaught
        # exceptions bubbling up.  Log the error and stack trace, then return
        # an empty DataFrame so the pipeline can continue gracefully.
        logger.error(f"  [GMC] Error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return pd.DataFrame()


# ============================================================================
# MULTIVARIATE MODELING FUNCTIONS
# ============================================================================
# These helper functions prepare a product‑level dataset and test several
# multivariate regression models.  They enable the pipeline to fit global
# models using multiple predictors (e.g. cost, clicks, conversions, price,
# categorical brand/category features) rather than simple two‑variable models.

def prepare_product_level_data_for_modeling(
    joined_df: pd.DataFrame,
    *,
    target_preference: Optional[List[str]] = None,
    margin_data: Optional[pd.DataFrame] = None,
    business_metrics: Optional[Dict[str, Any]] = None
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[str], Optional[np.ndarray], Optional[pd.DataFrame]]:
    """
    Prepare a product‑level dataset for multivariate modeling.

    This function constructs a design matrix ``X`` and target vector ``y`` from
    the joined, unaggregated DataFrame.  It selects a revenue target
    (preferably ``'Revenue (USD)'`` if present), coerces numeric features,
    one‑hot encodes categorical features (brand and category), and extracts
    simple seasonal features from the ``Date`` column.  Rows with missing or
    non‑positive revenue are excluded, as are any columns with zero variance.
    When margin_data and business_metrics are provided, adds COGS% as a feature.

    LEAKAGE PREVENTION: Excludes revenue proxies (GA4 Revenue, Conversion Value),
    product identifiers (id, offerId, title, etc.), and limits one-hot to top
    categories to reduce overfitting.

    Args:
        joined_df: The joined DataFrame before aggregation (product‑level).
        target_preference: Optional list of column names to try as the revenue
            target, in order of preference.  If not supplied, the default
            preference is ['Revenue (USD)', 'Conversion Value (USD)'].
        margin_data: Optional margin DataFrame (Brand, Margin_Pct) for per-brand COGS.
        business_metrics: Optional dict with cogs_pct etc. for default COGS when margin missing.

    Returns:
        A tuple ``(X, y, feature_names, dates)`` where ``X`` is a 2D numpy array
        of features, ``y`` is a 1D numpy array of the revenue target,
        ``feature_names`` lists the column names, and ``dates`` is a 1D array of
        datetimes for time-based holdout (or None).  Returns ``(None, None, [], None)``
        if construction fails.
    """
    if joined_df is None or joined_df.empty:
        return None, None, [], None, None

    df = joined_df.copy()

    # Determine target column: prefer unified revenue, then conversion value
    if target_preference is None:
        target_preference = ['Revenue (USD)', 'Conversion Value (USD)']
    target_col = None
    for col in target_preference:
        if col in df.columns:
            target_col = col
            break
    if target_col is None:
        return None, None, [], None, None

    # Ensure target is numeric and filter out rows with non‑positive revenue
    df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
    df = df[df[target_col].notna() & (df[target_col] > 0)]
    if df.empty:
        return None, None, [], None, None

    # Columns to EXCLUDE to prevent leakage and memorization
    LEAKAGE_AND_ID_COLS = {
        'revenue (usd)', 'conversion value (usd)', 'ga4 revenue', 'ga4 purchases',
        'id', 'offerid', 'title', 'product_title', 'product name', 'link', 'imagelink',
        'description', 'gtin', 'mpn', 'itemgroupid'
    }

    # Collect numeric feature columns (exclude leakage and identifiers)
    # Keywords: performance (cost, click, impression, conversion, price), product economics (margin, weight)
    numeric_cols = []
    for col in df.columns:
        if col == target_col:
            continue
        col_l = str(col).lower()
        if col_l in LEAKAGE_AND_ID_COLS:
            continue
        if any(keyword in col_l for keyword in ['cost', 'click', 'impression', 'conversion', 'revenue', 'purchase', 'price']):
            numeric_cols.append(col)
        elif any(keyword in col_l for keyword in ['margin_pct_product', 'shippingweight']):
            # Per-product margin (rawdata) and shipping weight as product attributes
            numeric_cols.append(col)
    X_num = pd.DataFrame(index=df.index)
    for col in numeric_cols:
        try:
            X_num[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        except Exception:
            continue

    # Add COGS% as a feature when margin_data and/or business_metrics available
    default_cogs = float(business_metrics.get('cogs_pct', 50) or 50) if business_metrics else 50.0
    margin_map = {}
    if margin_data is not None and not margin_data.empty and 'Brand' in margin_data.columns and 'Margin_Pct' in margin_data.columns:
        valid = margin_data['Margin_Pct'].notna() & (margin_data['Margin_Pct'] >= 0) & (margin_data['Margin_Pct'] <= 100)
        if valid.any():
            _m = margin_data.loc[valid].copy()
            _m['_k'] = _m['Brand'].astype(str).str.strip().str.lower()
            margin_map = _m.drop_duplicates('_k').set_index('_k')['Margin_Pct'].to_dict()
    brand_col_feat = next((c for c in ['Brand', 'brand'] if c in df.columns), None)
    if brand_col_feat:
        cogs_vals = []
        for _, r in df.iterrows():
            b = str(r.get(brand_col_feat, '')).strip().lower()
            if b and b in margin_map:
                cogs_vals.append(100.0 - float(margin_map[b]))
            else:
                cogs_vals.append(default_cogs)
        X_num['cogs_pct'] = np.array(cogs_vals, dtype=float)

    # Categorical: brand, category, product type, and other GMC attributes; limit one-hot to top N levels
    MAX_CAT_LEVELS = 25
    cat_cols = []
    cat_keywords = [
        'brand', 'googleproductcategory', 'google product category',
        'producttypes', 'product types', 'color', 'sizes', 'agegroup', 'age group',
        'gender', 'availability', 'shippinglabel', 'shipping label', 'channel',
        'customlabel2', 'customlabel0', 'condition'
    ]
    for col in df.columns:
        if col in cat_cols:
            continue
        col_l = str(col).lower().replace(' ', '')
        if col_l in LEAKAGE_AND_ID_COLS:
            continue
        if col_l in ['brand', 'googleproductcategory', 'googleproductcategory']:
            cat_cols.append(col)
        elif any(kw in col_l for kw in cat_keywords):
            cat_cols.append(col)

    X_cat = pd.DataFrame(index=df.index)
    for col in cat_cols:
        try:
            s = df[col].astype(str).fillna('unknown')
            top_levels = s.value_counts().head(MAX_CAT_LEVELS).index.tolist()
            s_limited = s.where(s.isin(top_levels), 'other')
            dummies = pd.get_dummies(s_limited, prefix=col, drop_first=True)
            X_cat = pd.concat([X_cat, dummies], axis=1)
        except Exception:
            continue

    # Extract simple seasonal features from Date
    dates_arr = None
    X_date = pd.DataFrame(index=df.index)
    if 'Date' in df.columns:
        dt = pd.to_datetime(df['Date'], errors='coerce')
        dates_arr = dt.values
        X_date['month'] = dt.dt.month.fillna(0).astype(int)
        X_date['dayofweek'] = dt.dt.dayofweek.fillna(0).astype(int)
        if dt.dt.year.nunique() > 1:
            X_date['year'] = dt.dt.year.fillna(0).astype(int)

    X_all = pd.concat([X_num, X_cat, X_date], axis=1)

    zero_var_cols = [c for c in X_all.columns if X_all[c].nunique() <= 1]
    if zero_var_cols:
        X_all = X_all.drop(columns=zero_var_cols)

    if X_all.empty:
        return None, None, [], None, None

    X = X_all.values
    y = df[target_col].values
    feature_names = list(X_all.columns)
    # df_meta: Brand, Cost, Entity for multivariate COS (Entity = product name or brand); Cluster when present
    brand_col = next((c for c in ['Brand', 'brand'] if c in df.columns), None)
    cost_col = next((c for c in ['Cost (USD)', 'Cost'] if c in df.columns), None)
    entity_col = next((c for c in ['Product Name', 'Product Title', 'Normalized_Product_Name'] if c in df.columns), None) or brand_col
    if brand_col and cost_col:
        meta_cols = [brand_col, cost_col, entity_col]
        if 'Cluster' in df.columns:
            meta_cols.append('Cluster')
        df_meta = df[meta_cols].copy()
        df_meta.columns = ['Brand', 'Cost', 'Entity'] + (['Cluster'] if 'Cluster' in df.columns else [])
    else:
        df_meta = None
    return X, y, feature_names, dates_arr, df_meta


# Global multi: max features to use; selection by Ridge |coef| on train at runtime (align with multi script)
TOP_M_BY_IMPORTANCE = 50


def _select_top_features_by_ridge(
    X_train: pd.DataFrame, y_train: np.ndarray, top_m: int
) -> List[str]:
    """Select top_m features by Ridge |coefficient| on scaled X_train. Used at runtime for global multi."""
    if StandardScaler is None:
        return list(X_train.columns[: min(top_m, X_train.shape[1])])
    X_clean = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    if X_clean.shape[1] <= top_m:
        return list(X_clean.columns)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_clean)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_s, y_train)
    coef = np.abs(ridge.coef_)
    idx = np.argsort(-coef)
    n_use = min(top_m, len(idx))
    return [X_clean.columns[i] for i in idx[:n_use]]


def test_multivariate_models(
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Optional[List[str]] = None,
    dates: Optional[np.ndarray] = None,
    random_state: int = 42
) -> Optional[Dict[str, Any]]:
    """
    Test a suite of multivariate regression models and select the best by holdout R².
    Uses multi-script logic: runtime feature selection (top M by Ridge |coef| on train),
    StandardScaler on the selected features, then LinearRegression, Ridge, Lasso, RF, GBM.
    Best model by holdout R² is refit on full (scaled) data for Expected COS.

    Returns dict including 'scaler', 'selected_indices', 'selected_feature_names' so caller
    can build scaled X_50 for compute_multivariate_cos_per_entity.
    """
    if not SKLEARN_AVAILABLE or StandardScaler is None:
        logger.warning("  ⚠️  scikit‑learn not available – multivariate modeling skipped")
        return None

    if X is None or y is None or len(y) == 0 or X.ndim != 2 or len(X) != len(y):
        return None
    if len(y) < 30:
        logger.warning("  ⚠️  Too few observations for multivariate models (need ≥30) – skipped")
        return None

    fn_list = feature_names or []
    if len(fn_list) != X.shape[1]:
        fn_list = [f"f{i}" for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=fn_list)

    # Time-based split when dates available; else random
    split_type = "random"
    train_idx: np.ndarray
    test_idx: np.ndarray
    if dates is not None and len(dates) == len(y):
        try:
            sort_idx = np.argsort(pd.to_datetime(dates, errors="coerce"))
            n = len(y)
            cut = int(0.8 * n)
            if cut >= 20 and (n - cut) >= 10:
                train_idx = sort_idx[:cut]
                test_idx = sort_idx[cut:]
                split_type = "time_based"
            else:
                raise ValueError("Insufficient samples for time-based split")
        except Exception as e:
            logger.debug(f"  [Multivariate] Time-based split failed ({e}), using random split")
            train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=random_state)
    else:
        train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=random_state)

    X_train_df = X_df.iloc[train_idx]
    X_test_df = X_df.iloc[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    # Runtime feature selection: top M by Ridge |coef| on train (multi-script logic)
    top_m = min(TOP_M_BY_IMPORTANCE, X_train_df.shape[1])
    selected_names = _select_top_features_by_ridge(X_train_df, y_train, top_m)
    if len(selected_names) < 2:
        logger.warning("  ⚠️  Runtime feature selection yielded < 2 features – multivariate skipped")
        return None
    selected_indices = [fn_list.index(c) for c in selected_names if c in fn_list]
    if len(selected_indices) != len(selected_names):
        selected_indices = [i for i, n in enumerate(fn_list) if n in selected_names]

    X_train_50 = X[train_idx][:, selected_indices]
    X_test_50 = X[test_idx][:, selected_indices]
    X_full_50 = X[:, selected_indices]
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train_50)
    X_te_s = scaler.transform(X_test_50)
    X_full_s = scaler.transform(X_full_50)

    model_specs = [
        ('LinearRegression', LinearRegression()),
        ('Ridge', Ridge(alpha=1.0)),
        ('Lasso', Lasso(alpha=0.01, max_iter=10000)),
        ('RandomForest', RandomForestRegressor(n_estimators=50, max_depth=8, min_samples_leaf=20, random_state=random_state)),
        ('GradientBoosting', GradientBoostingRegressor(n_estimators=50, max_depth=4, min_samples_leaf=20, random_state=random_state)),
    ]

    tested_models = []
    best_name = None
    best_holdout_r2 = -np.inf
    best_mse = np.inf
    best_holdout_mae = np.inf
    for name, model in model_specs:
        try:
            model.fit(X_tr_s, y_train)
            y_pred_train = model.predict(X_tr_s)
            y_pred_test = model.predict(X_te_s)
            train_r2 = r2_score(y_train, y_pred_train)
            holdout_r2 = r2_score(y_test, y_pred_test)
            mse = mean_squared_error(y_test, y_pred_test)
            holdout_mae = np.mean(np.abs(y_test - y_pred_test))
            tested_models.append({
                'model_name': name,
                'r2': holdout_r2,
                'mse': mse,
                'train_r2': train_r2,
                'holdout_mae': holdout_mae
            })
            if holdout_r2 > best_holdout_r2:
                best_holdout_r2 = holdout_r2
                best_name = name
                best_mse = mse
                best_holdout_mae = holdout_mae
        except Exception as e:
            logger.debug(f"     • Error training {name}: {e}")
            continue

    if not tested_models:
        return None

    best_train_r2 = next((m['train_r2'] for m in tested_models if m['model_name'] == best_name), 0)
    overfitting_flag = (best_train_r2 - best_holdout_r2) > 0.30

    # Refit best model on full scaled 50-feature data for COS prediction
    best_spec = next((s for s in model_specs if s[0] == best_name), None)
    fitted_model = None
    if best_spec:
        try:
            name, model = best_spec
            model.fit(X_full_s, y)
            fitted_model = model
        except Exception as e:
            logger.debug(f"  [Multivariate] Could not refit best model for COS: {e}")

    # Feature importance from best model (50 features) for per-product/per-brand multi
    TOP_K_FEATURES = 20
    feature_importances = []
    selected_fn = [fn_list[i] for i in selected_indices]
    if fitted_model is not None and selected_fn:
        try:
            if hasattr(fitted_model, 'feature_importances_'):
                imp = np.asarray(fitted_model.feature_importances_, dtype=float)
            elif hasattr(fitted_model, 'coef_'):
                imp = np.abs(np.asarray(fitted_model.coef_).ravel())
            else:
                imp = np.zeros(len(selected_fn))
            if len(imp) >= len(selected_fn):
                for i, fname in enumerate(selected_fn[:len(imp)]):
                    feature_importances.append((fname, float(imp[i])))
                feature_importances.sort(key=lambda x: -x[1])
        except Exception as e:
            logger.debug(f"  [Multivariate] Feature importance: {e}")
    top_k_feature_names = [f[0] for f in feature_importances[:TOP_K_FEATURES]] if feature_importances else []

    logger.info(f"  [Multivariate] Selected {len(selected_names)} features (top by Ridge |coef| on train); best model: {best_name}")

    return {
        'tested_models': tested_models,
        'best_model_name': best_name,
        'best_model_r2': best_holdout_r2,
        'best_model_mse': best_mse,
        'holdout_r2': best_holdout_r2,
        'holdout_mae': best_holdout_mae,
        'overfitting_flag': overfitting_flag,
        'split_type': split_type,
        'feature_names': feature_names or [],
        'fitted_model': fitted_model,
        'top_k_feature_names': top_k_feature_names,
        'feature_importances': feature_importances[:TOP_K_FEATURES],
        'scaler': scaler,
        'selected_indices': selected_indices,
        'selected_feature_names': selected_fn,
    }


def compute_multivariate_cos_per_entity(
    fitted_model,
    X: np.ndarray,
    df_meta: pd.DataFrame,
    holdout_r2: float,
    overfitting_flag: bool = False,
    margin_map: Optional[Dict[str, float]] = None,
    business_metrics: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Tuple[float, float]], float]:
    """
    Compute Multivariate COS per entity (product or brand) from product-level predictions.
    Caps model-derived COS by mathematical max (from business metrics) when available.

    Multivariate models used: LinearRegression, Ridge, Lasso, RandomForest, GradientBoosting.
    Best model is selected by holdout R².

    Args:
        fitted_model: Fitted sklearn regressor (predicts revenue)
        X: Feature matrix (aligned with df_meta rows)
        df_meta: DataFrame with 'Brand', 'Cost', 'Entity' columns
        holdout_r2: Model holdout R² (0-1) for confidence
        overfitting_flag: If True, reduce confidence
        margin_map: Optional {brand: margin_pct} for capping by mathematical max
        business_metrics: Optional dict for calculate_ideal_cos_target

    Returns:
        Tuple of (entity_to_cos_conf dict, global_confidence)
    """
    if fitted_model is None or df_meta is None or X is None or len(X) == 0:
        return {}, 0.0
    if 'Entity' not in df_meta.columns or 'Cost' not in df_meta.columns or 'Brand' not in df_meta.columns:
        return {}, 0.0
    if len(df_meta) != len(X):
        return {}, 0.0

    try:
        pred = fitted_model.predict(X)
        pred = np.maximum(pred, 1e-9)
        df_meta = df_meta.copy()
        df_meta['_pred_rev'] = pred
        df_meta['Cost'] = pd.to_numeric(df_meta['Cost'], errors='coerce').fillna(0)
        agg = df_meta.groupby('Entity', as_index=False).agg({'Cost': 'sum', '_pred_rev': 'sum', 'Brand': 'first'})
        entity_to_cos = {}
        for _, row in agg.iterrows():
            entity = str(row['Entity']).strip()
            brand = str(row['Brand']).strip()
            cost = float(row['Cost'])
            pred_rev = float(row['_pred_rev'])
            if pred_rev > 0:
                model_cos = (cost / pred_rev) * 100
                model_cos = max(0.0, min(100.0, model_cos))
            else:
                model_cos = 0.0
            math_max = None
            brand_key = brand.strip().lower() if brand else ''
            if margin_map is not None and business_metrics is not None and brand_key in margin_map:
                _row = {'Margin_Pct': margin_map[brand_key]}
                math_max = _ideal_cos_for_row(_row, business_metrics)
            if math_max is not None and math_max > 0:
                cos = min(model_cos, math_max)
            else:
                cos = model_cos
            entity_to_cos[entity] = cos

        conf = max(0.0, min(1.0, holdout_r2))
        if overfitting_flag:
            conf = conf * 0.5
        entity_to_cos_conf = {e: (c, conf) for e, c in entity_to_cos.items()}
        # Also compute per-brand multivariate COS (same model, aggregate by Brand)
        agg_brand = df_meta.groupby('Brand', as_index=False).agg({'Cost': 'sum', '_pred_rev': 'sum'})
        brand_to_cos_conf = {}
        for _, row in agg_brand.iterrows():
            brand = str(row['Brand']).strip()
            cost = float(row['Cost'])
            pred_rev = float(row['_pred_rev'])
            if pred_rev > 0 and brand:
                model_cos = (cost / pred_rev) * 100
                model_cos = max(0.0, min(100.0, model_cos))
                brand_key = brand.lower()
                math_max = None
                if margin_map and business_metrics and brand_key in margin_map:
                    _row = {'Margin_Pct': margin_map[brand_key]}
                    math_max = _ideal_cos_for_row(_row, business_metrics)
                cos = min(model_cos, math_max) if (math_max is not None and math_max > 0) else model_cos
                brand_to_cos_conf[brand] = (cos, conf)
        return entity_to_cos_conf, conf, brand_to_cos_conf
    except Exception as e:
        logger.warning(f"  ⚠️  Error computing multivariate COS per entity: {e}")
        return {}, 0.0, {}


def compute_per_entity_multivariate_topk(
    X: np.ndarray,
    y: np.ndarray,
    df_meta: pd.DataFrame,
    dates_arr: Optional[np.ndarray],
    feature_names: List[str],
    top_k_feature_names: List[str],
    *,
    min_n: int = 30,
    margin_map: Optional[Dict[str, float]] = None,
    business_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Tuple[float, float]]:
    """
    Fit a small multivariate model (Ridge, top-K features only) per entity (product).
    Returns entity -> (cos, r2) for entities with enough rows. Used for per-product Multi COS/Rel in HTML.
    """
    if not SKLEARN_AVAILABLE or not top_k_feature_names or not feature_names:
        return {}
    try:
        from sklearn.linear_model import Ridge
    except ImportError:
        return {}
    fn_to_idx = {f: i for i, f in enumerate(feature_names)}
    top_idx = [fn_to_idx[f] for f in top_k_feature_names if f in fn_to_idx]
    if not top_idx:
        return {}
    top_idx = np.array(top_idx)
    if 'Entity' not in df_meta.columns or 'Cost' not in df_meta.columns or 'Brand' not in df_meta.columns:
        return {}
    if len(X) != len(df_meta) or len(y) != len(df_meta):
        return {}
    entity_to_cos_r2 = {}
    for entity, grp in df_meta.groupby('Entity', sort=False):
        entity = str(entity).strip()
        if not entity:
            continue
        _isin = df_meta.index.isin(grp.index)
        mask = np.asarray(_isin)  # Index.isin returns ndarray; avoid .values on ndarray
        n = int(np.sum(mask))
        if n < min_n:
            continue
        X_e = X[mask][:, top_idx]
        y_e = y[mask]
        cost_e = float(df_meta.loc[mask, 'Cost'].sum())
        try:
            model = Ridge(alpha=1.0)
            model.fit(X_e, y_e)
            pred = model.predict(X_e)
            pred = np.maximum(pred, 1e-9)
            total_pred_rev = float(np.sum(pred))
            if total_pred_rev <= 0:
                continue
            model_cos = (cost_e / total_pred_rev) * 100
            model_cos = max(0.0, min(100.0, model_cos))
            r2 = float(r2_score(y_e, pred))
            r2 = max(0.0, min(1.0, r2))
            brand = str(df_meta.loc[mask, 'Brand'].iloc[0]).strip().lower()
            math_max = None
            if margin_map and business_metrics and brand in margin_map:
                _row = {'Margin_Pct': margin_map[brand]}
                math_max = _ideal_cos_for_row(_row, business_metrics)
            cos = min(model_cos, math_max) if (math_max is not None and math_max > 0) else model_cos
            entity_to_cos_r2[entity] = (cos, r2)
        except Exception:
            continue
    return entity_to_cos_r2


def compute_per_brand_multivariate_topk(
    X: np.ndarray,
    y: np.ndarray,
    df_meta: pd.DataFrame,
    dates_arr: Optional[np.ndarray],
    feature_names: List[str],
    top_k_feature_names: List[str],
    *,
    min_n: int = 30,
    margin_map: Optional[Dict[str, float]] = None,
    business_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Tuple[float, float]]:
    """
    Fit a small multivariate model (Ridge, top-K features only) per brand (aggregate by Brand+Date first).
    Returns brand -> (cos, r2) for brands with enough date-level rows. Used for per-brand Multi COS/Rel in HTML.
    """
    if not SKLEARN_AVAILABLE or not top_k_feature_names or not feature_names:
        return {}
    try:
        from sklearn.linear_model import Ridge
    except ImportError:
        return {}
    fn_to_idx = {f: i for i, f in enumerate(feature_names)}
    top_idx = [fn_to_idx[f] for f in top_k_feature_names if f in fn_to_idx]
    if not top_idx:
        return {}
    top_idx = np.array(top_idx)
    if 'Brand' not in df_meta.columns or 'Cost' not in df_meta.columns:
        return {}
    try:
        df = df_meta[['Brand', 'Cost']].copy()
        df['Date'] = pd.to_datetime(dates_arr, errors='coerce') if dates_arr is not None else np.arange(len(df))
        df['y'] = y
        for i, col in enumerate(feature_names):
            if i < X.shape[1]:
                df[col] = X[:, i]
        agg = df.groupby(['Brand', 'Date'], as_index=False).agg(
            {'Cost': 'sum', 'y': 'sum', **{c: 'mean' for c in feature_names if c in df.columns}}
        )
    except Exception:
        return {}
    brand_to_cos_r2 = {}
    for brand in agg['Brand'].dropna().unique():
        brand = str(brand).strip()
        if not brand:
            continue
        sub = agg[agg['Brand'] == brand]
        if len(sub) < min_n:
            continue
        top_cols = [f for f in top_k_feature_names if f in sub.columns]
        if not top_cols:
            continue
        X_b = sub[top_cols].values
        y_b = sub['y'].values
        cost_b = sub['Cost'].values
        try:
            model = Ridge(alpha=1.0)
            model.fit(X_b, y_b)
            pred = model.predict(X_b)
            pred = np.maximum(pred, 1e-9)
            total_pred_rev = float(np.sum(pred))
            if total_pred_rev <= 0:
                continue
            model_cos = (cost_b.sum() / total_pred_rev) * 100
            model_cos = max(0.0, min(100.0, model_cos))
            r2 = float(r2_score(y_b, pred))
            r2 = max(0.0, min(1.0, r2))
            brand_key = brand.lower()
            math_max = None
            if margin_map and business_metrics and brand_key in margin_map:
                _row = {'Margin_Pct': margin_map[brand_key]}
                math_max = _ideal_cos_for_row(_row, business_metrics)
            cos = min(model_cos, math_max) if (math_max is not None and math_max > 0) else model_cos
            brand_to_cos_r2[brand] = (cos, r2)
        except Exception:
            continue
    return brand_to_cos_r2


def _fetch_google_ads_eda_style_single(
    cid_clean: str,
    config: Dict[str, str],
    access_token: str,
    start_date: date,
    end_date: date,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Fetch one date-range chunk. Used by fetch_google_ads_eda_style."""
    q = f"""
        SELECT campaign.name, campaign.status, campaign.advertising_channel_type, campaign.bidding_strategy_type,
               segments.date, segments.device, segments.product_item_id, segments.product_title,
               metrics.clicks, metrics.impressions, metrics.cost_micros, metrics.conversions, metrics.conversions_value,
               metrics.ctr, metrics.average_cpc
        FROM shopping_performance_view
        WHERE segments.date BETWEEN '{start_date:%Y-%m-%d}' AND '{end_date:%Y-%m-%d}'
        ORDER BY segments.date
    """
    url = f"{GOOGLE_ADS_BASE}/customers/{cid_clean}/googleAds:searchStream"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "developer-token": config["developer_token"],
        "Content-Type": "application/json",
    }
    if config.get("login_customer_id"):
        headers["login-customer-id"] = str(config.get("login_customer_id", "") or "").replace("-", "")
    try:
        response = requests.post(url, json={"query": q}, headers=headers, timeout=180)
        response.raise_for_status()
        data = response.json()
        rows = []
        for batch in (data if isinstance(data, list) else [data]):
            for x in (batch.get("results") or []):
                c = x.get("campaign", {})
                s = x.get("segments", {})
                m = x.get("metrics", {})
                cost_m = m.get("costMicros", 0) or m.get("cost_micros", 0)
                rows.append({
                    "Campaign Name": c.get("name", ""),
                    "Date": s.get("date", ""),
                    "Product Item ID": s.get("productItemId", "") or s.get("product_item_id", ""),
                    "Product Title": s.get("productTitle", "") or s.get("product_title", ""),
                    "Clicks": m.get("clicks", 0) or 0,
                    "Impressions": m.get("impressions", 0) or 0,
                    "Cost (USD)": int(cost_m) / 1_000_000 if cost_m else 0,
                    "Conversions": m.get("conversions", 0) or 0,
                    "Conversion Value (USD)": float(m.get("conversionsValue", 0) or m.get("conversions_value", 0) or 0),
                    "Device": s.get("device", ""),
                })
        df = pd.DataFrame(rows)
        if not df.empty:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            if "Product Title" in df.columns:
                df["Product Name"] = df["Product Title"]
        return df, None
    except Exception as e:
        return pd.DataFrame(), {"error": str(e), "customer_id": cid_clean}


def fetch_google_ads_eda_style(
    customer_id: str,
    config: Dict[str, str],
    access_token: str,
    start_date: date,
    end_date: date,
    client_label: str = "Unknown"
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """
    Fetch Google Ads shopping performance using the same method as EDA_5CLIENTS_STANDALONE:
    single request (or chunked when range > ADS_EDA_CHUNK_DAYS), no cache, same GAQL and camelCase response parsing.
    Chunking avoids 500 Internal Server Error for HockeyMonkey, LacrosseMonkey, HockeyMonkey CA on large ranges.
    Returns:
        Tuple of (DataFrame, error_diagnostics dict or None)
    """
    cid_clean = customer_id.replace("-", "")
    total_days = (end_date - start_date).days + 1
    chunks: List[Tuple[date, date]] = []
    if total_days <= ADS_EDA_CHUNK_DAYS:
        chunks = [(start_date, end_date)]
        logger.info(f"  [Ads EDA-style] Requesting searchStream (customer {cid_clean}), {start_date} to {end_date} (no cache)")
    else:
        # Split into ~6-month chunks to avoid 500 Internal Server Error for some accounts
        d = start_date
        while d <= end_date:
            chunk_end = min(d + timedelta(days=ADS_EDA_CHUNK_DAYS - 1), end_date)
            chunks.append((d, chunk_end))
            d = chunk_end + timedelta(days=1)
        logger.info(f"  [Ads EDA-style] Requesting searchStream in {len(chunks)} chunks (customer {cid_clean}), {start_date} to {end_date} (no cache)")
    all_dfs: List[pd.DataFrame] = []
    for i, (chunk_start, chunk_end) in enumerate(chunks):
        if len(chunks) > 1:
            logger.info(f"  [Ads EDA-style] Chunk {i + 1}/{len(chunks)}: {chunk_start} to {chunk_end}")
        df, err = _fetch_google_ads_eda_style_single(cid_clean, config, access_token, chunk_start, chunk_end)
        if err is not None:
            logger.warning(f"  [Ads EDA-style] Error: {err.get('error', err)}")
            return pd.DataFrame(), err
        if not df.empty:
            all_dfs.append(df)
    if not all_dfs:
        return pd.DataFrame(), None
    combined = pd.concat(all_dfs, ignore_index=True)
    if not combined.empty:
        combined = combined.drop_duplicates()
        combined = combined.sort_values("Date").reset_index(drop=True)
    logger.info(f"  [Ads EDA-style] Retrieved {len(combined):,} rows total.")
    if not combined.empty and "Cost (USD)" in combined.columns:
        _ct = float(pd.to_numeric(combined["Cost (USD)"], errors="coerce").fillna(0).sum())
        _cv = float(pd.to_numeric(combined.get("Conversion Value (USD)", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
        logger.info("  [Ads EDA-style] Cost total=$%.2f, Conversion Value total=$%.2f", _ct, _cv)
    if not combined.empty:
        cache_path = get_cache_path("googleads", client_label, f"{customer_id}_{start_date}_{end_date}")
        save_cached_data(combined, cache_path)
        logger.info(f"  [Ads EDA-style] Saved to cache ({cache_path.name}).")
    return combined, None


def fetch_google_ads_shopping_performance_standalone(
    customer_id: str,
    config: Dict[str, str],
    access_token: str,
    start_date: date,
    end_date: date,
    use_cache: bool = True,
    client_label: str = "Unknown"
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """
    Fetch Google Ads shopping performance data with FULL vs SIMPLIFIED query handling.
    Returns:
        Tuple of (DataFrame, error_diagnostics dict)
    """
    # Check cache
    cache_path = get_cache_path("googleads", client_label, f"{customer_id}_{start_date}_{end_date}")
    if use_cache:
        cached_data = load_cached_data(cache_path)
        if cached_data is not None:
            logger.info(f"  ✅ Loaded {len(cached_data):,} Google Ads rows from cache")
            date_cols = [col for col in cached_data.columns if col.lower() == 'date']
            if date_cols:
                logger.info(f"  ✅ Date column confirmed in cached data: {cached_data[date_cols[0]].notna().sum():,} non-null values")
            
            # Log data quality from cache
            if 'Cost (USD)' in cached_data.columns:
                cost_total = pd.to_numeric(cached_data['Cost (USD)'], errors='coerce').fillna(0).sum()
                logger.info(f"  📊 Cached Google Ads Data Quality:")
                logger.info(f"     • Cost (USD) total: ${cost_total:,.2f}")
                if cost_total == 0:
                    logger.warning(f"     ⚠️  Cached Cost (USD) is ZERO")
            
            if 'Conversion Value (USD)' in cached_data.columns:
                conv_value_total = pd.to_numeric(cached_data['Conversion Value (USD)'], errors='coerce').fillna(0).sum()
                logger.info(f"     • Conversion Value (USD) total: ${conv_value_total:,.2f}")
                if conv_value_total == 0:
                    logger.warning(f"     ⚠️  Cached Conversion Value (USD) is ZERO - GA4 Revenue fallback will be used")
            
            return cached_data, None

    if not use_cache:
        logger.info(f"  🔄 FRESH FETCH MODE: Fetching Google Ads data fresh from API (cache bypassed)")
    logger.info(f"  📡 Fetching Google Ads data (Customer ID: {customer_id})...")

    customer_id_clean = customer_id.replace("-", "")
    # Determine whether to start with a FULL or SIMPLIFIED query.  In the original pipeline,
    # accounts in the LIMITED_FIELDS_CUSTOMERS list require the simplified query, whereas
    # all others attempt a full query first.  The query may later be switched to simplified
    # if a full query results in a 400 error.
    is_limited_account = customer_id_clean in LIMITED_FIELDS_CUSTOMERS
    # -------------------------------------------------------------------------
    # NOTE: Always start with the simplified GAQL query.  This mirrors the
    # behaviour of the standalone EDA script by avoiding the full query and any
    # initial probes.  Using the simplified query consistently ensures we
    # request the same set of fields (product_item_id, product_title, clicks,
    # impressions, cost_micros, conversions, conversion_value, ctr, average_cpc)
    # regardless of whether the account is flagged as limited fields.  The
    # diagnostic fields below still record the limited account status, but
    # query_type is forced to SIMPLIFIED for clarity.
    use_full_query = False
    logger.info(
        "  [Ads] use_cache=%s | is_limited_fields=%s | initial query_type=%s",
        use_cache,
        is_limited_account,
        "FULL" if use_full_query else "SIMPLIFIED",
    )

    error_diagnostics = {
        "customer_id_original": customer_id,
        "customer_id_cleaned": customer_id_clean,
        "use_full_query": use_full_query,
        "is_limited_fields_account": is_limited_account,
        # Always record SIMPLIFIED as the initial query type since we never
        # attempt a full query in this mode.
        "query_type": "SIMPLIFIED",
        "fetch_start": str(start_date),
        "fetch_end": str(end_date),
        "limited_fields_list": list(LIMITED_FIELDS_CUSTOMERS),
        "query_switched": False,
        "switch_reason": None,
    }

    # Cap date range and paginate into chunks to avoid MemoryError on large accounts (e.g. HockeyMonkey CA/US)
    fetch_start = start_date
    fetch_end = end_date
    if (fetch_end - fetch_start).days > GOOGLE_ADS_MAX_DAYS:
        fetch_start = fetch_end - timedelta(days=GOOGLE_ADS_MAX_DAYS)
        logger.warning(f"  ⚠️  Capping Google Ads date range to 3.5 years to reduce memory (requested start {start_date})")
    logger.info(f"     Date range: {fetch_start} to {fetch_end}")

    def _ads_json_key(d: dict, snake_key: str, default=None):
        """Get value from Google Ads REST API JSON; API returns lowerCamelCase (e.g. costMicros), we also accept snake_case."""
        if not d:
            return default
        v = d.get(snake_key)
        if v is not None:
            return v
        parts = snake_key.split("_")
        camel = parts[0].lower() + "".join(p.capitalize() for p in parts[1:])
        return d.get(camel, default)

    def _build_query(c_start: date, c_end: date, simplified: bool) -> str:
        if simplified:
            return f"""
                SELECT campaign.name, campaign.status, campaign.advertising_channel_type, campaign.bidding_strategy_type, campaign.campaign_budget,
                segments.date, segments.device, segments.product_item_id, segments.product_title,
                metrics.clicks, metrics.impressions, metrics.cost_micros, metrics.conversions, metrics.conversions_value, metrics.ctr, metrics.average_cpc
                FROM shopping_performance_view
                WHERE segments.date BETWEEN '{c_start.strftime("%Y-%m-%d")}' AND '{c_end.strftime("%Y-%m-%d")}'
                ORDER BY segments.date, campaign.name
            """
        return f"""
            SELECT campaign.name, campaign.status, campaign.advertising_channel_type, campaign.bidding_strategy_type, campaign.campaign_budget,
            segments.date, segments.device, segments.network_type, segments.product_item_id, segments.product_title,
            metrics.clicks, metrics.impressions, metrics.cost_micros, metrics.conversions, metrics.conversions_value, metrics.ctr, metrics.average_cpc,
            metrics.search_impression_share, metrics.search_rank_lost_impression_share, metrics.search_budget_lost_impression_share
            FROM shopping_performance_view
            WHERE segments.date BETWEEN '{c_start.strftime("%Y-%m-%d")}' AND '{c_end.strftime("%Y-%m-%d")}'
            ORDER BY segments.date, campaign.name
        """

    customer_path = customer_id.replace("-", "")
    url = f"{GOOGLE_ADS_BASE}/customers/{customer_path}/googleAds:searchStream"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "developer-token": config["developer_token"],
        "Content-Type": "application/json",
    }
    if config.get("login_customer_id"):
        headers["login-customer-id"] = str(config.get("login_customer_id", "") or "").replace("-", "")

    rows = []
    query_switched = False
    # Always use the simplified query.  We override the dynamic determination so
    # that the pipeline consistently requests the same fields regardless of
    # account status.  See the comment above where use_full_query is forced to
    # False for rationale.
    use_simplified = True

    # In this simplified mode we do not attempt any probe with a full query.  The
    # 400-error fallback below remains in place, but since use_full_query is
    # always False the fallback to simplified will never be triggered.  The
    # fallback logic for campaign/customer level remains unchanged.

    try:
        d = fetch_start
        while d < fetch_end:
            c_end = min(d + timedelta(days=GOOGLE_ADS_CHUNK_DAYS), fetch_end)
            q = _build_query(d, c_end, use_simplified)
            payload = {"query": q}
            response = requests.post(url, json=payload, headers=headers, timeout=180)

            if response.status_code == 400 and use_full_query and not use_simplified:
                # If a full query results in a 400 Bad Request, automatically
                # switch to the simplified query for the remaining chunks.
                logger.warning(
                    "  ⚠️  400 Bad Request - switching to SIMPLIFIED query for remaining chunks"
                )
                use_simplified = True
                query_switched = True
                error_diagnostics["query_switched"] = True
                error_diagnostics[
                    "switch_reason"
                ] = "400 Bad Request - automatic fallback to simplified query"
                error_diagnostics["query_type"] = "SIMPLIFIED (fallback after 400 error)"
                q = _build_query(d, c_end, True)
                payload = {"query": q}
                response = requests.post(
                    url, json=payload, headers=headers, timeout=180
                )

            response.raise_for_status()
            data = response.json()

            for batch in (data if isinstance(data, list) else [data]):
                results = batch.get("results", []) if isinstance(batch, dict) else []
                for x in results:
                    row = {}
                    camp = x.get("campaign", {})
                    row["Campaign Name"] = _ads_json_key(camp, "name", "") or ""
                    row["Campaign Status"] = _ads_json_key(camp, "status", "") or ""
                    row["Campaign Type"] = _ads_json_key(camp, "advertising_channel_type", "") or ""
                    row["Bidding Strategy"] = _ads_json_key(camp, "bidding_strategy_type", "") or ""

                    seg = x.get("segments", {})
                    row["Date"] = _ads_json_key(seg, "date", "") or ""
                    row["Device"] = _ads_json_key(seg, "device", "") or ""
                    if use_full_query and not query_switched:
                        row["Network Type"] = _ads_json_key(seg, "network_type", "") or ""

                    row["Product Item ID"] = _ads_json_key(seg, "product_item_id", "") or ""
                    row["Product Title"] = _ads_json_key(seg, "product_title", "") or ""

                    m = x.get("metrics", {})
                    row["Clicks"] = _ads_json_key(m, "clicks", 0) or 0
                    row["Impressions"] = _ads_json_key(m, "impressions", 0) or 0
                    cost_micros = _ads_json_key(m, "cost_micros", 0) or 0
                    row["Cost (USD)"] = int(cost_micros) / 1_000_000 if cost_micros else 0
                    row["Conversions"] = _ads_json_key(m, "conversions", 0) or 0
                    cv = _ads_json_key(m, "conversions_value", 0) or 0
                    row["Conversion Value (USD)"] = float(cv) if cv else 0
                    row["CTR (%)"] = (_ads_json_key(m, "ctr", 0) or 0) * 100
                    acpc = _ads_json_key(m, "average_cpc") or {}
                    micros = _ads_json_key(acpc, "micros", 0) if isinstance(acpc, dict) else 0
                    row["Avg CPC (USD)"] = int(micros) / 1_000_000 if micros else 0

                    if use_full_query and not query_switched:
                        row["Search Impression Share"] = _ads_json_key(m, "search_impression_share")
                        row["Search Rank Lost Impression Share"] = _ads_json_key(m, "search_rank_lost_impression_share")
                        row["Search Budget Lost Impression Share"] = _ads_json_key(m, "search_budget_lost_impression_share")

                    rows.append(row)

            d = c_end

        df = pd.DataFrame(rows)
        logger.info("  [Ads] shopping_performance_view: retrieved %d rows.", len(rows))
        if not df.empty and "Cost (USD)" in df.columns:
            _ct = float(pd.to_numeric(df["Cost (USD)"], errors="coerce").fillna(0).sum())
            _cv = float(pd.to_numeric(df.get("Conversion Value (USD)", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
            _pt = (df.get("Product Title", pd.Series(dtype=object)).astype(str).str.strip() != "").any()
            logger.info("  [Ads] shopping_performance_view: Cost total=$%.2f, Conv total=$%.2f, Product Title present=%s", _ct, _cv, _pt)

        # If rows were returned, return the shopping data without attempting campaign/customer fallbacks.
        if not df.empty:
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            if "Product Title" in df.columns:
                df["Product Name"] = df["Product Title"]
            error_diagnostics["success"] = True
            error_diagnostics["rows_retrieved"] = len(df)
            if use_cache:
                save_cached_data(df, cache_path)
                logger.info(f"  💾 Cached Google Ads data to {cache_path.name}")
            return df, error_diagnostics
        # If df is empty at this point, allow the fallback logic below to build a dataset
        # from campaign or customer-level reports.  Do not return early here.

        # When Shopping returns 0 rows for LIMITED_FIELDS/SIMPLIFIED, build from campaign or customer
        if df.empty and (customer_id_clean in LIMITED_FIELDS_CUSTOMERS or use_simplified or query_switched):
            logger.info("  [Ads] Shopping returned 0 rows; building from campaign/customer fallbacks.")
            try:
                camp_rows = []
                logger.info("  [Ads] Empty-df build: trying campaign (SHOPPING/PMax)...")
                d = fetch_start
                while d < fetch_end:
                    c_end = min(d + timedelta(days=GOOGLE_ADS_CHUNK_DAYS), fetch_end)
                    q_camp = f"""
                        SELECT campaign.name, segments.date, metrics.cost_micros, metrics.conversions_value
                        FROM campaign
                        WHERE segments.date BETWEEN '{d.strftime("%Y-%m-%d")}' AND '{c_end.strftime("%Y-%m-%d")}'
                          AND campaign.advertising_channel_type IN ('SHOPPING', 'PERFORMANCE_MAX')
                        ORDER BY segments.date
                    """
                    resp = requests.post(url, json={"query": q_camp}, headers=headers, timeout=180)
                    resp.raise_for_status()
                    data = resp.json()
                    for batch in (data if isinstance(data, list) else [data]):
                        for x in (batch.get("results", []) if isinstance(batch, dict) else []):
                            seg = x.get("segments", {})
                            m = x.get("metrics", {})
                            cost_m = _ads_json_key(m, "cost_micros") or 0
                            cv = _ads_json_key(m, "conversions_value") or 0
                            camp_rows.append({
                                "Date": _ads_json_key(seg, "date"),
                                "Cost (USD)": int(cost_m) / 1_000_000 if cost_m else 0,
                                "Conversion Value (USD)": float(cv) if cv else 0,
                            })
                    d = c_end
                if camp_rows:
                    camp_df = pd.DataFrame(camp_rows)
                    camp_df["Date"] = pd.to_datetime(camp_df["Date"], errors="coerce")
                    by_date = camp_df.groupby("Date", as_index=False).agg({"Cost (USD)": "sum", "Conversion Value (USD)": "sum"})
                    tot_c = by_date["Cost (USD)"].sum()
                    logger.info("  [Ads] Empty-df build: campaign (SHOPPING/PMax) → rows=%d, tot_c=$%.2f", len(camp_rows), tot_c)
                    if tot_c > 0:
                        built_rows = [
                            {"Campaign Name": "", "Campaign Status": "", "Campaign Type": "SHOPPING", "Bidding Strategy": "", "Date": r["Date"], "Device": "", "Product Item ID": "", "Product Title": "All (campaign-level)", "Clicks": 0, "Impressions": 0, "Cost (USD)": r["Cost (USD)"], "Conversions": 0, "Conversion Value (USD)": r["Conversion Value (USD)"], "CTR (%)": 0, "Avg CPC (USD)": 0}
                            for _, r in by_date.iterrows()
                        ]
                        df = pd.DataFrame(built_rows)
                        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                        df["Product Name"] = df["Product Title"]
                        logger.info("  ✅ Shopping returned 0 rows — built Ads df from campaign-level (SHOPPING/PMax) fallback.")
                        error_diagnostics["built_from_campaign_fallback"] = True
                # If filtered campaign gave no/zero cost, retry campaign WITHOUT advertising_channel_type filter
                if df.empty:
                    logger.info("  [Ads] Empty-df build: trying campaign (all types)...")
                    try:
                        camp_rows_u = []
                        d = fetch_start
                        while d < fetch_end:
                            c_end = min(d + timedelta(days=GOOGLE_ADS_CHUNK_DAYS), fetch_end)
                            q_camp_u = f"""
                                SELECT campaign.name, segments.date, metrics.cost_micros, metrics.conversions_value
                                FROM campaign
                                WHERE segments.date BETWEEN '{d.strftime("%Y-%m-%d")}' AND '{c_end.strftime("%Y-%m-%d")}'
                                ORDER BY segments.date
                            """
                            resp = requests.post(url, json={"query": q_camp_u}, headers=headers, timeout=180)
                            resp.raise_for_status()
                            data = resp.json()
                            for batch in (data if isinstance(data, list) else [data]):
                                for x in (batch.get("results", []) if isinstance(batch, dict) else []):
                                    seg = x.get("segments", {})
                                    m = x.get("metrics", {})
                                    cost_m = _ads_json_key(m, "cost_micros") or 0
                                    cv = _ads_json_key(m, "conversions_value") or 0
                                    camp_rows_u.append({"Date": _ads_json_key(seg, "date"), "Cost (USD)": int(cost_m) / 1_000_000 if cost_m else 0, "Conversion Value (USD)": float(cv) if cv else 0})
                            d = c_end
                        if camp_rows_u:
                            camp_df_u = pd.DataFrame(camp_rows_u)
                            camp_df_u["Date"] = pd.to_datetime(camp_df_u["Date"], errors="coerce")
                            by_date_u = camp_df_u.groupby("Date", as_index=False).agg({"Cost (USD)": "sum", "Conversion Value (USD)": "sum"})
                            tot_c_u = by_date_u["Cost (USD)"].sum()
                            logger.info("  [Ads] Empty-df build: campaign (all types) → rows=%d, tot_c=$%.2f", len(camp_rows_u), tot_c_u)
                            if tot_c_u > 0:
                                built_rows = [{"Campaign Name": "", "Campaign Status": "", "Campaign Type": "", "Bidding Strategy": "", "Date": r["Date"], "Device": "", "Product Item ID": "", "Product Title": "All (campaign-level, all types)", "Clicks": 0, "Impressions": 0, "Cost (USD)": r["Cost (USD)"], "Conversions": 0, "Conversion Value (USD)": r["Conversion Value (USD)"], "CTR (%)": 0, "Avg CPC (USD)": 0} for _, r in by_date_u.iterrows()]
                                df = pd.DataFrame(built_rows)
                                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                                df["Product Name"] = df["Product Title"]
                                logger.info("  ✅ Shopping returned 0 rows — built Ads df from campaign-level (all types) fallback.")
                                error_diagnostics["built_from_campaign_fallback"] = True
                                error_diagnostics["built_from_campaign_unfiltered"] = True
                    except Exception:
                        pass  # continue to customer
                if df.empty:
                    logger.info("  [Ads] Empty-df build: trying customer...")
                    cust_rows = []
                    d = fetch_start
                    while d < fetch_end:
                        c_end = min(d + timedelta(days=GOOGLE_ADS_CHUNK_DAYS), fetch_end)
                        q_cust = f"""
                            SELECT segments.date, metrics.cost_micros, metrics.conversions_value
                            FROM customer
                            WHERE segments.date BETWEEN '{d.strftime("%Y-%m-%d")}' AND '{c_end.strftime("%Y-%m-%d")}'
                        """
                        resp = requests.post(url, json={"query": q_cust}, headers=headers, timeout=180)
                        resp.raise_for_status()
                        data = resp.json()
                        for batch in (data if isinstance(data, list) else [data]):
                            for x in (batch.get("results", []) if isinstance(batch, dict) else []):
                                seg = x.get("segments", {})
                                m = x.get("metrics", {})
                                cost_m = _ads_json_key(m, "cost_micros") or 0
                                cv = _ads_json_key(m, "conversions_value") or 0
                                cust_rows.append({"Date": _ads_json_key(seg, "date"), "Cost (USD)": int(cost_m) / 1_000_000 if cost_m else 0, "Conversion Value (USD)": float(cv) if cv else 0})
                        d = c_end
                    if cust_rows:
                        cust_df = pd.DataFrame(cust_rows)
                        cust_df["Date"] = pd.to_datetime(cust_df["Date"], errors="coerce")
                        by_date_c = cust_df.groupby("Date", as_index=False).agg({"Cost (USD)": "sum", "Conversion Value (USD)": "sum"})
                        tot_c = by_date_c["Cost (USD)"].sum()
                        logger.info("  [Ads] Empty-df build: customer → rows=%d, tot_c=$%.2f", len(cust_rows), tot_c)
                        if tot_c > 0:
                            built_rows = [
                                {"Campaign Name": "", "Campaign Status": "", "Campaign Type": "", "Bidding Strategy": "", "Date": r["Date"], "Device": "", "Product Item ID": "", "Product Title": "All (customer-level)", "Clicks": 0, "Impressions": 0, "Cost (USD)": r["Cost (USD)"], "Conversions": 0, "Conversion Value (USD)": r["Conversion Value (USD)"], "CTR (%)": 0, "Avg CPC (USD)": 0}
                                for _, r in by_date_c.iterrows()
                            ]
                            df = pd.DataFrame(built_rows)
                            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                            df["Product Name"] = df["Product Title"]
                            logger.info("  ✅ Shopping returned 0 rows — built Ads df from customer-level fallback.")
                            error_diagnostics["built_from_customer_fallback"] = True
            except Exception as e:
                logger.warning("  ⚠️  Building from campaign/customer when Shopping was empty failed: %s", e)

        if not df.empty:
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"], errors='coerce')
            if "Product Title" in df.columns:
                df["Product Name"] = df["Product Title"]

            # Fallback: when Shopping report has all-zero Cost (and Conv), try campaign-level report
            # (LIMITED_FIELDS / SIMPLIFIED often get 0 from shopping_performance_view; campaign can have cost)
            cost_any = (pd.to_numeric(df.get("Cost (USD)", 0), errors="coerce").fillna(0) > 0).any()
            if not cost_any and (customer_id_clean in LIMITED_FIELDS_CUSTOMERS or use_simplified or query_switched):
                logger.info("  🔄 Shopping Cost/Conversion Value all zero — trying campaign-level (SHOPPING/PMax) fallback...")
                camp_rows = []
                try:
                    d = fetch_start
                    while d < fetch_end:
                        c_end = min(d + timedelta(days=GOOGLE_ADS_CHUNK_DAYS), fetch_end)
                        q_camp = f"""
                            SELECT campaign.name, segments.date, metrics.cost_micros, metrics.conversions_value
                            FROM campaign
                            WHERE segments.date BETWEEN '{d.strftime("%Y-%m-%d")}' AND '{c_end.strftime("%Y-%m-%d")}'
                              AND campaign.advertising_channel_type IN ('SHOPPING', 'PERFORMANCE_MAX')
                            ORDER BY segments.date
                        """
                        resp = requests.post(url, json={"query": q_camp}, headers=headers, timeout=180)
                        resp.raise_for_status()
                        data = resp.json()
                        for batch in (data if isinstance(data, list) else [data]):
                            for x in (batch.get("results", []) if isinstance(batch, dict) else []):
                                seg = x.get("segments", {})
                                m = x.get("metrics", {})
                                cost_m = _ads_json_key(m, "cost_micros") or 0
                                cv = _ads_json_key(m, "conversions_value") or 0
                                camp_rows.append({
                                    "Date": _ads_json_key(seg, "date"),
                                    "Cost (USD)": int(cost_m) / 1_000_000 if cost_m else 0,
                                    "Conversion Value (USD)": float(cv) if cv else 0,
                                })
                        d = c_end
                    if camp_rows:
                        camp_df = pd.DataFrame(camp_rows)
                        camp_df["Date"] = pd.to_datetime(camp_df["Date"], errors="coerce")
                        by_date = camp_df.groupby("Date", as_index=False).agg({"Cost (USD)": "sum", "Conversion Value (USD)": "sum"})
                        tot_c = by_date["Cost (USD)"].sum()
                        logger.info("  [Ads] Fallback: campaign (SHOPPING/PMax) → rows=%d, tot_c=$%.2f", len(camp_rows), tot_c)
                        if tot_c > 0:
                            by_date = by_date.rename(columns={"Cost (USD)": "_Cost_c", "Conversion Value (USD)": "_Conv_c"})
                            df["_n"] = df.groupby("Date")["Date"].transform("count").clip(lower=1)
                            df = df.merge(by_date, on="Date", how="left")
                            df["Cost (USD)"] = np.where(
                                pd.to_numeric(df["Cost (USD)"], errors="coerce").fillna(0) <= 0,
                                df["_Cost_c"].fillna(0) / df["_n"],
                                df["Cost (USD)"],
                            )
                            df["Conversion Value (USD)"] = np.where(
                                pd.to_numeric(df["Conversion Value (USD)"], errors="coerce").fillna(0) <= 0,
                                df["_Conv_c"].fillna(0) / df["_n"],
                                df["Conversion Value (USD)"],
                            )
                            df = df.drop(columns=["_n", "_Cost_c", "_Conv_c"], errors="ignore")
                            logger.info(f"  ✅ Campaign-level (SHOPPING/PMax) fallback: backfilled Cost (total ${tot_c:,.2f}) and Conversion Value.")
                            error_diagnostics["campaign_fallback_applied"] = True
                            error_diagnostics["campaign_fallback_cost_total"] = float(tot_c)
                        else:
                            logger.warning("  ⚠️  Campaign-level (SHOPPING/PMax) report also had zero Cost — no backfill.")
                    else:
                        logger.warning("  ⚠️  Campaign-level (SHOPPING/PMax) query returned no rows — no backfill.")
                except Exception as e:
                    logger.warning(f"  ⚠️  Campaign-level (SHOPPING/PMax) fallback failed: {e} — leaving Cost/Conversion Value as-is.")

                # If filtered campaign gave no/zero cost, retry campaign WITHOUT advertising_channel_type filter
                cost_any_now = (pd.to_numeric(df.get("Cost (USD)", 0), errors="coerce").fillna(0) > 0).any()
                if not cost_any_now:
                    logger.info("  🔄 Trying campaign-level fallback (all campaign types)...")
                    camp_rows_u = []
                    try:
                        d = fetch_start
                        while d < fetch_end:
                            c_end = min(d + timedelta(days=GOOGLE_ADS_CHUNK_DAYS), fetch_end)
                            q_camp_u = f"""
                                SELECT campaign.name, segments.date, metrics.cost_micros, metrics.conversions_value
                                FROM campaign
                                WHERE segments.date BETWEEN '{d.strftime("%Y-%m-%d")}' AND '{c_end.strftime("%Y-%m-%d")}'
                                ORDER BY segments.date
                            """
                            resp = requests.post(url, json={"query": q_camp_u}, headers=headers, timeout=180)
                            resp.raise_for_status()
                            data = resp.json()
                            for batch in (data if isinstance(data, list) else [data]):
                                for x in (batch.get("results", []) if isinstance(batch, dict) else []):
                                    seg = x.get("segments", {})
                                    m = x.get("metrics", {})
                                    cost_m = _ads_json_key(m, "cost_micros") or 0
                                    cv = _ads_json_key(m, "conversions_value") or 0
                                    camp_rows_u.append({"Date": _ads_json_key(seg, "date"), "Cost (USD)": int(cost_m) / 1_000_000 if cost_m else 0, "Conversion Value (USD)": float(cv) if cv else 0})
                            d = c_end
                        if camp_rows_u:
                            camp_df_u = pd.DataFrame(camp_rows_u)
                            camp_df_u["Date"] = pd.to_datetime(camp_df_u["Date"], errors="coerce")
                            by_date_u = camp_df_u.groupby("Date", as_index=False).agg({"Cost (USD)": "sum", "Conversion Value (USD)": "sum"})
                            tot_c_u = by_date_u["Cost (USD)"].sum()
                            logger.info("  [Ads] Fallback: campaign (all types) → rows=%d, tot_c=$%.2f", len(camp_rows_u), tot_c_u)
                            if tot_c_u > 0:
                                by_date_u = by_date_u.rename(columns={"Cost (USD)": "_Cost_c", "Conversion Value (USD)": "_Conv_c"})
                                df["_n"] = df.groupby("Date")["Date"].transform("count").clip(lower=1)
                                df = df.merge(by_date_u, on="Date", how="left")
                                df["Cost (USD)"] = np.where(pd.to_numeric(df["Cost (USD)"], errors="coerce").fillna(0) <= 0, df["_Cost_c"].fillna(0) / df["_n"], df["Cost (USD)"])
                                df["Conversion Value (USD)"] = np.where(pd.to_numeric(df["Conversion Value (USD)"], errors="coerce").fillna(0) <= 0, df["_Conv_c"].fillna(0) / df["_n"], df["Conversion Value (USD)"])
                                df = df.drop(columns=["_n", "_Cost_c", "_Conv_c"], errors="ignore")
                                logger.info(f"  ✅ Campaign-level (all types) fallback: backfilled Cost (total ${tot_c_u:,.2f}) and Conversion Value.")
                                error_diagnostics["campaign_fallback_applied"] = True
                                error_diagnostics["campaign_fallback_cost_total"] = float(tot_c_u)
                                error_diagnostics["campaign_fallback_unfiltered"] = True
                    except Exception as e:
                        logger.warning(f"  ⚠️  Campaign-level (all types) fallback failed: {e}")

                # If still no cost, try customer-level (all channels) as last resort
                cost_any_now = (pd.to_numeric(df.get("Cost (USD)", 0), errors="coerce").fillna(0) > 0).any()
                if not cost_any_now:
                    logger.info("  🔄 Trying customer-level fallback...")
                    cust_rows = []
                    try:
                        d = fetch_start
                        while d < fetch_end:
                            c_end = min(d + timedelta(days=GOOGLE_ADS_CHUNK_DAYS), fetch_end)
                            q_cust = f"""
                                SELECT segments.date, metrics.cost_micros, metrics.conversions_value
                                FROM customer
                                WHERE segments.date BETWEEN '{d.strftime("%Y-%m-%d")}' AND '{c_end.strftime("%Y-%m-%d")}'
                            """
                            resp = requests.post(url, json={"query": q_cust}, headers=headers, timeout=180)
                            resp.raise_for_status()
                            data = resp.json()
                            for batch in (data if isinstance(data, list) else [data]):
                                for x in (batch.get("results", []) if isinstance(batch, dict) else []):
                                    seg = x.get("segments", {})
                                    m = x.get("metrics", {})
                                    cost_m = _ads_json_key(m, "cost_micros") or 0
                                    cv = _ads_json_key(m, "conversions_value") or 0
                                    cust_rows.append({
                                        "Date": _ads_json_key(seg, "date"),
                                        "Cost (USD)": int(cost_m) / 1_000_000 if cost_m else 0,
                                        "Conversion Value (USD)": float(cv) if cv else 0,
                                    })
                            d = c_end
                        if cust_rows:
                            cust_df = pd.DataFrame(cust_rows)
                            cust_df["Date"] = pd.to_datetime(cust_df["Date"], errors="coerce")
                            by_date_c = cust_df.groupby("Date", as_index=False).agg({"Cost (USD)": "sum", "Conversion Value (USD)": "sum"})
                            tot_c = by_date_c["Cost (USD)"].sum()
                            logger.info("  [Ads] Fallback: customer → rows=%d, tot_c=$%.2f", len(cust_rows), tot_c)
                            if tot_c > 0:
                                by_date_c = by_date_c.rename(columns={"Cost (USD)": "_Cost_c", "Conversion Value (USD)": "_Conv_c"})
                                df["_n"] = df.groupby("Date")["Date"].transform("count").clip(lower=1)
                                df = df.merge(by_date_c, on="Date", how="left")
                                df["Cost (USD)"] = np.where(
                                    pd.to_numeric(df["Cost (USD)"], errors="coerce").fillna(0) <= 0,
                                    df["_Cost_c"].fillna(0) / df["_n"],
                                    df["Cost (USD)"],
                                )
                                df["Conversion Value (USD)"] = np.where(
                                    pd.to_numeric(df["Conversion Value (USD)"], errors="coerce").fillna(0) <= 0,
                                    df["_Conv_c"].fillna(0) / df["_n"],
                                    df["Conversion Value (USD)"],
                                )
                                df = df.drop(columns=["_n", "_Cost_c", "_Conv_c"], errors="ignore")
                                logger.info(f"  ✅ Customer-level fallback: backfilled Cost (total ${tot_c:,.2f}) and Conversion Value.")
                                error_diagnostics["customer_fallback_applied"] = True
                                error_diagnostics["customer_fallback_cost_total"] = float(tot_c)
                            else:
                                logger.warning("  ⚠️  Customer-level report also had zero Cost — no backfill.")
                        else:
                            logger.warning("  ⚠️  Customer-level query returned no rows — no backfill.")
                    except Exception as e:
                        logger.warning(f"  ⚠️  Customer-level fallback failed: {e} — leaving Cost/Conversion Value as-is.")

        if not df.empty and "Cost (USD)" in df.columns:
            _dc = float(pd.to_numeric(df["Cost (USD)"], errors="coerce").fillna(0).sum())
            _dv = float(pd.to_numeric(df.get("Conversion Value (USD)", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
            logger.info("  [Ads] Done: rows=%d, Cost total=$%.2f, Conv total=$%.2f", len(df), _dc, _dv)
        else:
            logger.info("  [Ads] Done: rows=%d (no Cost/Conv or empty).", len(df) if not df.empty else 0)

        error_diagnostics['success'] = True
        error_diagnostics['rows_retrieved'] = len(df)

        if use_cache and not df.empty:
            save_cached_data(df, cache_path)
            logger.info(f"  💾 Cached Google Ads data to {cache_path.name}")

        return df, error_diagnostics

    except requests.exceptions.HTTPError as e:
        error_msg = str(e)
        status_code = e.response.status_code if e.response else None
        logger.error(f"  ❌ HTTP Error {status_code}: {error_msg}")
        error_diagnostics['success'] = False
        error_diagnostics['error'] = error_msg
        error_diagnostics['status_code'] = status_code
        if e.response:
            try:
                error_diagnostics['error_details'] = e.response.json()
            except Exception:
                error_diagnostics['error_details'] = e.response.text
        return pd.DataFrame(), error_diagnostics

    except Exception as e:
        logger.error(f"  ❌ Error fetching Google Ads data: {e}")
        import traceback
        logger.error(traceback.format_exc())
        error_diagnostics['success'] = False
        error_diagnostics['error'] = str(e)
        return pd.DataFrame(), error_diagnostics


def ga4_authenticate_standalone() -> Optional[BetaAnalyticsDataClient]:
    """Authenticate GA4 and return client."""
    if not GA4_AVAILABLE:
        logger.warning("  ⚠️  GA4 libraries not available")
        return None
    
    if not CONFIG_PATH.exists():
        logger.warning(f"  ⚠️  Config file not found: {CONFIG_PATH}")
        return None
    
    try:
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding='utf-8'))
        ga4_config = config.get("ga4", {})
        
        if not ga4_config.get("refresh_token"):
            logger.warning("  ⚠️  GA4 config missing refresh_token")
            return None
        
        logger.info("  [GA4] Authenticating (ga4 section in config)...")
        creds = Credentials(
            token=None,
            refresh_token=ga4_config.get("refresh_token"),
            token_uri=TOKEN_URL,
            client_id=ga4_config.get("client_id"),
            client_secret=ga4_config.get("client_secret"),
            scopes=["https://www.googleapis.com/auth/analytics.readonly"]
        )
        logger.info("  [GA4] Auth OK.")
        return BetaAnalyticsDataClient(credentials=creds)
    except Exception as e:
        logger.error(f"  ❌ Error creating GA4 client: {e}")
        return None


def fetch_ga4_product_data_standalone(
    ga4_id: str,
    client: BetaAnalyticsDataClient,
    start_date: date,
    end_date: date,
    use_cache: bool = True,
    client_label: str = "Unknown"
) -> Optional[pd.DataFrame]:
    """
    Fetch GA4 product data (itemName) with fallback to date-only if product-level unavailable.
    
    Returns:
        DataFrame with GA4 data or None if error
    """
    if not GA4_AVAILABLE:
        logger.warning("  ⚠️  GA4 libraries not available - cannot fetch GA4 data")
        return None
    
    # Check cache
    cache_path = get_cache_path("ga4_product", client_label, f"{ga4_id}_{start_date}_{end_date}")
    logger.info("  [GA4] Checking cache...")
    if use_cache:
        cached_data = load_cached_data(cache_path)
        if cached_data is not None:
            logger.info(f"  [GA4] Cache hit — using {len(cached_data):,} rows from cache.")
            
            # Log data quality from cache
            if 'GA4 Revenue' in cached_data.columns:
                ga4_revenue_total = pd.to_numeric(cached_data['GA4 Revenue'], errors='coerce').fillna(0).sum()
                logger.info(f"  📊 Cached GA4 Data Quality:")
                logger.info(f"     • GA4 Revenue total: ${ga4_revenue_total:,.2f}")
                if ga4_revenue_total > 0:
                    logger.info(f"     ✅ GA4 Revenue available for fallback if needed")
            
            return cached_data
    
    if not use_cache:
        logger.info(f"  🔄 FRESH FETCH MODE: Fetching GA4 data fresh from API (cache bypassed)")
    logger.info(f"  [GA4] Cache miss — running report (property={ga4_id}, {start_date} to {end_date})...")
    
    try:
        from google.api_core import exceptions as api_exceptions
        
        logger.info("  [GA4] Requesting product-level report (dimensions: date, itemName)...")
        # Try product-level first (itemName)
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
                start_date=start_date.strftime("%Y-%m-%d"),
                end_date=end_date.strftime("%Y-%m-%d")
            )],
            limit=100000
        )
        
        response = client.run_report(request)
        
        rows = []
        for row in response.rows:
            rows.append({
                "Date": row.dimension_values[0].value,
                "Product Name": row.dimension_values[1].value,
                "GA4 Revenue": float(row.metric_values[0].value),
                "GA4 Purchases": float(row.metric_values[1].value),
            })
        
        df = pd.DataFrame(rows)
        
        if not df.empty:
            df["Date"] = pd.to_datetime(df["Date"], errors='coerce')
            df["Product Name"] = df["Product Name"].replace(["(not set)", "", None], "Uncategorized")
            df["Product Name"] = df["Product Name"].fillna("Uncategorized")
            # Check if product-level data exists
            has_product_data = (df["Product Name"] != "Uncategorized").any()
            if not has_product_data:
                # When itemName is missing for all rows, fall back to date-only GA4 data
                logger.info("  [GA4] Product-level report returned only 'Uncategorized' items; falling back to date-only report.")
                try:
                    logger.info("  [GA4] Requesting date-only report (dimensions: date)...")
                    fallback_request = RunReportRequest(
                        property=f"properties/{ga4_id}",
                        dimensions=[Dimension(name="date")],
                        metrics=[Metric(name="itemRevenue"), Metric(name="itemsPurchased")],
                        date_ranges=[DateRange(start_date=start_date.strftime("%Y-%m-%d"), end_date=end_date.strftime("%Y-%m-%d"))],
                        limit=100000
                    )
                    fallback_response = client.run_report(fallback_request)
                    rows_fallback = []
                    for row_fb in fallback_response.rows:
                        rows_fallback.append({
                            "Date": row_fb.dimension_values[0].value,
                            "GA4 Revenue": float(row_fb.metric_values[0].value),
                            "GA4 Purchases": float(row_fb.metric_values[1].value),
                        })
                    df_fb = pd.DataFrame(rows_fallback)
                    if not df_fb.empty:
                        df_fb["Date"] = pd.to_datetime(df_fb["Date"], errors='coerce')
                        save_cached_data(df_fb, cache_path)
                        logger.info("  [GA4] Date-only fallback saved to cache.")
                        logger.info(f"  [GA4] Date-only fallback retrieved {len(df_fb):,} rows.")
                    return df_fb
                except Exception as e_fb:
                    logger.warning(f"  [GA4] Date-only fallback failed: {e_fb}")
                    # Fall through and return the empty/Uncategorized product-level df
            else:
                logger.info("  [GA4] Product-level report: itemName populated.")
        
        logger.info(f"  [GA4] Retrieved {len(df):,} rows.")
        if not df.empty:
            save_cached_data(df, cache_path)
            logger.info("  [GA4] Saved to cache.")
        
        return df
        
    except api_exceptions.PermissionDenied as e:
        logger.warning(f"  ⚠️  Permission denied for GA4 property {ga4_id}: {e}")
        return pd.DataFrame()
    except Exception as e:
        # Attempt a date-only fallback when the product-level report fails.  This matches the
        # original behaviour of the pipeline, which will try to retrieve total GA4 revenue and purchases
        # by date when itemName data is unavailable.
        logger.warning(f"  [GA4] Product-level report failed: {e}")
        try:
            logger.info("  [GA4] Falling back to date-only report (dimensions: date)...")
            fallback_request = RunReportRequest(
                property=f"properties/{ga4_id}",
                dimensions=[Dimension(name="date")],
                metrics=[Metric(name="itemRevenue"), Metric(name="itemsPurchased")],
                date_ranges=[DateRange(
                    start_date=start_date.strftime("%Y-%m-%d"),
                    end_date=end_date.strftime("%Y-%m-%d")
                )],
                limit=100000
            )
            fallback_response = client.run_report(fallback_request)
            rows_fb = []
            for row_fb in fallback_response.rows:
                rows_fb.append({
                    "Date": row_fb.dimension_values[0].value,
                    "GA4 Revenue": float(row_fb.metric_values[0].value),
                    "GA4 Purchases": float(row_fb.metric_values[1].value),
                })
            df_fb = pd.DataFrame(rows_fb)
            if not df_fb.empty:
                df_fb["Date"] = pd.to_datetime(df_fb["Date"], errors='coerce')
                save_cached_data(df_fb, cache_path)
                logger.info("  [GA4] Date-only fallback saved to cache.")
                logger.info(f"  [GA4] Date-only fallback retrieved {len(df_fb):,} rows.")
            return df_fb
        except Exception as e2:
            logger.warning(f"  [GA4] Date-only fallback failed: {e2}")
            return pd.DataFrame()

# ============================================================================
# CACHE FUNCTIONS
# ============================================================================

def determine_oldest_available_date(client_label: str) -> date:
    """Determine oldest available date from cached Google Ads data, or GA4 minimum if no cache."""
    safe_label = client_label.replace(" ", "_").replace("/", "_")
    cache_files = sorted(CACHE_DIR.glob(f"{safe_label}_googleads_*.pkl"))
    oldest = None
    for cf in cache_files:
        try:
            cached_df = load_cached_data(cf)
            if cached_df is not None and not cached_df.empty:
                date_cols = [c for c in cached_df.columns if c.lower() == "date"]
                if date_cols:
                    dates = pd.to_datetime(cached_df[date_cols[0]], errors="coerce")
                    mn = dates.min()
                    if pd.notna(mn):
                        d = mn.date() if hasattr(mn, "date") else mn
                        if oldest is None or d < oldest:
                            oldest = d
        except Exception:
            pass
    return oldest if oldest is not None else date(2015, 8, 14)

# ============================================================================
# GA4-BY-DATE-BRAND AUGMENTATION (fixes GA4 Revenue only in Unmatched rows)
# ============================================================================

def _augment_joined_with_ga4_by_date_brand(
    joined_df: pd.DataFrame,
    gmc_products: pd.DataFrame,
    ga4_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    When GA4 has product-level data and GMC has product+brand, build GA4-by-(Date, Brand)
    from GA4 matched to GMC on product name, and merge into joined_df. Use to FILL
    GA4 Revenue/Purchases only where they are 0/NaN, so GA4 reaches rows with Brand
    instead of staying only in Unmatched (missing brand) rows.

    To avoid over-counting when many joined_df rows share (Date, Brand), assign
    1/n of the (Date, Brand) GA4 total to each of those rows before aggregation.
    """
    if joined_df.empty or gmc_products.empty or ga4_data.empty:
        return joined_df
    if "Product Name" not in ga4_data.columns or "Date" not in ga4_data.columns:
        return joined_df
    if "GA4 Revenue" not in ga4_data.columns and "GA4 Purchases" not in ga4_data.columns:
        return joined_df

    # GMC: product (title) and brand
    gmc_product_col = None
    for c in ["title", "Title", "product_title", "product.title"]:
        if c in gmc_products.columns and gmc_products[c].notna().any():
            gmc_product_col = c
            break
    if not gmc_product_col:
        gi = detect_product_columns(gmc_products, "GMC")
        gmc_product_col = gi.get("product_name_col")
    gmc_brand_col = None
    for c in ["brand", "Brand", "product.brand", "product_brand"]:
        if c in gmc_products.columns and gmc_products[c].notna().any():
            gmc_brand_col = c
            break
    if not gmc_brand_col:
        bi = detect_brand_columns(gmc_products, "GMC")
        gmc_brand_col = bi.get("brand_col")
    if not gmc_product_col or not gmc_brand_col:
        return joined_df

    # joined_df: Date and brand
    date_col = "Date" if "Date" in joined_df.columns else None
    brand_col = "Brand" if "Brand" in joined_df.columns else ("brand" if "brand" in joined_df.columns else None)
    if not date_col or not brand_col:
        return joined_df

    # GA4 product names must be non-empty
    ga4_pn = ga4_data["Product Name"].astype(str).str.strip().str.lower()
    if (ga4_pn == "").all() or ga4_pn.isna().all():
        return joined_df

    # Ensure GA4 Revenue/Purchases exist in joined_df
    if "GA4 Revenue" not in joined_df.columns:
        joined_df = joined_df.copy()
        joined_df["GA4 Revenue"] = np.nan
    if "GA4 Purchases" not in joined_df.columns:
        joined_df["GA4 Purchases"] = np.nan

    # 1) GA4 + GMC -> brand for each GA4 product
    base = ["Date", "Product Name"]
    opt = [c for c in ["GA4 Revenue", "GA4 Purchases"] if c in ga4_data.columns]
    ga4 = ga4_data[base + opt].copy()
    if "GA4 Revenue" not in ga4.columns:
        ga4["GA4 Revenue"] = 0.0
    if "GA4 Purchases" not in ga4.columns:
        ga4["GA4 Purchases"] = 0.0
    ga4["Normalized_Product_Name"] = ga4["Product Name"].astype(str).str.strip().str.lower()

    gmc = gmc_products[[gmc_product_col, gmc_brand_col]].drop_duplicates()
    gmc["Normalized_Product_Name"] = gmc[gmc_product_col].astype(str).str.strip().str.lower()

    ga4_gmc = ga4.merge(gmc[["Normalized_Product_Name", gmc_brand_col]], on="Normalized_Product_Name", how="left")
    ga4_gmc = ga4_gmc.dropna(subset=[gmc_brand_col])

    # 2) GA4 by (Date, Brand)
    ga4_by = (
        ga4_gmc.groupby(["Date", gmc_brand_col], dropna=False)
        .agg({"GA4 Revenue": "sum", "GA4 Purchases": "sum"})
        .reset_index()
    )
    ga4_by = ga4_by.rename(columns={gmc_brand_col: brand_col, "GA4 Revenue": "GA4_Revenue_gab", "GA4 Purchases": "GA4_Purchases_gab"})
    if ga4_by.empty:
        return joined_df

    # 3) Merge into joined_df and row-count per (Date, Brand)
    n_df = joined_df.groupby([date_col, brand_col], dropna=False).size().reset_index(name="_n")
    j = joined_df.merge(ga4_by, on=[date_col, brand_col], how="left")
    j = j.merge(n_df, on=[date_col, brand_col], how="left")
    j["_n"] = j["_n"].fillna(1).astype(int)

    # 4) Fill GA4 only where currently 0/NaN and we have a value; divide by _n to avoid over-sum in groupby(Brand).sum()
    rev_na = j["GA4 Revenue"].isna()
    rev_zero = (j["GA4 Revenue"].fillna(0) == 0) if "GA4 Revenue" in j.columns else pd.Series(True, index=j.index)
    use_rev = (rev_na | rev_zero) & (j["GA4_Revenue_gab"].fillna(0) > 0)
    if use_rev.any():
        j.loc[use_rev, "GA4 Revenue"] = (j.loc[use_rev, "GA4_Revenue_gab"] / j.loc[use_rev, "_n"]).values

    use_pur = (j["GA4 Purchases"].isna() | (j["GA4 Purchases"].fillna(0) == 0)) & (j["GA4_Purchases_gab"].fillna(0) > 0)
    if use_pur.any():
        j.loc[use_pur, "GA4 Purchases"] = (j.loc[use_pur, "GA4_Purchases_gab"] / j.loc[use_pur, "_n"]).values

    j = j.drop(columns=[c for c in ["GA4_Revenue_gab", "GA4_Purchases_gab", "_n"] if c in j.columns])
    return j


# ============================================================================
# JOIN FUNCTION WITH OPTION 3 (DATE + BRAND AGGREGATION)
# ============================================================================

def join_gmc_googleads_with_ga4_standalone(
    gmc_products: pd.DataFrame,
    googleads_data: pd.DataFrame,
    ga4_data: pd.DataFrame,
    client_label: str = "Unknown",
    use_cache: bool = True,
    save_to_cache: bool = True
) -> Tuple[pd.DataFrame, bool]:
    """
    Join GMC, Google Ads, and GA4 data with Option 3 (Date + Brand aggregation) support.
    
    Priority Logic:
    1. Product-level data (PRIORITY) - if Google Ads has Product Names
    2. Brand-level aggregation (Option 3) - if Product Names empty but GMC has brand field
    
    Args:
        gmc_products: GMC products DataFrame
        googleads_data: Google Ads performance DataFrame
        ga4_data: GA4 revenue DataFrame
        client_label: Client name for logging
        use_cache: Whether to use cached joined data
        save_to_cache: If False, do not write result to cache (e.g. when building incremental slice only).
    
    Returns:
        (joined_df, from_cache): joined DataFrame and True if loaded from cache, False if built fresh.
    """
    logger.info("  " + "="*80)
    logger.info(f"  🔗 JOINING DATA SOURCES: {client_label}")
    logger.info("  " + "="*80)

    cache_path = get_cache_path("joined_data", client_label)
    if use_cache:
        cached_joined = load_cached_data(cache_path)
        if cached_joined is not None and not cached_joined.empty:
            # Cache hit: skip join steps; use previously joined data (GMC+Ads+GA4+rawdata). Revenue enrichment still runs in pipeline.
            logger.info(f"  ✅ Loaded {len(cached_joined):,} joined rows from cache (join steps skipped)")
            
            # Log data quality from cached joined data
            if 'Cost (USD)' in cached_joined.columns:
                cost_total = pd.to_numeric(cached_joined['Cost (USD)'], errors='coerce').fillna(0).sum()
                logger.info(f"  📊 Cached Data Quality Check:")
                logger.info(f"     • Cost (USD) total: ${cost_total:,.2f}")
                if cost_total == 0:
                    logger.warning(f"     ⚠️  Cached Cost (USD) is ZERO - will need GA4 Revenue fallback for Actual_COS")
            
            if 'Conversion Value (USD)' in cached_joined.columns:
                conv_value_total = pd.to_numeric(cached_joined['Conversion Value (USD)'], errors='coerce').fillna(0).sum()
                logger.info(f"     • Conversion Value (USD) total: ${conv_value_total:,.2f}")
                if conv_value_total == 0:
                    logger.warning(f"     ⚠️  Cached Conversion Value (USD) is ZERO - will use GA4 Revenue fallback for Actual_COS")
            
            if 'GA4 Revenue' in cached_joined.columns:
                ga4_revenue_total = pd.to_numeric(cached_joined['GA4 Revenue'], errors='coerce').fillna(0).sum()
                logger.info(f"     • GA4 Revenue total: ${ga4_revenue_total:,.2f}")
                if ga4_revenue_total > 0:
                    logger.info(f"     ✅ GA4 Revenue available for fallback if needed")
            
            return (cached_joined, True)

    if not use_cache:
        logger.info("  🔄 FRESH FETCH MODE: Building join from fresh API data (cache bypassed)")
    else:
        logger.info("  [Join] Cache miss — building join from GMC + Google Ads + GA4...")
        logger.info("  🔄 Performing full join: GMC + Google Ads + GA4, then rawdata margin merge when available.")

    logger.info("  [Join] Analyzing sources (columns, product/brand/date)...")
    logger.info("  " + "="*80)
    logger.info("  📊 PRE-JOIN DATA SOURCE ANALYSIS")
    logger.info("  " + "="*80)
    
    log_data_source_columns(gmc_products, "GMC Products", logger)
    log_data_source_columns(googleads_data, "Google Ads", logger)
    log_data_source_columns(ga4_data, "GA4", logger)

    logger.info("  [Join] Preparing copies and detecting product/brand/date columns...")
    gmc_products_clean = gmc_products.copy() if not gmc_products.empty else pd.DataFrame()
    googleads_prepared = googleads_data.copy() if not googleads_data.empty else pd.DataFrame()
    ga4_prepared = ga4_data.copy() if not ga4_data.empty else pd.DataFrame()

    gmc_product_info = detect_product_columns(gmc_products_clean, "GMC")
    gmc_brand_info = detect_brand_columns(gmc_products_clean, "GMC")
    gmc_date_info = detect_date_columns(gmc_products_clean, "GMC")
    
    googleads_product_info = detect_product_columns(googleads_prepared, "Google Ads")
    googleads_date_info = detect_date_columns(googleads_prepared, "Google Ads")
    
    ga4_product_info = detect_product_columns(ga4_prepared, "GA4")
    ga4_date_info = detect_date_columns(ga4_prepared, "GA4")
    
    # Find GMC product name column
    gmc_product_col = None
    for col in ['title', 'Title', 'product.title', 'product_title']:
        if col in gmc_products_clean.columns:
            gmc_product_col = col
            break
    if not gmc_product_col and gmc_product_info['product_name_col']:
        gmc_product_col = gmc_product_info['product_name_col']
    
    # Find GMC brand column
    gmc_brand_col = None
    if gmc_brand_info['brand_col']:
        gmc_brand_col = gmc_brand_info['brand_col']
    else:
        for col in ['brand', 'Brand', 'product.brand', 'product_brand']:
            if col in gmc_products_clean.columns:
                gmc_brand_col = col
                break
    
    # Check if GMC has brand field
    gmc_has_brand = False
    if gmc_brand_col and not gmc_products_clean.empty:
        brand_non_empty = gmc_products_clean[gmc_brand_col].notna().sum()
        if brand_non_empty > 0:
            gmc_has_brand = True
            unique_brands = gmc_products_clean[gmc_brand_col].nunique()
            logger.info(f"  ✅ GMC has brand field: '{gmc_brand_col}' ({unique_brands} unique brands)")
    
    # Find Google Ads product columns
    googleads_product_col = None
    for col in ['Product Title', 'Product Name', 'product_title', 'product_name']:
        if col in googleads_prepared.columns:
            googleads_product_col = col
            break
    if not googleads_product_col and googleads_product_info['product_name_col']:
        googleads_product_col = googleads_product_info['product_name_col']
    
    # Check if Google Ads has product names (non-empty)
    googleads_has_product_names = False
    if googleads_product_col and not googleads_prepared.empty:
        pn_check = googleads_prepared[googleads_product_col].astype(str).str.strip()
        pn_all_empty = (pn_check == "").all() or pn_check.isna().all() or (pn_check == "nan").all()
        googleads_has_product_names = not pn_all_empty
        if googleads_has_product_names:
            unique_products = googleads_prepared[googleads_product_col].nunique()
            logger.info(f"  ✅ Google Ads has Product Names: '{googleads_product_col}' ({unique_products} unique products)")
        else:
            logger.warning(f"  ❌ Google Ads Product Names are empty: '{googleads_product_col}'")
    else:
        logger.warning("  ❌ Google Ads Product Name column not found")

    # Find date columns
    gmc_date_col = gmc_date_info['date_col'] or 'Date'
    googleads_date_col = googleads_date_info['date_col'] or 'Date'
    ga4_date_col = ga4_date_info['date_col'] or 'Date'
    
    logger.info("  [Join] Deciding path: product-level (Option 1) vs date+brand (Option 3)...")
    logger.info("  " + "="*80)
    logger.info("  📋 PRIORITY CHECK: Product-Level vs Brand-Level")
    logger.info("  " + "="*80)
    logger.info("  ✅ PRIORITY: Product-level data takes precedence over brand-level")

    if googleads_has_product_names:
        logger.info("  [Join] Path: OPTION 1 (product-level) — Product Names available.")
        logger.info("  📋 DECISION:")
        logger.info("     • Product Name/Title: ✅ AVAILABLE")
        logger.info("     • Will use product-level join (standard path)")
        logger.info("     • Brand-level aggregation will be used AFTER product-level join")

        if googleads_prepared.empty:
            logger.warning("  ⚠️  Google Ads data is empty - cannot join")
            return (pd.DataFrame(), False)
        
        # Ensure Date column exists
        if googleads_date_col not in googleads_prepared.columns:
            logger.error(f"  ❌ Date column '{googleads_date_col}' not found in Google Ads data")
            return (pd.DataFrame(), False)
        
        googleads_prepared["Normalized_Product_Name"] = (
            googleads_prepared[googleads_product_col].astype(str).str.strip().str.lower()
        )
        # Normalized Product ID for ID-based join (Product Item ID in Ads = offerId in GMC; normalize for matching)
        ads_id_col = 'Product Item ID' if 'Product Item ID' in googleads_prepared.columns else None
        if ads_id_col:
            _raw = googleads_prepared[ads_id_col].astype(str).str.strip().str.lower()
            _raw = _raw.replace(['', 'nan', 'none'], np.nan)
            googleads_prepared["Normalized_Product_ID"] = _raw
        else:
            googleads_prepared["Normalized_Product_ID"] = np.nan

        logger.info("  [Join] Option 1: Coercing metrics to numeric, aggregating Google Ads by Date+Product...")
        metric_cols = ['Clicks', 'Impressions', 'Cost (USD)', 'Conversions', 'Conversion Value (USD)']
        for c in metric_cols:
            if c in googleads_prepared.columns:
                googleads_prepared[c] = pd.to_numeric(googleads_prepared[c], errors='coerce').fillna(0)
        agg_dict = {col: 'sum' for col in metric_cols if col in googleads_prepared.columns}
        # Preserve first non-null Normalized_Product_ID per group for ID-based merge
        if 'Normalized_Product_ID' in googleads_prepared.columns:
            agg_dict['Normalized_Product_ID'] = 'first'
        googleads_by_product = googleads_prepared.groupby(['Date', 'Normalized_Product_Name']).agg(agg_dict).reset_index()

        logger.info("  [Join] Option 1: Two-step merge with GMC — ID first, then product name for remainder.")
        if not gmc_products_clean.empty and gmc_product_col:
            gmc_products_clean["Normalized_Product_Name"] = (
                gmc_products_clean[gmc_product_col].astype(str).str.strip().str.lower()
            )
            # GMC offerId normalized same way as Ads Product Item ID (offerId = Product Item ID)
            gmc_id_col = 'offerId' if 'offerId' in gmc_products_clean.columns else None
            if gmc_id_col:
                _gmc_raw = gmc_products_clean[gmc_id_col].astype(str).str.strip().str.lower()
                _gmc_raw = _gmc_raw.replace(['', 'nan', 'none'], np.nan)
                gmc_products_clean["Normalized_Product_ID"] = _gmc_raw
            else:
                gmc_products_clean["Normalized_Product_ID"] = np.nan

            gmc_for_name = gmc_products_clean.drop_duplicates(subset=['Normalized_Product_Name'], keep='first')
            gmc_for_id = gmc_products_clean.dropna(subset=['Normalized_Product_ID']).drop_duplicates(subset=['Normalized_Product_ID'], keep='first')

            ads_has_id = googleads_by_product['Normalized_Product_ID'].notna()
            parts = []

            # Step 1: Rows WITH Product Item ID — merge on ID first
            if ads_has_id.any():
                ads_with_id = googleads_by_product[ads_has_id]
                merged_on_id = ads_with_id.merge(
                    gmc_for_id,
                    left_on='Normalized_Product_ID',
                    right_on='Normalized_Product_ID',
                    how='left',
                    suffixes=('', '_gmc')
                )
                dup_cols = [c for c in merged_on_id.columns if c.endswith('_gmc')]
                if dup_cols:
                    merged_on_id = merged_on_id.drop(columns=dup_cols)

                id_matched = merged_on_id[gmc_brand_col].notna() if gmc_brand_col and gmc_brand_col in merged_on_id.columns else pd.Series([False] * len(merged_on_id))
                parts.append(merged_on_id[id_matched])

                # Step 2: Rows that had ID but didn't match — fallback merge on product name
                unmatched = merged_on_id[~id_matched]
                if len(unmatched) > 0:
                    base_cols = ['Date', 'Normalized_Product_Name', 'Normalized_Product_ID'] + [c for c in metric_cols if c in unmatched.columns]
                    unmatched_base = unmatched[[c for c in base_cols if c in unmatched.columns]].copy()
                    fallback = unmatched_base.merge(gmc_for_name, on='Normalized_Product_Name', how='left')
                    parts.append(fallback)
                n_id_matched = id_matched.sum()
                logger.info(f"  [Join] Option 1: Matched on ID (offerId=Product Item ID): {n_id_matched:,} rows")
                if len(unmatched) > 0:
                    logger.info(f"  [Join] Option 1: Fallback on product name for {len(unmatched):,} rows (ID present but no GMC match)")

            # Step 3: Rows WITHOUT Product Item ID — merge on product name only
            if (~ads_has_id).any():
                ads_no_id = googleads_by_product[~ads_has_id]
                merged_name_only = ads_no_id.merge(gmc_for_name, on='Normalized_Product_Name', how='left')
                parts.append(merged_name_only)
                logger.info(f"  [Join] Option 1: Merged on product name only: {len(ads_no_id):,} rows (no Product Item ID)")

            if parts:
                joined_df = pd.concat(parts, ignore_index=True)
                total_rows = len(joined_df)
                n_id = len(parts[0])
                n_name_fallback = len(parts[1]) if len(parts) > 1 else 0
                n_name_only = len(parts[2]) if len(parts) > 2 else 0
                pct_id = (100.0 * n_id / total_rows) if total_rows else 0.0
                pct_name_fallback = (100.0 * n_name_fallback / total_rows) if total_rows else 0.0
                pct_name_only = (100.0 * n_name_only / total_rows) if total_rows else 0.0
                logger.info(f"  [Join] Option 1: Common IDs (match on Normalized_Product_ID): {pct_id:.1f}% of joined rows ({n_id:,} rows)")
                logger.info(f"  [Join] Option 1: Common product names (fallback after ID miss): {pct_name_fallback:.1f}% ({n_name_fallback:,} rows)")
                logger.info(f"  [Join] Option 1: Common product names (name-only merge): {pct_name_only:.1f}% ({n_name_only:,} rows)")
            else:
                joined_df = googleads_by_product.copy()
        else:
            joined_df = googleads_by_product.copy()

        logger.info("  [Join] Option 1: Merging with GA4 (product-level or date-only)...")
        if not ga4_prepared.empty:
            ga4_prepared["Normalized_Product_Name"] = (
                ga4_prepared.get('Product Name', pd.Series()).astype(str).str.strip().str.lower()
            )
            if 'Normalized_Product_Name' in ga4_prepared.columns:
                joined_df = joined_df.merge(
                    ga4_prepared[['Date', 'Normalized_Product_Name', 'GA4 Revenue', 'GA4 Purchases']],
                    on=['Date', 'Normalized_Product_Name'],
                    how='left'
                )
            else:
                # Date-only GA4
                joined_df = joined_df.merge(
                    ga4_prepared[['Date', 'GA4 Revenue', 'GA4 Purchases']],
                    on='Date',
                    how='left'
                )
            # Log % of joined rows with GA4 match (Date + Product Name or Date)
            if 'GA4 Revenue' in joined_df.columns:
                ga4_nonnull = pd.to_numeric(joined_df['GA4 Revenue'], errors='coerce').notna()
                ga4_positive = pd.to_numeric(joined_df['GA4 Revenue'], errors='coerce').fillna(0) > 0
                n_ga4 = ga4_positive.sum()
                pct_ga4 = (100.0 * n_ga4 / len(joined_df)) if len(joined_df) else 0.0
                logger.info(f"  [Join] Option 1: Common (GA4 match on Date+Product Name or Date): {pct_ga4:.1f}% of joined rows have GA4 Revenue ({n_ga4:,} rows)")
        
        logger.info(f"  [Join] Option 1: done. Joined {len(joined_df):,} rows.")
        # Cache joined_base (GMC+Ads+GA4 before rawdata margin) for reuse without fresh start
        if save_to_cache and use_cache and not joined_df.empty:
            cache_path_base = get_cache_path("joined_base", client_label)
            save_cached_data(joined_df, cache_path_base)
            logger.info(f"  [Join] Cached joined_base ({len(joined_df):,} rows).")
        # Merge rawdata per-product margin when available (same key: Normalized_Product_ID = normalized sku)
        rawdata_margin = load_rawdata_product_margin(client_label)
        if not rawdata_margin.empty:
            joined_df = merge_rawdata_margin_into_joined(joined_df, rawdata_margin)

    else:
        logger.info("  [Join] Path: OPTION 3 (date+brand) — Product Names empty, using GMC brand.")
        logger.info("  ❌ Product-level data NOT available (Product Names are empty)")
        logger.info("  ⬇️  FALLBACK: Will check if brand-level aggregation (Option 3) is possible")
        
        if not gmc_has_brand:
            logger.error("  ❌ DECISION: STOPPING JOIN - Cannot proceed")
            logger.error("     • Product Name/Title: ❌ NOT AVAILABLE")
            logger.error("     • GMC Brand field: ❌ NOT AVAILABLE")
            logger.error("     • Cannot perform product-level or brand-level analysis")
            return (pd.DataFrame(), False)
        
        logger.info("  ✅ USING OPTION 3: Date + Brand Aggregation")
        logger.info("  📋 DECISION:")
        logger.info("     • Product Name/Title: ❌ NOT AVAILABLE")
        logger.info("     • GMC Brand field: ✅ AVAILABLE")
        logger.info("     • Will use Date + Brand aggregation (Option 3)")

        if googleads_prepared.empty:
            logger.warning("  ⚠️  Google Ads data is empty - cannot join")
            return (pd.DataFrame(), False)
        
        if googleads_date_col not in googleads_prepared.columns:
            logger.error(f"  ❌ Date column '{googleads_date_col}' not found in Google Ads data")
            return (pd.DataFrame(), False)

        logger.info("  [Join] Option 3: Coercing metrics to numeric, aggregating Google Ads by Date...")
        metric_cols = ['Clicks', 'Impressions', 'Cost (USD)', 'Conversions', 'Conversion Value (USD)']
        for c in metric_cols:
            if c in googleads_prepared.columns:
                googleads_prepared[c] = pd.to_numeric(googleads_prepared[c], errors='coerce').fillna(0)
        agg_dict = {col: 'sum' for col in metric_cols if col in googleads_prepared.columns}
        googleads_by_date = googleads_prepared.groupby('Date').agg(agg_dict).reset_index()
        logger.info(f"  [Join] Option 3: Aggregated by Date — {len(googleads_by_date):,} unique dates.")

        unique_brands = gmc_products_clean[gmc_brand_col].dropna().unique()
        num_brands = len(unique_brands)
        logger.info(f"  [Join] Option 3: Building Date×Brand grid ({num_brands} brands from GMC)...")
        brands_df = pd.DataFrame({gmc_brand_col: unique_brands})
        brands_df['key'] = 1
        googleads_by_date['key'] = 1
        
        date_brand_combinations = googleads_by_date.merge(brands_df, on='key').drop('key', axis=1)
        logger.info(f"  [Join] Option 3: Date×Brand grid — {len(date_brand_combinations):,} rows.")

        logger.info("  [Join] Option 3: Distributing metrics equally across brands per date...")
        for col in metric_cols:
            if col in date_brand_combinations.columns:
                date_brand_combinations[col] = date_brand_combinations[col] / num_brands

        # Use one row per brand from GMC to avoid row explosion (Date×Brand × products-per-brand)
        gmc_one_per_brand = gmc_products_clean.drop_duplicates(subset=[gmc_brand_col], keep='first')
        joined_df = date_brand_combinations.merge(gmc_one_per_brand, on=gmc_brand_col, how='left')

        if not ga4_prepared.empty:
            # Aggregate GA4 by Date first to avoid row explosion (one GA4 row per Date, not per product)
            ga4_cols = [c for c in ['GA4 Revenue', 'GA4 Purchases'] if c in ga4_prepared.columns]
            if ga4_cols:
                ga4_by_date = ga4_prepared.groupby('Date', as_index=False)[ga4_cols].sum()
                joined_df = joined_df.merge(ga4_by_date, on='Date', how='left')
                # Distribute GA4 across brands (same as Ads metrics): each (Date,Brand) gets 1/num_brands of daily total
                for c in ga4_cols:
                    if c in joined_df.columns:
                        joined_df[c] = joined_df[c] / num_brands
            for c in ['GA4 Revenue', 'GA4 Purchases']:
                if c not in joined_df.columns:
                    joined_df[c] = np.nan

        logger.info(f"  ✅ Option 3 join complete: {len(joined_df):,} rows")
        # Cache joined_base (GMC+Ads+GA4; Option 3 has no rawdata margin merge)
        if save_to_cache and use_cache and not joined_df.empty:
            cache_path_base = get_cache_path("joined_base", client_label)
            save_cached_data(joined_df, cache_path_base)
            logger.info(f"  [Join] Cached joined_base ({len(joined_df):,} rows).")

    # Always save joined_data to cache when we have it (so multivariate script gets updated even after --no-cache run)
    if save_to_cache and not joined_df.empty:
        logger.info("  [Join] Saving to cache...")
        save_cached_data(joined_df, cache_path)
        logger.info("  [Join] Saved to cache.")
        
        # Log data quality of saved joined data
        if 'Cost (USD)' in joined_df.columns:
            cost_total = pd.to_numeric(joined_df['Cost (USD)'], errors='coerce').fillna(0).sum()
            logger.info(f"  📊 Fresh Joined Data Quality (saved to cache):")
            logger.info(f"     • Cost (USD) total: ${cost_total:,.2f}")
            if cost_total == 0:
                logger.warning(f"     ⚠️  Fresh Cost (USD) is ZERO - GA4 Revenue fallback will be used for Actual_COS")
        
        if 'Conversion Value (USD)' in joined_df.columns:
            conv_value_total = pd.to_numeric(joined_df['Conversion Value (USD)'], errors='coerce').fillna(0).sum()
            logger.info(f"     • Conversion Value (USD) total: ${conv_value_total:,.2f}")
            if conv_value_total == 0:
                logger.warning(f"     ⚠️  Fresh Conversion Value (USD) is ZERO - GA4 Revenue fallback will be used for Actual_COS")
        
        if 'GA4 Revenue' in joined_df.columns:
            ga4_revenue_total = pd.to_numeric(joined_df['GA4 Revenue'], errors='coerce').fillna(0).sum()
            logger.info(f"     • GA4 Revenue total: ${ga4_revenue_total:,.2f}")
            if ga4_revenue_total > 0:
                logger.info(f"     ✅ GA4 Revenue available for fallback if needed")
    logger.info("  [Join] Done.")
    return (joined_df, False)

# ============================================================================
# REVENUE ENRICHMENT WITH GA4
# ============================================================================

def enrich_revenue_with_ga4(joined_df: pd.DataFrame, ga4_df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich joined data with a unified revenue column.  By default revenue is taken from the
    Google Ads Conversion Value column.  For any product/date combination that exists in
    the GA4 dataset, the GA4 Revenue is used instead.  This function does not drop any
    rows; it simply overwrites the revenue values where GA4 data is available.

    Args:
        joined_df: DataFrame resulting from joining GMC and Google Ads data.
        ga4_df: GA4 DataFrame with at least Date, Product Name, GA4 Revenue columns.

    Returns:
        DataFrame with a new column 'Revenue (USD)' and, if GA4 values are applied,
        an additional column 'Revenue Source' indicating 'GA4' or 'Ads'.
    """
    if joined_df is None or joined_df.empty:
        return joined_df
    # Create a working copy to avoid modifying the original
    joined_df = joined_df.copy()

    # ---------------------------------------------------------------------
    # 1) PRIMARY REVENUE: use Google Ads Conversion Value (USD) when present
    # ---------------------------------------------------------------------
    # Start by creating a Revenue column from the Ads conversion value.  This
    # reflects the attribution reported by Google Ads.  Some rows may have
    # missing or zero conversion value (particularly for limited‑fields
    # accounts); those rows will be filled in using fallback methods below.
    if 'Conversion Value (USD)' in joined_df.columns:
        joined_df['Revenue (USD)'] = pd.to_numeric(joined_df['Conversion Value (USD)'], errors='coerce')
        joined_df['Revenue Source'] = 'Ads Conversion Value'
    else:
        # Create empty revenue column if Conversion Value is absent
        joined_df['Revenue (USD)'] = np.nan
        joined_df['Revenue Source'] = 'Unknown'

    # ---------------------------------------------------------------------
    # 2) FALLBACK REVENUE: derive revenue from product price × conversions
    # ---------------------------------------------------------------------
    # When conversion value is missing or zero, we attempt to approximate
    # revenue by multiplying the GMC price (if available) by the number of
    # conversions from Google Ads.  This gives us a reasonable proxy for
    # revenue in the absence of direct conversion value.  We search for
    # columns that look like a price value (e.g. 'price.value') and choose
    # the first match.  Both price and conversions must be numeric.
    price_col = None
    # Candidate columns containing price information; we prioritize
    # exact match on 'price.value' but also catch variations such as
    # 'price' or 'currentPrice.value' if present.
    for col in joined_df.columns:
        col_l = str(col).lower()
        if re.match(r'^price[\s\.]*value$', col_l) or re.match(r'^price$', col_l) or 'price.value' in col_l:
            price_col = col
            break
    # Only compute fallback revenue when price and conversions columns are present
    if price_col and 'Conversions' in joined_df.columns:
        # Convert price and conversions to numeric
        price_vals = pd.to_numeric(joined_df[price_col], errors='coerce')
        conv_vals = pd.to_numeric(joined_df['Conversions'], errors='coerce')
        # Compute price * conversions
        calc_rev = price_vals * conv_vals
        # Identify rows where the primary revenue is missing or zero but calc_rev is positive
        missing_or_zero = (joined_df['Revenue (USD)'].isna()) | (joined_df['Revenue (USD)'] == 0)
        # Only override when calc_rev is not null and >0
        override_mask = missing_or_zero & calc_rev.notna() & (calc_rev > 0)
        # Apply fallback revenue
        joined_df.loc[override_mask, 'Revenue (USD)'] = calc_rev[override_mask]
        joined_df.loc[override_mask, 'Revenue Source'] = 'Price × Conversions'

    # If GA4 data is available, apply GA4 revenue as an override.  We do this without
    # dropping rows so that the joined dataset is not reduced.  GA4 revenue is used
    # only when there is a matching product/date combination.  Otherwise the
    # revenue remains from Ads conversion value or the price×conversions proxy.
    if ga4_df is not None and not ga4_df.empty and 'GA4 Revenue' in ga4_df.columns and 'Product Name' in ga4_df.columns:
        try:
            ga4_tmp = ga4_df[['Date', 'Product Name', 'GA4 Revenue']].copy()
            ga4_tmp['Normalized_Product_Name'] = ga4_tmp['Product Name'].astype(str).str.strip().str.lower()
            ga4_tmp['Date'] = pd.to_datetime(ga4_tmp['Date'], errors='coerce')
            ga4_grouped = ga4_tmp.groupby(['Date', 'Normalized_Product_Name'], as_index=False)['GA4 Revenue'].sum()
            ga4_map = {
                (row['Date'], row['Normalized_Product_Name']): row['GA4 Revenue']
                for _, row in ga4_grouped.iterrows()
            }
            # Prepare joined_df for lookup
            if 'Date' in joined_df.columns:
                joined_df['Date'] = pd.to_datetime(joined_df['Date'], errors='coerce')
            # Determine normalized name column in joined_df
            norm_col = None
            for c in ['Normalized_Product_Name', 'Product Name', 'Product Title']:
                if c in joined_df.columns:
                    norm_col = c
                    break
            if norm_col is not None:
                joined_df['_norm_lookup'] = joined_df[norm_col].astype(str).str.strip().str.lower()
                # Apply GA4 revenue override
                def _lookup(row):
                    key = (row['Date'], row['_norm_lookup'])
                    return ga4_map.get(key, row['Revenue (USD)'])
                joined_df['Revenue (USD)'] = joined_df.apply(_lookup, axis=1)
                # Set revenue source: GA4 when GA4 value exists
                joined_df['Revenue Source'] = joined_df.apply(
                    lambda r: 'GA4' if (ga4_map.get((r['Date'], r['_norm_lookup'])) is not None) else r['Revenue Source'],
                    axis=1
                )
                joined_df = joined_df.drop(columns=['_norm_lookup'])
        except Exception as e:
            logger.warning(f"  ⚠️  Error enriching revenue with GA4: {e}")

    # Step 4 (estimated revenue from dataset averages) is skipped: we only use
    # join where exists (Conversion Value, GA4 override) or logic (Price × Conversions).
    # Products/rows with no revenue after steps 1–3 are excluded from display later.
    return joined_df


# Default price breakpoints for Price_Range (manager spec: e.g. under 100 vs over 100)
GROUPING_PRICE_BREAKPOINTS = [100, 250]  # -> "<100", "100-250", ">250"


def add_grouping_columns(joined_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add grouping dimensions to joined data (manager spec: price range, product type PT1–PT4).
    Adds: Price_Range, PT1, PT2, PT3, PT4. Modifies joined_df in place and returns it.
    """
    if joined_df.empty:
        return joined_df
    df = joined_df
    # Price_Range from price.value
    price_col = None
    for col in df.columns:
        col_l = str(col).lower()
        if re.match(r'^price[\s\.]*value$', col_l) or col_l == 'price' or 'price.value' in col_l:
            price_col = col
            break
    if price_col:
        price_vals = pd.to_numeric(df[price_col], errors='coerce')
        breaks = sorted(GROUPING_PRICE_BREAKPOINTS)
        def _bucket(p):
            if pd.isna(p) or p <= 0:
                return "Unknown"
            if p < breaks[0]:
                return f"<{breaks[0]}"
            for i in range(1, len(breaks)):
                if p < breaks[i]:
                    return f"{breaks[i-1]}-{breaks[i]}"
            return f">{breaks[-1]}"
        df["Price_Range"] = price_vals.map(_bucket)
    else:
        df["Price_Range"] = "Unknown"
    # PT1–PT4 from productTypes (fallback: googleProductCategory)
    pt_col = "productTypes" if "productTypes" in df.columns else None
    if pt_col is None and "googleProductCategory" in df.columns:
        pt_col = "googleProductCategory"
    if pt_col:
        raw = df[pt_col].fillna("").astype(str).str.strip()
        parts = raw.str.split(" > ", n=3, expand=True)
        for i, label in enumerate(["PT1", "PT2", "PT3", "PT4"], start=0):
            if i < parts.shape[1]:
                df[label] = parts[i].replace("", np.nan).fillna("Unknown")
            else:
                df[label] = "Unknown"
    else:
        for label in ["PT1", "PT2", "PT3", "PT4"]:
            df[label] = "Unknown"
    return df


# ============================================================================
# BRAND NAME NORMALIZATION
# ============================================================================

def normalize_brand_names(df: pd.DataFrame, brand_col: str = 'brand') -> pd.DataFrame:
    """
    Normalize brand names to handle variations, typos, and formatting issues.
    
    Handles:
    - Leading/trailing quotes and special characters
    - Case variations (47 Bra → 47 Brand)
    - #N/A and missing values
    - Abbreviations (Bra → Brand)
    - Whitespace issues
    
    Args:
        df: DataFrame with brand column
        brand_col: Name of brand column to normalize
    
    Returns:
        DataFrame with normalized brand names and mapping log
    """
    if brand_col not in df.columns:
        logger.warning(f"  ⚠️  Brand column '{brand_col}' not found - skipping normalization")
        return df
    
    df = df.copy()
    original_brands = df[brand_col].copy()
    
    # Step 1: Basic cleaning
    df[brand_col] = df[brand_col].astype(str)
    
    # Remove #N/A, NaN, None
    df[brand_col] = df[brand_col].replace(['#N/A', 'nan', 'None', 'NaN', 'null', 'NULL'], '')
    
    # Remove leading/trailing quotes and apostrophes
    df[brand_col] = df[brand_col].str.strip().str.strip("'").str.strip('"').str.strip()
    
    # Remove leading/trailing special characters
    df[brand_col] = df[brand_col].str.replace(r'^[#\'\"]+', '', regex=True)
    df[brand_col] = df[brand_col].str.replace(r'[#\'\"]+$', '', regex=True)
    
    # Step 2: Normalize common abbreviations and variations
    normalization_rules = {
        r'^47\s+bra$': '47 Brand',
        r'^47\s+brand$': '47 Brand',
        r"^'47\s+brand$": '47 Brand',
        r"^'47\s+bra$": '47 Brand',
        r'^#n/a$': '',
        r'^nan$': '',
        r'^none$': '',
    }
    
    for pattern, replacement in normalization_rules.items():
        mask = df[brand_col].str.lower().str.strip().str.match(pattern, case=False, na=False)
        if mask.any():
            df.loc[mask, brand_col] = replacement
            logger.debug(f"     Normalized {mask.sum()} brands: pattern '{pattern}' → '{replacement}'")
    
    # Step 3: Title case normalization (but preserve numbers and special cases)
    def smart_title_case(s):
        if pd.isna(s) or s == '':
            return ''
        # Split by spaces, title case each word, but preserve numbers
        words = s.split()
        result = []
        for word in words:
            if word.isdigit() or word.startswith('#') or word.startswith("'"):
                result.append(word)
            else:
                result.append(word.title())
        return ' '.join(result)
    
    df[brand_col] = df[brand_col].apply(smart_title_case)
    
    # Step 4: Detect and merge similar brand names using fuzzy matching
    from difflib import SequenceMatcher
    
    unique_brands = df[brand_col].dropna().unique()
    unique_brands = [b for b in unique_brands if b.strip() != '']
    
    if len(unique_brands) > 1:
        brand_mapping = {}
        processed = set()
        
        for i, brand1 in enumerate(unique_brands):
            if brand1 in processed or brand1 == '':
                continue
            
            # Find similar brands
            similar = [brand1]
            for brand2 in unique_brands[i+1:]:
                if brand2 in processed or brand2 == '':
                    continue
                
                # Calculate similarity
                similarity = SequenceMatcher(None, brand1.lower(), brand2.lower()).ratio()
                
                # If very similar (>85% match), merge them
                if similarity > 0.85:
                    similar.append(brand2)
                    processed.add(brand2)
                    brand_mapping[brand2] = brand1
            
            processed.add(brand1)
        
        # Apply mappings
        if brand_mapping:
            logger.info(f"  🔄 Merging {len(brand_mapping)} similar brand name variations:")
            for old_name, new_name in brand_mapping.items():
                count = (df[brand_col] == old_name).sum()
                df.loc[df[brand_col] == old_name, brand_col] = new_name
                logger.info(f"     • '{old_name}' → '{new_name}' ({count} rows)")
    
    # Step 5: Handle empty/missing brands
    empty_mask = (df[brand_col].isna()) | (df[brand_col].str.strip() == '')
    if empty_mask.any():
        empty_count = empty_mask.sum()
        df.loc[empty_mask, brand_col] = UNMATCHED_BRAND_LABEL
        logger.warning(f"  ⚠️  Found {empty_count} rows with missing/empty brand names - marked as '{UNMATCHED_BRAND_LABEL}' (included in main analysis as 'No brand')")
    
    # Log normalization summary
    original_unique = original_brands.nunique()
    normalized_unique = df[brand_col].nunique()
    reduction = original_unique - normalized_unique
    
    if reduction > 0:
        logger.info(f"  ✅ Brand normalization complete:")
        logger.info(f"     • Original unique brands: {original_unique}")
        logger.info(f"     • Normalized unique brands: {normalized_unique}")
        logger.info(f"     • Merged {reduction} duplicate/variation brands")
    else:
        logger.info(f"  ✅ Brand normalization complete: {normalized_unique} unique brands (no duplicates found)")
    
    return df


# ============================================================================
# AGGREGATION FUNCTIONS
# ============================================================================
# Manager grouping spec (see COS_GROUPING_SPEC.md): Primary = by entity (bid/group actions).
# Common groupings to support: price ranges (e.g. under/over $100), brand, product type (PT1>PT2>PT3>PT4).
# Current: entity = product when available else brand; brand aggregation in use. Price range & PT1–PT4 = to add.

def aggregate_by_brand(
    joined_df: pd.DataFrame,
    client_label: str = "Unknown"
) -> pd.DataFrame:
    """
    Aggregate joined data by Brand with Option 3 detection and TypeError fix.
    
    Detects Option 3 mode (Product Name/Title empty but Brand exists) and
    converts all numeric metrics to numeric types before aggregation to prevent TypeError.
    Rows with missing/empty brand are included in the main result under "No brand"
    and analyzed like any other brand (modeled, COS, oversend/underspend).
    
    Args:
        joined_df: Joined DataFrame from join function
        client_label: Client name for logging
    
    Returns:
        Tuple of (DataFrame aggregated by Brand/Product including "No brand", empty DataFrame for backward compatibility)
    """
    logger.info("  " + "="*80)
    logger.info(f"  📊 AGGREGATING BY BRAND: {client_label}")
    logger.info("  " + "="*80)

    if joined_df.empty:
        logger.warning("  [Aggregate] Joined DataFrame is empty — cannot aggregate.")
        return joined_df, pd.DataFrame()

    logger.info("  [Aggregate] Input summary:")
    logger.info(f"     • Total rows: {len(joined_df):,}")
    logger.info(f"     • Total columns: {len(joined_df.columns)}")
    logger.info(f"     • Client: {client_label}")
    
    logger.info("  [Aggregate] Detecting product vs brand, choosing groupby key...")
    product_cols = []
    for col in ['Product Name', 'Product Title', 'product_name', 'product_title', 'Normalized_Product_Name']:
        if col in joined_df.columns:
            product_cols.append(col)
    
    has_product_data = False
    if product_cols:
        for col in product_cols:
            non_empty = joined_df[col].notna().sum()
            if non_empty > 0:
                # Check if values are not just empty strings
                non_empty_str = (joined_df[col].astype(str).str.strip() != "").sum()
                if non_empty_str > 0:
                    has_product_data = True
                    break
    
    # Find brand column
    brand_col = None
    brand_info = detect_brand_columns(joined_df, "Joined Data")
    if brand_info['brand_col']:
        brand_col = brand_info['brand_col']
    else:
        # Try common brand column names
        for col in ['Brand', 'brand', 'product.brand', 'product_brand']:
            if col in joined_df.columns:
                brand_col = col
                break
    
    # Determine the key used for aggregation.  When product data exists, we
    # aggregate by product (and include the brand column for margin lookup).
    # Otherwise, we aggregate by brand (Option 3 fallback).  We do not force
    # product_key to None when a brand column is present because the user
    # expects product‑level outputs except for the weekly brand time series.
    product_key = None
    if has_product_data:
        for pk in ['Product Name', 'Product Title', 'Normalized_Product_Name']:
            if pk in joined_df.columns and (
                joined_df[pk].notna() & (joined_df[pk].astype(str).str.strip() != '')
            ).any():
                product_key = pk
                break

    # Option 3 mode is triggered only when no product data is available.
    is_option_3_mode = not (has_product_data and product_key) and brand_col is not None

    if is_option_3_mode:
        logger.info("  [Aggregate] Mode: Option 3 (by Brand) — Product names empty.")
        logger.info(f"     • Brand: '{brand_col}'")
    else:
        if has_product_data and product_key:
            logger.info("  [Aggregate] Mode: product-level (by Product).")
            logger.info(f"     • Product key: '{product_key}', Brand: '{brand_col}' (for margin)")
        elif has_product_data:
            logger.info("  ✅ STANDARD MODE: Product-level data available")
            logger.info("     • Product Name/Title: ✅ PRESENT")
            if brand_col:
                logger.info(f"     • Brand field: ✅ PRESENT ('{brand_col}')")
                logger.info("     • Will aggregate by Brand (after product-level join)")
            else:
                logger.warning("     • Brand field: ❌ NOT FOUND")
                logger.warning("     • Cannot aggregate by brand - returning original data")
                return joined_df, pd.DataFrame()
        else:
            logger.error("  ❌ ERROR: Neither Product Name nor Brand found")
            logger.error("     • Product Name/Title: ❌ NOT FOUND")
            logger.error("     • Brand field: ❌ NOT FOUND")
            logger.error("     • Cannot aggregate - returning original data")
            return joined_df, pd.DataFrame()
    
    # Validate brand column has data
    if brand_col not in joined_df.columns:
        logger.error(f"  ❌ Brand column '{brand_col}' not found in DataFrame")
        logger.error(f"     Available columns: {list(joined_df.columns)[:20]}...")
        return joined_df, pd.DataFrame()
    
    brand_non_empty = joined_df[brand_col].notna().sum()
    if brand_non_empty == 0:
        logger.error(f"  ❌ Brand column '{brand_col}' has no non-null values")
        return joined_df, pd.DataFrame()
    
    unique_brands_before = joined_df[brand_col].nunique()
    logger.info(f"  [Aggregate] Unique brands (pre-norm): {unique_brands_before}.")
    logger.info("  [Aggregate] Normalizing brand names...")
    joined_df = normalize_brand_names(joined_df, brand_col=brand_col)
    
    unique_brands_after = joined_df[brand_col].nunique()
    if unique_brands_before != unique_brands_after:
        logger.info(f"  [Aggregate] After normalization: {unique_brands_after} brands (merged {unique_brands_before - unique_brands_after}).")
    numeric_metrics = [
        'Cost (USD)', 'Conversion Value (USD)', 'Conversions', 'Clicks',
        'Impressions', 'GA4 Revenue', 'GA4 Purchases', 'Revenue (USD)'
    ]
    logger.info("  [Aggregate] Coercing metrics to numeric...")
    for metric in numeric_metrics:
        if metric in joined_df.columns:
            original_dtype = joined_df[metric].dtype
            joined_df[metric] = pd.to_numeric(joined_df[metric], errors='coerce')
            numeric_count = joined_df[metric].notna().sum()
            if numeric_count > 0 and original_dtype != joined_df[metric].dtype:
                logger.debug(f"     • Converted '{metric}' from {original_dtype} to numeric ({numeric_count:,} values)")
    
    # Build aggregation dictionary
    agg_dict = {}
    
    # Date column - keep first
    if 'Date' in joined_df.columns:
        agg_dict['Date'] = 'first'
    
    # Numeric metrics - sum
    for metric in numeric_metrics:
        if metric in joined_df.columns:
            agg_dict[metric] = 'sum'
    
    # Other columns - keep first or most common (exclude groupby key: brand_col or product_key)
    for col in joined_df.columns:
        if col not in agg_dict and col != brand_col and (product_key is None or col != product_key):
            if joined_df[col].dtype == 'object':
                agg_dict[col] = 'first'
            elif pd.api.types.is_numeric_dtype(joined_df[col]):
                agg_dict[col] = 'sum'

    if product_key:
        agg_dict[brand_col] = 'first'
    # Carry rawdata per-product margin and COGS when aggregating by product (per-product primary; brand is fallback)
    if 'Margin_Pct_Product' in joined_df.columns and product_key:
        agg_dict['Margin_Pct_Product'] = 'first'
    if 'Cost_Product' in joined_df.columns and product_key:
        agg_dict['Cost_Product'] = 'first'

    logger.info(f"  [Aggregate] Groupby {'Product' if product_key else 'Brand'} — {len(agg_dict)} agg rules.")
    logger.info("  [Aggregate] Totals before aggregation:")
    for metric in numeric_metrics:
        if metric in joined_df.columns:
            try:
                # Convert to numeric first to handle mixed types (int/str) - fixes TypeError
                total_before = pd.to_numeric(joined_df[metric], errors='coerce').sum()
                if metric in ['Cost (USD)', 'Conversion Value (USD)', 'GA4 Revenue']:
                    logger.info(f"     • {metric}: ${total_before:,.2f}")
                elif metric in ['Clicks', 'Conversions', 'Impressions']:
                    logger.info(f"     • {metric}: {total_before:,.0f}")
                else:
                    logger.info(f"     • {metric}: {total_before:,.2f}")
            except Exception as e:
                logger.warning(f"     • {metric}: Error calculating total ({e})")
    
    # Rows with missing/empty brand are included in main analysis as "No brand" (not excluded)
    excl_mask = joined_df[brand_col].astype(str) == UNMATCHED_BRAND_LABEL
    excl_n = int(excl_mask.sum())
    if excl_n > 0:
        cost_tot = float(pd.to_numeric(joined_df["Cost (USD)"], errors="coerce").sum()) if "Cost (USD)" in joined_df.columns else 0.0
        conv_tot = float(pd.to_numeric(joined_df["Conversion Value (USD)"], errors="coerce").sum()) if "Conversion Value (USD)" in joined_df.columns else 0.0
        cost_ex = float(pd.to_numeric(joined_df.loc[excl_mask, "Cost (USD)"], errors="coerce").sum()) if "Cost (USD)" in joined_df.columns else 0.0
        conv_ex = float(pd.to_numeric(joined_df.loc[excl_mask, "Conversion Value (USD)"], errors="coerce").sum()) if "Conversion Value (USD)" in joined_df.columns else 0.0
        pct_c = 100.0 * cost_ex / cost_tot if cost_tot else 0.0
        pct_v = 100.0 * conv_ex / conv_tot if conv_tot else 0.0
        logger.info(f"  [Aggregate] Rows with missing/empty brand: {excl_n:,} (~{pct_c:.1f}% cost, ~{pct_v:.1f}% conv) — included in main analysis as 'No brand'.")
    try:
        if product_key:
            aggregated = joined_df.groupby(product_key, as_index=False).agg(agg_dict)
            aggregated = aggregated.rename(columns={product_key: 'Product'})
            aggregated['Entity'] = aggregated['Product']
            if brand_col in aggregated.columns:
                aggregated[brand_col] = aggregated[brand_col].fillna(UNMATCHED_BRAND_LABEL)
            else:
                aggregated[brand_col] = UNMATCHED_BRAND_LABEL
            logger.info(f"  [Aggregate] Groupby done: {len(aggregated)} products.")
        else:
            aggregated = joined_df.groupby(brand_col, as_index=False).agg(agg_dict)
            aggregated['Entity'] = aggregated[brand_col]
            # Revenue-weighted average of rawdata Margin_Pct_Product per brand (when present)
            if 'Margin_Pct_Product' in joined_df.columns:
                rev_col = next((c for c in ['Conversion Value (USD)', 'Revenue (USD)'] if c in joined_df.columns), None)
                if rev_col:
                    rev = pd.to_numeric(joined_df[rev_col], errors='coerce').fillna(0)
                    w = joined_df['Margin_Pct_Product'] * rev
                    rawdata_by_brand = joined_df.assign(_w=w, _rev=rev).groupby(brand_col).agg({'_w': 'sum', '_rev': 'sum'}).reset_index()
                    rawdata_by_brand['Margin_Pct_From_Rawdata'] = np.where(
                        rawdata_by_brand['_rev'] > 0,
                        rawdata_by_brand['_w'] / rawdata_by_brand['_rev'],
                        np.nan
                    )
                    aggregated = aggregated.merge(
                        rawdata_by_brand[[brand_col, 'Margin_Pct_From_Rawdata']],
                        on=brand_col,
                        how='left'
                    )
                    n_raw = aggregated['Margin_Pct_From_Rawdata'].notna().sum()
                    logger.info(f"  [Aggregate] Margin from rawdata (revenue-weighted by brand): {n_raw} brands")
            logger.info(f"  [Aggregate] Groupby done: {len(aggregated)} brands.")
        # Missing brand kept in aggregated — analyzed as usual under "No brand" (not split out)
        product_cols_to_remove = ['Product Name', 'Product Title', 'product_name', 'product_title', 'Normalized_Product_Name']
        for col in product_cols_to_remove:
            if col in aggregated.columns and col != 'Product':
                aggregated = aggregated.drop(col, axis=1)
    except Exception as e:
        logger.error(f"  ❌ Error during aggregation: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return joined_df, pd.DataFrame()
    
    logger.info("  [Aggregate] Totals after aggregation:")
    for metric in numeric_metrics:
        if metric in aggregated.columns:
            try:
                total_after = pd.to_numeric(aggregated[metric], errors='coerce').sum()
                if metric in ['Cost (USD)', 'Conversion Value (USD)', 'GA4 Revenue']:
                    logger.info(f"     • {metric}: ${total_after:,.2f}")
                elif metric in ['Clicks', 'Conversions', 'Impressions']:
                    logger.info(f"     • {metric}: {total_after:,.0f}")
                else:
                    logger.info(f"     • {metric}: {total_after:,.2f}")
            except Exception as e:
                logger.warning(f"     • {metric}: Error calculating total ({e})")
    
    _n = len(aggregated)
    if 'Cost (USD)' in aggregated.columns:
        _c = pd.to_numeric(aggregated['Cost (USD)'], errors='coerce').sum()
        logger.info(f"  [Aggregate] Totals: {_n} entities, Cost=${_c:,.2f}")
    else:
        logger.info(f"  [Aggregate] Totals: {_n} entities.")
    if brand_col != 'Brand' and brand_col in aggregated.columns:
        aggregated = aggregated.rename(columns={brand_col: 'Brand'})
        logger.info(f"  [Aggregate] Renamed '{brand_col}' → 'Brand'.")
    
    _lab = 'Entity' if 'Entity' in aggregated.columns else 'Brand'
    if _lab in aggregated.columns:
        logger.info(f"  [Aggregate] Done. {len(aggregated)} {_lab.lower()}s. Sample: {aggregated[_lab].head(3).tolist()}")
    else:
        logger.warning("  [Aggregate] No Entity/Brand in output.")
    return aggregated, pd.DataFrame()


# ============================================================================
# CLUSTERING BY REVENUE / SPEND (K-MEANS, ELBOW / SILHOUETTE)
# ============================================================================

def _get_entity_revenue_spend_filtered(
    aggregated_df: pd.DataFrame,
    spend_col: str = "Cost (USD)",
    revenue_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build per-entity total spend and revenue; filter out entities with both spend=0 and revenue=0.
    Returns DataFrame with columns Entity, total_spend, total_revenue (only rows with spend>0 or revenue>0).
    """
    entity_col = "Entity" if "Entity" in aggregated_df.columns else "Brand"
    if entity_col not in aggregated_df.columns:
        return pd.DataFrame()
    rev_col = revenue_col or next(
        (c for c in ["Revenue (USD)", "Conversion Value (USD)"] if c in aggregated_df.columns),
        None,
    )
    if spend_col not in aggregated_df.columns or not rev_col:
        return pd.DataFrame()
    agg = aggregated_df.groupby(entity_col, as_index=False).agg(
        {spend_col: "sum", rev_col: "sum"}
    )
    agg.columns = [entity_col, "total_spend", "total_revenue"]
    agg["total_spend"] = pd.to_numeric(agg["total_spend"], errors="coerce").fillna(0)
    agg["total_revenue"] = pd.to_numeric(agg["total_revenue"], errors="coerce").fillna(0)
    # Filter out products with revenue 0 and spend 0
    agg = agg[(agg["total_spend"] > 0) | (agg["total_revenue"] > 0)]
    agg = agg.rename(columns={entity_col: "Entity"})
    return agg


def _choose_k_elbow_or_silhouette(
    X: np.ndarray,
    k_max: int = 10,
    use_silhouette: bool = True,
    random_state: int = 42,
) -> int:
    """
    Choose number of clusters using elbow (inertia) or silhouette.
    k_max is capped by min(10, n_samples-1, 20). Tries k from 2 to k_max.
    """
    n = len(X)
    if n < 4:
        return max(1, min(2, n))
    # Allow trying more k: require at least ~3 points per cluster (n//3), not n//10
    k_max = min(k_max, n - 1, 20, max(2, n // 3))
    if k_max < 2:
        return 2
    if KMeans is None:
        return 2
    inertias = []
    silhouettes = []
    k_range = list(range(2, k_max + 1))
    for k in k_range:
        try:
            km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            lab = km.fit_predict(X)
            inertias.append(km.inertia_)
            if use_silhouette and SILHOUETTE_AVAILABLE and silhouette_score is not None and k < n:
                sil = silhouette_score(X, lab)
                silhouettes.append(sil)
            else:
                silhouettes.append(np.nan)
        except Exception:
            inertias.append(np.nan)
            silhouettes.append(np.nan)
    if use_silhouette and not np.all(np.isnan(silhouettes)):
        best_idx = int(np.nanargmax(silhouettes))
        return k_range[best_idx]
    # Elbow: max curvature (second derivative of inertia) or largest drop
    valid = [i for i, v in enumerate(inertias) if not (isinstance(v, float) and np.isnan(v))]
    if len(valid) < 2:
        return 2
    inerts = [inertias[i] for i in valid]
    k_vals = [k_range[i] for i in valid]
    diffs = np.diff(inerts)
    if len(diffs) < 1:
        return k_vals[0]
    # Elbow: index where relative drop is largest
    rel_drops = np.abs(diffs) / (np.array(inerts[:-1]) + 1e-9)
    elbow_idx = int(np.argmax(rel_drops)) + 1
    return k_vals[min(elbow_idx, len(k_vals) - 1)]


def _name_price_clusters_by_ranges(agg: pd.DataFrame, price_col: str = "mean_price") -> Dict[str, str]:
    """
    Name price clusters by actual min–max ranges (e.g. "Under $100", "$100 – $250", "Over $250").
    agg must have columns Cluster (str ids) and price_col. Returns cluster_id -> display name.
    """
    if agg.empty or price_col not in agg.columns or "Cluster" not in agg.columns:
        return {}
    r = agg.groupby("Cluster", as_index=True)[price_col].agg(["min", "max"])
    r = r.sort_values("min").reset_index()
    names = {}
    for i, row in r.iterrows():
        cid = str(row["Cluster"])
        lo, hi = float(row["min"]), float(row["max"])
        if lo <= 0 and hi <= 0:
            names[cid] = "—"
            continue
        lo, hi = max(0, lo), max(0, hi)
        # Round to nice boundaries (e.g. 0, 50, 100, 250, 500)
        def _round_price(p: float) -> int:
            if p <= 0:
                return 0
            if p < 50:
                return int(round(p / 5) * 5) or 5
            if p < 500:
                return int(round(p / 25) * 25)
            if p < 5000:
                return int(round(p / 100) * 100)
            return int(round(p / 500) * 500)
        lo_r, hi_r = _round_price(lo), _round_price(hi)
        if lo_r == hi_r:
            names[cid] = f"${lo_r:,}"
        elif i == 0 and len(r) > 1:
            names[cid] = f"Under ${hi_r:,}"
        elif i == len(r) - 1 and len(r) > 1:
            names[cid] = f"Over ${lo_r:,}"
        else:
            names[cid] = f"${lo_r:,} – ${hi_r:,}"
    return names


def _name_1d_clusters_by_order(centroids_1d: np.ndarray, label: str) -> List[str]:
    """
    Name 1D clusters by position (sorted order). label is e.g. 'Revenue' or 'Spend'.
    Returns names like Low Revenue, Medium Revenue, High Revenue (for k=3) or
    Low, Medium-Low, Medium-High, High for k=4, etc.
    """
    if centroids_1d is None or len(centroids_1d) == 0:
        return []
    k = len(centroids_1d)
    flat = np.asarray(centroids_1d).flatten()
    order = np.argsort(flat)
    # Band names by k
    if k <= 2:
        band_names = ["Low", "High"][:k]
    elif k == 3:
        band_names = ["Low", "Medium", "High"]
    elif k == 4:
        band_names = ["Low", "Medium-Low", "Medium-High", "High"]
    elif k >= 5:
        band_names = ["Low"] + [f"Med-{i}" for i in range(1, k - 1)] + ["High"]
        if k == 5:
            band_names = ["Low", "Med-Low", "Medium", "Med-High", "High"]
    else:
        band_names = [str(i + 1) for i in range(k)]
    # Assign names by sorted order (lowest centroid = Low, etc.)
    names_ordered = [None] * k
    for rank, idx in enumerate(order):
        names_ordered[idx] = band_names[rank] if rank < len(band_names) else str(rank + 1)
    suffix = f" {label}" if label else ""
    return [f"{n}{suffix}" for n in names_ordered]


def _name_clusters_by_centroids(
    centroids: np.ndarray,
    feature_names: List[str],
    X_entity: Optional[np.ndarray] = None,
) -> List[str]:
    """
    Assign readable names to clusters from centroid positions. Uses Low/Medium/High for
    both Revenue and Spend so all 9 combos can appear (e.g. High Spend / Low Revenue,
    Medium Revenue / Medium Spend). Thresholds are based on the full entity data (X_entity)
    when provided, so with 2 clusters we can still get e.g. High/Low vs Low/High; otherwise
    percentiles are computed from centroid values only.
    """
    if centroids is None or len(centroids) == 0:
        return []
    n_clusters = len(centroids)
    spend_idx = 0 if "spend" in feature_names[0].lower() else 1
    rev_idx = 1 - spend_idx
    spend_vals = centroids[:, spend_idx]
    rev_vals = centroids[:, rev_idx]
    # Use full entity data for thresholds so Low/Medium/High reflect global range; enables all combos
    if X_entity is not None and len(X_entity) > 0 and X_entity.shape[1] >= 2:
        s_lo, s_mid, s_hi = np.percentile(X_entity[:, spend_idx], [33, 50, 67])
        r_lo, r_mid, r_hi = np.percentile(X_entity[:, rev_idx], [33, 50, 67])
    else:
        s_lo, s_mid, s_hi = np.percentile(spend_vals, [33, 50, 67])
        r_lo, r_mid, r_hi = np.percentile(rev_vals, [33, 50, 67])
    names = []
    for i in range(n_clusters):
        s, r = spend_vals[i], rev_vals[i]
        if s <= s_lo:
            spend_label = "Low Spend"
        elif s <= s_hi:
            spend_label = "Medium Spend"
        else:
            spend_label = "High Spend"
        if r <= r_lo:
            rev_label = "Low Revenue"
        elif r <= r_hi:
            rev_label = "Medium Revenue"
        else:
            rev_label = "High Revenue"
        names.append(f"{rev_label} / {spend_label}")
    # Ensure unique names: when multiple centroids fall in the same band, append #2, #3, ...
    seen: Dict[str, int] = {}
    result = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        result.append(f"{n} #{seen[n]}" if seen[n] > 1 else n)
    return result


def cluster_entities_by_revenue_spend(
    aggregated_df: pd.DataFrame,
    spend_col: str = "Cost (USD)",
    revenue_col: Optional[str] = None,
    k_max: int = 10,
    min_clusters: Optional[int] = None,
    use_log_scale: bool = True,
    use_silhouette: bool = True,
    random_state: int = 42,
) -> Tuple[Dict[str, str], Dict[str, str], int, Optional[pd.DataFrame]]:
    """
    Cluster entities (products/brands) by total Revenue and Spend using K-Means.
    Filters out entities with both revenue=0 and spend=0. Chooses K via elbow or silhouette.
    min_clusters: if set (e.g. 3), use at least that many clusters when k_max allows, so more
    Revenue/Spend combos appear (e.g. Low/High, Medium/Medium, High/High).

    Returns:
        entity_to_cluster_id: Entity -> cluster_id (str, e.g. "0", "1")
        cluster_id_to_name: cluster_id -> human name (e.g. "High Revenue / High Spend")
        n_clusters: number of clusters
        entity_df: DataFrame with Entity, total_spend, total_revenue, Cluster, ClusterName (for entities with spend>0 or revenue>0)
    """
    entity_df = _get_entity_revenue_spend_filtered(
        aggregated_df, spend_col=spend_col, revenue_col=revenue_col
    )
    if entity_df.empty or len(entity_df) < 2:
        return {}, {}, 0, None
    X = entity_df[["total_spend", "total_revenue"]].values.astype(float)
    if use_log_scale:
        X = np.log1p(np.maximum(X, 0))
    n = len(X)
    # Allow more clusters when n is larger: at least ~3 entities per cluster (n//3)
    k_max = min(k_max, max(2, n // 3), 20)
    if k_max < 2:
        entity_df["Cluster"] = "0"
        entity_df["ClusterName"] = "All"
        return (
            entity_df.set_index("Entity")["Cluster"].to_dict(),
            {"0": "All"},
            1,
            entity_df,
        )
    k = _choose_k_elbow_or_silhouette(X, k_max=k_max, use_silhouette=use_silhouette, random_state=random_state)
    # Optionally enforce a minimum number of clusters so we get more than 2 groups (e.g. Low/High, Medium/Medium, etc.)
    if min_clusters is not None and min_clusters >= 2:
        k = max(k, min(min_clusters, k_max, n))
    k = min(max(2, k), n)
    if KMeans is None:
        entity_df["Cluster"] = "0"
        entity_df["ClusterName"] = "All"
        return (
            entity_df.set_index("Entity")["Cluster"].to_dict(),
            {"0": "All"},
            1,
            entity_df,
        )
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    centroids = km.cluster_centers_
    if use_log_scale:
        centroids = np.expm1(centroids)
    # Pass full entity data (original scale) so Low/Medium/High thresholds reflect global range → all combos (e.g. High Spend / Low Revenue)
    X_original = entity_df[["total_spend", "total_revenue"]].values.astype(float)
    names = _name_clusters_by_centroids(centroids, ["total_spend", "total_revenue"], X_entity=X_original)
    cluster_id_to_name = {str(i): (names[i] if i < len(names) else f"Cluster {i}") for i in range(k)}
    entity_df["Cluster"] = labels.astype(str)
    entity_df["ClusterName"] = entity_df["Cluster"].map(cluster_id_to_name)
    entity_to_cluster_id = entity_df.set_index("Entity")["Cluster"].to_dict()
    logger.info(f"  [Clustering] K-Means k={k} on {len(entity_df)} entities (Revenue/Spend); names: {list(cluster_id_to_name.values())}")
    return entity_to_cluster_id, cluster_id_to_name, k, entity_df


def cluster_entities_by_revenue_spend_separate(
    aggregated_df: pd.DataFrame,
    spend_col: str = "Cost (USD)",
    revenue_col: Optional[str] = None,
    k_max_per_dim: int = 8,
    min_clusters_per_dim: int = 3,
    use_log_scale: bool = True,
    use_silhouette: bool = True,
    random_state: int = 42,
) -> Tuple[Dict[str, str], Dict[str, str], int, Optional[pd.DataFrame]]:
    """
    Cluster entities by Revenue and Spend **separately**: one K-Means on revenue (1D),
    one on spend (1D). The algorithm chooses k_rev and k_spend by elbow/silhouette.
    min_clusters_per_dim (e.g. 3) ensures at least Low/Medium/High per dimension when allowed.
    Each entity gets a combo (revenue_cluster, spend_cluster); possible combinations
    = k_rev × k_spend; only combos that exist in the data appear as groups (e.g. High
    Revenue / Low Spend, Medium Revenue / Medium Spend).

    Returns:
        entity_to_cluster_id: Entity -> combo id (e.g. "2_1")
        cluster_id_to_name: combo id -> human name (e.g. "High Revenue / Low Spend")
        n_clusters: number of distinct combo groups present in the data
        entity_df: DataFrame with Entity, total_spend, total_revenue, Cluster, ClusterName
    """
    entity_df = _get_entity_revenue_spend_filtered(
        aggregated_df, spend_col=spend_col, revenue_col=revenue_col
    )
    if entity_df.empty or len(entity_df) < 2:
        return {}, {}, 0, None
    n = len(entity_df)
    rev_1d = entity_df[["total_revenue"]].values.astype(float)
    spend_1d = entity_df[["total_spend"]].values.astype(float)
    if use_log_scale:
        rev_1d = np.log1p(np.maximum(rev_1d, 0))
        spend_1d = np.log1p(np.maximum(spend_1d, 0))
    k_max = min(k_max_per_dim, max(2, n // 3), 10)
    if k_max < 2:
        entity_df["Cluster"] = "0"
        entity_df["ClusterName"] = "All"
        return (
            entity_df.set_index("Entity")["Cluster"].to_dict(),
            {"0": "All"},
            1,
            entity_df,
        )
    if KMeans is None:
        entity_df["Cluster"] = "0"
        entity_df["ClusterName"] = "All"
        return (
            entity_df.set_index("Entity")["Cluster"].to_dict(),
            {"0": "All"},
            1,
            entity_df,
        )
    # Choose k for revenue and k for spend independently; enforce minimum so we get Low/Medium/High
    k_rev = _choose_k_elbow_or_silhouette(rev_1d, k_max=k_max, use_silhouette=use_silhouette, random_state=random_state)
    k_spend = _choose_k_elbow_or_silhouette(spend_1d, k_max=k_max, use_silhouette=use_silhouette, random_state=random_state)
    k_min = min(max(2, min_clusters_per_dim), k_max, n)
    k_rev = min(max(k_rev, k_min), n)
    k_spend = min(max(k_spend, k_min), n)
    km_rev = KMeans(n_clusters=k_rev, random_state=random_state, n_init=10)
    km_spend = KMeans(n_clusters=k_spend, random_state=random_state, n_init=10)
    labels_rev = km_rev.fit_predict(rev_1d).astype(int)
    labels_spend = km_spend.fit_predict(spend_1d).astype(int)
    rev_centroids = km_rev.cluster_centers_.flatten()
    spend_centroids = km_spend.cluster_centers_.flatten()
    if use_log_scale:
        rev_centroids = np.expm1(rev_centroids)
        spend_centroids = np.expm1(spend_centroids)
    rev_names = _name_1d_clusters_by_order(rev_centroids, "Revenue")
    spend_names = _name_1d_clusters_by_order(spend_centroids, "Spend")
    # Combo id = "rev_spend" (e.g. "0_1", "2_0"); name = "High Revenue / Low Spend"
    entity_df["_rev_c"] = labels_rev
    entity_df["_spend_c"] = labels_spend
    entity_df["Cluster"] = entity_df["_rev_c"].astype(str) + "_" + entity_df["_spend_c"].astype(str)
    cluster_id_to_name = {}
    for cid in entity_df["Cluster"].unique():
        r, s = cid.split("_", 1)
        ri, si = int(r), int(s)
        rev_label = rev_names[ri] if ri < len(rev_names) else f"R{ri}"
        spend_label = spend_names[si] if si < len(spend_names) else f"S{si}"
        cluster_id_to_name[cid] = f"{rev_label} / {spend_label}"
    entity_df["ClusterName"] = entity_df["Cluster"].map(cluster_id_to_name)
    entity_df = entity_df.drop(columns=["_rev_c", "_spend_c"])
    entity_to_cluster_id = entity_df.set_index("Entity")["Cluster"].to_dict()
    n_combos = len(cluster_id_to_name)
    logger.info(
        f"  [Clustering] Separate Revenue (k={k_rev}) × Spend (k={k_spend}) → {n_combos} combo groups; "
        f"names: {list(cluster_id_to_name.values())}"
    )
    return entity_to_cluster_id, cluster_id_to_name, n_combos, entity_df


def cluster_entities_by_revenue_only(
    aggregated_df: pd.DataFrame,
    spend_col: str = "Cost (USD)",
    revenue_col: Optional[str] = None,
    k_max: int = 10,
    min_clusters: Optional[int] = None,
    n_clusters: Optional[int] = None,
    use_log_scale: bool = True,
    use_silhouette: bool = True,
    random_state: int = 42,
) -> Tuple[Dict[str, str], Dict[str, str], int, Optional[pd.DataFrame]]:
    """
    Cluster entities by **revenue only** (1D). Boundaries (limits) are always from K-Means.
    If n_clusters is set (e.g. 3), use exactly that many bands; otherwise k is chosen by elbow/silhouette.
    min_clusters: if set, use at least that many bands (ignored when n_clusters is set).

    Returns:
        entity_to_cluster_id: Entity -> cluster id ("0", "1", "2", ...)
        cluster_id_to_name: cluster id -> human name ("Low Revenue", "Medium Revenue", ...)
        n_clusters: number of revenue bands
        entity_df: DataFrame with Entity, total_spend, total_revenue, Cluster, ClusterName
    """
    entity_df = _get_entity_revenue_spend_filtered(
        aggregated_df, spend_col=spend_col, revenue_col=revenue_col
    )
    if entity_df.empty or len(entity_df) < 2:
        return {}, {}, 0, None
    n = len(entity_df)
    rev_1d = entity_df[["total_revenue"]].values.astype(float)
    if use_log_scale:
        rev_1d = np.log1p(np.maximum(rev_1d, 0))
    k_max = min(k_max, max(2, n // 3), 10)
    if k_max < 2:
        entity_df["Cluster"] = "0"
        entity_df["ClusterName"] = "All"
        return (
            entity_df.set_index("Entity")["Cluster"].to_dict(),
            {"0": "All"},
            1,
            entity_df,
        )
    if KMeans is None:
        entity_df["Cluster"] = "0"
        entity_df["ClusterName"] = "All"
        return (
            entity_df.set_index("Entity")["Cluster"].to_dict(),
            {"0": "All"},
            1,
            entity_df,
        )
    if n_clusters is not None and n_clusters >= 2:
        k = min(n_clusters, n, k_max)
    else:
        k = _choose_k_elbow_or_silhouette(rev_1d, k_max=k_max, use_silhouette=use_silhouette, random_state=random_state)
        if min_clusters is not None and min_clusters >= 2:
            k_min = min(min_clusters, k_max, n)
            k = max(k, k_min)
        k = min(max(2, k), n)
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(rev_1d).astype(int)
    centroids = km.cluster_centers_.flatten()
    if use_log_scale:
        centroids = np.expm1(centroids)
    names = _name_1d_clusters_by_order(centroids, "Revenue")
    entity_df["Cluster"] = labels.astype(str)
    cluster_id_to_name = {str(i): (names[i] if i < len(names) else f"Revenue {i}") for i in range(k)}
    entity_df["ClusterName"] = entity_df["Cluster"].map(cluster_id_to_name)
    entity_to_cluster_id = entity_df.set_index("Entity")["Cluster"].to_dict()
    logger.info(f"  [Clustering] Revenue only: k={k} bands — {list(cluster_id_to_name.values())}")
    return entity_to_cluster_id, cluster_id_to_name, k, entity_df


def cluster_entities_by_price(
    joined_df: pd.DataFrame,
    entity_col: str,
    price_col: str,
    k: int = 3,
    k_max: int = 6,
    use_silhouette: bool = True,
    random_state: int = 42,
) -> Tuple[Dict[str, str], Dict[str, str], int, Optional[pd.DataFrame]]:
    """
    Cluster entities by mean price (1D K-Means). Used for price-band grouping in the first group table.
    Returns entity_to_cluster_id, cluster_id_to_name, n_clusters, entity_df (Entity, mean_price, Cluster, ClusterName).
    """
    if entity_col not in joined_df.columns or price_col not in joined_df.columns:
        return {}, {}, 0, None
    grp = joined_df.copy()
    grp["_entity"] = grp[entity_col].astype(str).str.strip()
    grp[price_col] = pd.to_numeric(grp[price_col], errors="coerce")
    agg = grp.groupby("_entity", as_index=False)[price_col].mean()
    agg = agg.rename(columns={"_entity": "Entity", price_col: "mean_price"})
    agg["mean_price"] = pd.to_numeric(agg["mean_price"], errors="coerce")
    agg = agg.dropna(subset=["mean_price"])
    agg = agg[agg["mean_price"] > 0]
    if agg.empty or len(agg) < 2:
        return {}, {}, 0, None
    n = len(agg)
    price_1d = agg[["mean_price"]].values.astype(float)
    price_1d = np.log1p(np.maximum(price_1d, 0))
    k_max = min(k_max, max(2, n // 3), 10)
    if k_max < 2:
        agg["Cluster"] = "0"
        agg["ClusterName"] = "All"
        return agg.set_index("Entity")["Cluster"].to_dict(), {"0": "All"}, 1, agg
    if KMeans is None:
        agg["Cluster"] = "0"
        agg["ClusterName"] = "All"
        return agg.set_index("Entity")["Cluster"].to_dict(), {"0": "All"}, 1, agg
    k_use = min(max(2, k), n, k_max)
    km = KMeans(n_clusters=k_use, random_state=random_state, n_init=10)
    labels = km.fit_predict(price_1d).astype(int)
    agg["Cluster"] = labels.astype(str)
    cluster_id_to_name = _name_price_clusters_by_ranges(agg, "mean_price")
    if not cluster_id_to_name:
        cluster_id_to_name = {str(i): f"Price {i}" for i in range(k_use)}
    agg["ClusterName"] = agg["Cluster"].map(cluster_id_to_name)
    entity_to_cluster_id = agg.set_index("Entity")["Cluster"].to_dict()
    logger.info(f"  [Clustering] Price bands (K-Means): k={k_use} — {list(cluster_id_to_name.values())}")
    return entity_to_cluster_id, cluster_id_to_name, k_use, agg


# ---------------------------------------------------------------------------
# ML MODELS — VARIABLES USED
# ---------------------------------------------------------------------------
# The ML (per-entity) models predict REVENUE from SPEND. One model per product (or brand when product data unavailable).
#
# Input (feature X):  SPEND  — e.g. "Cost (USD)", aggregated by Product + Date (or Brand + Date).
#                     Each row = one date for one product/brand; value = total ad spend that day.
# Target (output y):  REVENUE — e.g. "Conversion Value (USD)" or "GA4 Revenue",
#                     same aggregation; value = total revenue that day.
# Optional:           When available and positive, deseasonalized series (spend_deseason,
#                     revenue_deseason) are used instead of raw to reduce seasonality.
# Date:               Used only for time-based train/test split (last 20% = holdout),
#                     not as a predictor. So the model is strictly revenue = f(spend).
#
# The 7 candidate curves (linear, quadratic, log, power_law, exponential_decay, hill, sigmoid)
# are fit with spend as X and revenue as y. Best by AIC; then optimal spend maximizes
# profit (revenue - spend) and ML target COS = optimal_spend / optimal_revenue * 100.
# ---------------------------------------------------------------------------


def prepare_historical_data_for_modeling(
    raw_data: pd.DataFrame,
    client_label: str = "Unknown"
) -> pd.DataFrame:
    """
    Prepare historical data for statistical modeling - aggregates by Product + Date (or Brand + Date) for time-series analysis.
    
    Uses Product + Date when product names exist; otherwise falls back to Brand + Date.
    
    IMPORTANT: This function needs RAW joined data (with Date column). It should NOT receive aggregated data.
    
    Args:
        raw_data: Joined DataFrame (before aggregation) - needs Date column for time-series
        client_label: Client name for logging
    
    Returns:
        Prepared DataFrame with Entity (product or brand) + Date combinations
    """
    logger.info("  " + "="*80)
    logger.info(f"  📊 PREPARING HISTORICAL DATA FOR MODELING: {client_label}")
    logger.info("  " + "="*80)
    
    if raw_data.empty:
        logger.warning("  ⚠️  Raw DataFrame is empty")
        return pd.DataFrame()
    
    # Find product column (prefer product-level for ML)
    product_col = None
    for col in ['Normalized_Product_Name', 'Product Name', 'Product Title']:
        if col in raw_data.columns and raw_data[col].notna().any():
            non_empty = (raw_data[col].astype(str).str.strip() != '').sum()
            if non_empty > 0:
                product_col = col
                break
    
    # Find brand column (required for normalization and fallback)
    brand_col = None
    brand_info = detect_brand_columns(raw_data, "Raw Data")
    if brand_info['brand_col']:
        brand_col = brand_info['brand_col']
    else:
        for col in ['Brand', 'brand']:
            if col in raw_data.columns:
                brand_col = col
                break
    
    if not brand_col:
        logger.error("  ❌ Brand column not found - cannot prepare historical data")
        return pd.DataFrame()
    
    # Normalize brand names before processing
    logger.info("  🔧 Normalizing brand names for modeling data...")
    raw_data = normalize_brand_names(raw_data, brand_col=brand_col)
    
    # Ensure Date column exists
    if 'Date' not in raw_data.columns:
        logger.error("  ❌ Date column not found - cannot prepare historical data")
        logger.error(f"     Available columns: {list(raw_data.columns)[:30]}")
        return pd.DataFrame()
    
    # Convert Date to datetime
    raw_data = raw_data.copy()
    raw_data['Date'] = pd.to_datetime(raw_data['Date'], errors='coerce')
    
    # Find spend and revenue columns
    spend_col = None
    revenue_col = None
    for col in raw_data.columns:
        if col == 'Cost (USD)' or 'Cost (USD)' in col:
            spend_col = col
            break
        if ('cost' in col.lower() or 'spend' in col.lower()) and spend_col is None:
            spend_col = col
    for col in raw_data.columns:
        if col == 'Conversion Value (USD)' or 'Conversion Value (USD)' in col or 'GA4 Revenue' in col:
            revenue_col = col
            break
        if ('revenue' in col.lower() or 'conversion.value' in col.lower() or 'conversion value' in col.lower()) and revenue_col is None:
            revenue_col = col
    
    if not spend_col or not revenue_col:
        logger.error(f"  ❌ Could not find spend/revenue columns")
        logger.error(f"     Available columns: {list(raw_data.columns)[:30]}")
        return pd.DataFrame()
    
    # Use product-level when product data exists; else brand-level
    entity_col = product_col if product_col else brand_col
    use_product_level = product_col is not None
    logger.info(f"  ✅ Found spend column: '{spend_col}'")
    logger.info(f"  ✅ Found revenue column: '{revenue_col}'")
    logger.info(f"  ✅ Using {'Product' if use_product_level else 'Brand'}-level aggregation (entity: '{entity_col}')")
    
    agg_dict = {
        spend_col: 'sum',
        revenue_col: 'sum'
    }
    for col in ['Clicks', 'Conversions', 'Impressions', 'GA4 Revenue', 'GA4 Purchases']:
        if col in raw_data.columns:
            agg_dict[col] = 'sum'
    if use_product_level and brand_col and brand_col not in [entity_col, 'Date']:
        agg_dict[brand_col] = 'first'  # Keep brand for margin lookup
    
    grouped = raw_data.groupby([entity_col, 'Date'], as_index=False).agg(agg_dict)
    
    # Exclude only empty product names; missing brand is kept and analyzed as "No brand"
    if use_product_level:
        estr = grouped[entity_col].astype(str).str.strip()
        grouped = grouped[estr.notna() & (estr != '') & (estr.str.lower() != 'nan')].copy()
    else:
        grouped = grouped.copy()
    
    grouped['Entity'] = grouped[entity_col].astype(str).str.strip()
    
    # Ensure numeric columns are numeric
    numeric_cols = [spend_col, revenue_col, 'Clicks', 'Conversions', 'Impressions', 'GA4 Revenue', 'GA4 Purchases']
    for col in numeric_cols:
        if col in grouped.columns:
            grouped[col] = pd.to_numeric(grouped[col], errors='coerce')
    
    # Seasonality: month, Fourier terms, deseasonalization
    grouped['month'] = grouped['Date'].dt.month
    grouped['month_sin'] = np.sin(2 * np.pi * grouped['month'] / 12)
    grouped['month_cos'] = np.cos(2 * np.pi * grouped['month'] / 12)
    monthly_rev = grouped.groupby('month')[revenue_col].transform('mean')
    global_rev = grouped[revenue_col].mean()
    grouped['revenue_deseason'] = grouped[revenue_col] - (monthly_rev - global_rev)
    monthly_spend = grouped.groupby('month')[spend_col].transform('mean')
    global_spend = grouped[spend_col].mean()
    grouped['spend_deseason'] = grouped[spend_col] - (monthly_spend - global_spend)
    
    entity_label = 'products' if use_product_level else 'brands'
    logger.info(f"  ✅ Prepared {len(grouped):,} rows for modeling ({entity_label} + Date)")
    logger.info(f"     • Unique {entity_label}: {grouped['Entity'].nunique()}")
    logger.info(f"     • Unique dates: {grouped['Date'].nunique()}")
    if len(grouped) > 0:
        logger.info(f"     • Date range: {grouped['Date'].min()} to {grouped['Date'].max()}")
        entity_counts = grouped['Entity'].value_counts()
        logger.info(f"     • {entity_label.title()} with ≥8 observations: {(entity_counts >= 8).sum()}")
        logger.info(f"     • {entity_label.title()} with <8 observations: {(entity_counts < 8).sum()}")
        logger.info(f"     • Min observations per {entity_label[:-1]}: {entity_counts.min()}")
        logger.info(f"     • Max observations per {entity_label[:-1]}: {entity_counts.max()}")
    
    return grouped

# ============================================================================
# STATISTICAL ANALYSIS FUNCTIONS
# ============================================================================

def fit_linear_model(spend: np.ndarray, revenue: np.ndarray) -> Dict[str, Any]:
    """Fit linear model: Revenue = a * Spend + b. Uses scipy.stats.linregress for p_value."""
    if not SCIPY_AVAILABLE or len(spend) < 2:
        return {'success': False, 'error': 'Insufficient data or scipy not available'}
    
    try:
        from scipy.stats import linregress
        slope, intercept, r_value, p_value, std_err = linregress(spend, revenue)
        a, b = slope, intercept
        r2 = r_value ** 2
        n = len(spend)
        mse = np.mean((revenue - (a * spend + b)) ** 2)
        aic = n * np.log(mse) + 2 * 2  # 2 parameters
        
        n, p = len(spend), 2
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else r2
        return {
            'success': True,
            'model_type': 'linear',
            'params': {'a': a, 'b': b},
            'r2': r2,
            'adj_r2': adj_r2,
            'n_params': p,
            'aic': aic,
            'p_value': p_value,
            'predict_func': lambda s: a * s + b
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def _pvalue_from_r2_np(r2: float, n: int, p: int) -> Optional[float]:
    """Compute approximate p-value for nonlinear model via F-test: model vs constant."""
    if not SCIPY_AVAILABLE or f_dist is None or n <= p or (1 - r2) <= 0:
        return None
    try:
        F = (r2 / p) / ((1 - r2) / (n - p))
        return float(1 - f_dist.cdf(F, p, n - p))
    except Exception:
        return None


def fit_quadratic_model(spend: np.ndarray, revenue: np.ndarray) -> Dict[str, Any]:
    """Fit quadratic model: Revenue = a * Spend² + b * Spend + c"""
    if not SCIPY_AVAILABLE or len(spend) < 3:
        return {'success': False, 'error': 'Insufficient data or scipy not available'}
    
    try:
        def quadratic_func(x, a, b, c):
            return a * x**2 + b * x + c
        
        popt, pcov = curve_fit(quadratic_func, spend, revenue, maxfev=10000)
        a, b, c = popt
        
        # Calculate R²
        y_pred = quadratic_func(spend, a, b, c)
        ss_res = np.sum((revenue - y_pred) ** 2)
        ss_tot = np.sum((revenue - np.mean(revenue)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Calculate AIC, adj_r2, p_value
        n = len(spend)
        p = 3
        mse = ss_res / n
        aic = n * np.log(mse) + 2 * p
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else r2
        p_value = _pvalue_from_r2_np(r2, n, p)
        return {
            'success': True,
            'model_type': 'quadratic',
            'params': {'a': a, 'b': b, 'c': c},
            'r2': r2,
            'adj_r2': adj_r2,
            'n_params': p,
            'aic': aic,
            'p_value': p_value,
            'predict_func': lambda s: quadratic_func(s, a, b, c)
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def fit_logarithmic_model(spend: np.ndarray, revenue: np.ndarray) -> Dict[str, Any]:
    """Fit logarithmic model: Revenue = a * ln(Spend) + b"""
    if not SCIPY_AVAILABLE or len(spend) < 2:
        return {'success': False, 'error': 'Insufficient data or scipy not available'}
    
    try:
        # Filter out zero/negative spend
        valid_mask = spend > 0
        if valid_mask.sum() < 2:
            return {'success': False, 'error': 'Insufficient valid data (spend > 0)'}
        
        spend_valid = spend[valid_mask]
        revenue_valid = revenue[valid_mask]
        
        def log_func(x, a, b):
            return a * np.log(x) + b
        
        popt, pcov = curve_fit(log_func, spend_valid, revenue_valid, maxfev=10000)
        a, b = popt
        
        # Calculate R²
        y_pred = log_func(spend_valid, a, b)
        ss_res = np.sum((revenue_valid - y_pred) ** 2)
        ss_tot = np.sum((revenue_valid - np.mean(revenue_valid)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        n = len(spend_valid)
        p = 2
        mse = ss_res / n
        aic = n * np.log(mse) + 2 * p
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else r2
        p_value = _pvalue_from_r2_np(r2, n, p)
        return {
            'success': True,
            'model_type': 'logarithmic',
            'params': {'a': a, 'b': b},
            'r2': r2,
            'adj_r2': adj_r2,
            'n_params': p,
            'aic': aic,
            'p_value': p_value,
            'predict_func': lambda s: log_func(np.maximum(s, 0.01), a, b)  # Avoid log(0)
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def fit_power_law_model(spend: np.ndarray, revenue: np.ndarray) -> Dict[str, Any]:
    """Fit power law model: Revenue = a * Spend^b"""
    if not SCIPY_AVAILABLE or len(spend) < 2:
        return {'success': False, 'error': 'Insufficient data or scipy not available'}
    
    try:
        # Filter out zero/negative spend
        valid_mask = (spend > 0) & (revenue > 0)
        if valid_mask.sum() < 2:
            return {'success': False, 'error': 'Insufficient valid data'}
        
        spend_valid = spend[valid_mask]
        revenue_valid = revenue[valid_mask]
        
        def power_func(x, a, b):
            return a * (x ** b)
        
        popt, pcov = curve_fit(power_func, spend_valid, revenue_valid, maxfev=10000)
        a, b = popt
        
        # Calculate R²
        y_pred = power_func(spend_valid, a, b)
        ss_res = np.sum((revenue_valid - y_pred) ** 2)
        ss_tot = np.sum((revenue_valid - np.mean(revenue_valid)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        n = len(spend_valid)
        p = 2
        mse = ss_res / n
        aic = n * np.log(mse) + 2 * p
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else r2
        p_value = _pvalue_from_r2_np(r2, n, p)
        return {
            'success': True,
            'model_type': 'power_law',
            'params': {'a': a, 'b': b},
            'r2': r2,
            'adj_r2': adj_r2,
            'n_params': p,
            'aic': aic,
            'p_value': p_value,
            'predict_func': lambda s: power_func(np.maximum(s, 0.01), a, b)
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def fit_exponential_decay_model(spend: np.ndarray, revenue: np.ndarray) -> Dict[str, Any]:
    """Fit exponential decay model: Revenue = a * (1 - exp(-b * Spend))"""
    if not SCIPY_AVAILABLE or len(spend) < 2:
        return {'success': False, 'error': 'Insufficient data or scipy not available'}
    
    try:
        valid_mask = spend >= 0
        if valid_mask.sum() < 2:
            return {'success': False, 'error': 'Insufficient valid data'}
        
        spend_valid = spend[valid_mask]
        revenue_valid = revenue[valid_mask]
        
        def exp_decay_func(x, a, b):
            return a * (1 - np.exp(-b * np.maximum(x, 0)))
        
        popt, pcov = curve_fit(exp_decay_func, spend_valid, revenue_valid, maxfev=10000)
        a, b = popt
        
        # Calculate R²
        y_pred = exp_decay_func(spend_valid, a, b)
        ss_res = np.sum((revenue_valid - y_pred) ** 2)
        ss_tot = np.sum((revenue_valid - np.mean(revenue_valid)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        n = len(spend_valid)
        p = 2
        mse = ss_res / n
        aic = n * np.log(mse) + 2 * p
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else r2
        p_value = _pvalue_from_r2_np(r2, n, p)
        return {
            'success': True,
            'model_type': 'exponential_decay',
            'params': {'a': a, 'b': b},
            'r2': r2,
            'adj_r2': adj_r2,
            'n_params': p,
            'aic': aic,
            'p_value': p_value,
            'predict_func': lambda s: exp_decay_func(s, a, b)
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def fit_hill_function_model(spend: np.ndarray, revenue: np.ndarray) -> Dict[str, Any]:
    """Fit Hill function model: Revenue = (Vmax * Spend) / (Km + Spend)"""
    if not SCIPY_AVAILABLE or len(spend) < 2:
        return {'success': False, 'error': 'Insufficient data or scipy not available'}
    
    try:
        valid_mask = spend > 0
        if valid_mask.sum() < 2:
            return {'success': False, 'error': 'Insufficient valid data'}
        
        spend_valid = spend[valid_mask]
        revenue_valid = revenue[valid_mask]
        
        def hill_func(x, vmax, km):
            return (vmax * x) / (km + x)
        
        popt, pcov = curve_fit(hill_func, spend_valid, revenue_valid, maxfev=10000)
        vmax, km = popt
        
        # Calculate R²
        y_pred = hill_func(spend_valid, vmax, km)
        ss_res = np.sum((revenue_valid - y_pred) ** 2)
        ss_tot = np.sum((revenue_valid - np.mean(revenue_valid)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        n = len(spend_valid)
        p = 2
        mse = ss_res / n
        aic = n * np.log(mse) + 2 * p
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else r2
        p_value = _pvalue_from_r2_np(r2, n, p)
        return {
            'success': True,
            'model_type': 'hill_function',
            'params': {'vmax': vmax, 'km': km},
            'r2': r2,
            'adj_r2': adj_r2,
            'n_params': p,
            'aic': aic,
            'p_value': p_value,
            'predict_func': lambda s: hill_func(np.maximum(s, 0.01), vmax, km)
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def fit_sigmoid_model(spend: np.ndarray, revenue: np.ndarray) -> Dict[str, Any]:
    """Fit sigmoid model: Revenue = a / (1 + exp(-b * (Spend - c)))"""
    if not SCIPY_AVAILABLE or len(spend) < 3:
        return {'success': False, 'error': 'Insufficient data or scipy not available'}
    
    try:
        valid_mask = spend >= 0
        if valid_mask.sum() < 3:
            return {'success': False, 'error': 'Insufficient valid data'}
        
        spend_valid = spend[valid_mask]
        revenue_valid = revenue[valid_mask]
        
        def sigmoid_func(x, a, b, c):
            return a / (1 + np.exp(-b * (x - c)))
        
        # Initial parameter estimates
        a_init = revenue_valid.max() * 1.1
        b_init = 0.01
        c_init = spend_valid.mean()
        
        popt, pcov = curve_fit(
            sigmoid_func, spend_valid, revenue_valid,
            p0=[a_init, b_init, c_init],
            maxfev=10000
        )
        a, b, c = popt
        
        # Calculate R²
        y_pred = sigmoid_func(spend_valid, a, b, c)
        ss_res = np.sum((revenue_valid - y_pred) ** 2)
        ss_tot = np.sum((revenue_valid - np.mean(revenue_valid)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        n = len(spend_valid)
        p = 3
        mse = ss_res / n
        aic = n * np.log(mse) + 2 * p
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else r2
        p_value = _pvalue_from_r2_np(r2, n, p)
        return {
            'success': True,
            'model_type': 'sigmoid',
            'params': {'a': a, 'b': b, 'c': c},
            'r2': r2,
            'adj_r2': adj_r2,
            'n_params': p,
            'aic': aic,
            'p_value': p_value,
            'predict_func': lambda s: sigmoid_func(s, a, b, c)
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def validate_model_quality(
    model_result: Dict[str, Any],
    spend: np.ndarray,
    revenue: np.ndarray,
    min_r2: float = 0.15,
    min_n: int = 8
) -> Tuple[bool, str]:
    """
    Validate model quality based on business logic and statistical criteria.
    
    Returns:
        Tuple of (is_valid, reason)
    """
    if not model_result.get('success'):
        return False, model_result.get('error', 'Model fitting failed')
    
    r2 = model_result.get('r2', 0)
    n = len(spend)
    
    # Check R² threshold
    if r2 < min_r2:
        return False, f"R² ({r2:.4f}) below threshold ({min_r2})"
    
    # Check sample size
    if n < min_n:
        return False, f"Sample size ({n}) below minimum ({min_n})"
    
    # Check for negative slopes (revenue should increase with spend)
    params = model_result.get('params', {})
    model_type = model_result.get('model_type', '')
    predict_func = model_result.get('predict_func')
    
    if predict_func:
        # Test at two spend levels
        test_spend = np.array([spend.min(), spend.max()])
        test_revenue = predict_func(test_spend)
        
        if test_revenue[1] <= test_revenue[0]:
            return False, "Revenue does not increase with spend (negative or zero slope)"
    
    # Model-specific validations
    if model_type == 'quadratic':
        a = params.get('a', 0)
        # Check for unrealistic coefficients
        if abs(a) > 1e6:
            return False, "Unrealistic quadratic coefficient"
    
    if model_type == 'power_law':
        b = params.get('b', 0)
        if b < 0:
            return False, "Negative power law exponent (revenue decreases with spend)"
    
    # Check for overfitting (very high R² with very small sample only; stricter cases are penalized in reliability score)
    if n < 5 and r2 > 0.95:
        return False, f"Potential overfitting (R²={r2:.4f} with n={n})"
    
    return True, "Model passed validation"


def test_all_models_for_case(
    spend: np.ndarray,
    revenue: np.ndarray,
    case_name: str = "Unknown",
    min_r2: float = 0.15,
    min_n: int = 8,
    dates: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Test all 7 models for a case (brand/category) and select the best.
    If dates is provided and n>=10, uses time-based 80/20 train/test: fit on train, report holdout R²/MAE.
    Also adds residual stats (mean, std, skew, normality) to the best model.
    
    Returns:
        Dictionary with best model and all test results
    """
    logger.info(f"  🔬 Testing 7 models for: {case_name}")
    logger.info(f"     • Observations: {len(spend)}")
    
    if len(spend) < min_n:
        logger.warning(f"     ⚠️  Insufficient data (n={len(spend)} < {min_n})")
        return {'best_model': None, 'all_models': [], 'reason': 'Insufficient data'}
    
    # Time-based train/test split when dates available and n>=10
    spend_fit, revenue_fit = spend, revenue
    spend_test, revenue_test = None, None
    if dates is not None and len(dates) == len(spend) and len(spend) >= 10:
        idx = np.argsort(dates)
        spend, revenue = spend[idx], revenue[idx]
        dates = dates[idx]
        n_test = max(2, int(len(spend) * 0.2))
        n_train = len(spend) - n_test
        spend_fit, revenue_fit = spend[:n_train], revenue[:n_train]
        spend_test, revenue_test = spend[n_train:], revenue[n_train:]
        logger.info(f"     • Time-based holdout: train n={n_train}, test n={n_test}")
    
    # Test all 7 models (fit on spend_fit, revenue_fit)
    models_to_test = [
        ('linear', fit_linear_model),
        ('quadratic', fit_quadratic_model),
        ('logarithmic', fit_logarithmic_model),
        ('power_law', fit_power_law_model),
        ('exponential_decay', fit_exponential_decay_model),
        ('hill_function', fit_hill_function_model),
        ('sigmoid', fit_sigmoid_model),
    ]
    
    all_results = []
    valid_models = []
    
    for model_name, fit_func in models_to_test:
        try:
            result = fit_func(spend_fit, revenue_fit)
            if result.get('success'):
                is_valid, reason = validate_model_quality(result, spend_fit, revenue_fit, min_r2, min_n)
                result['is_valid'] = is_valid
                result['validation_reason'] = reason
                
                all_results.append(result)
                
                if is_valid:
                    valid_models.append(result)
                    logger.info(f"     ✅ {model_name}: R²={result['r2']:.4f}, AIC={result['aic']:.2f} - VALID")
                else:
                    logger.info(f"     ❌ {model_name}: R²={result['r2']:.4f} - REJECTED: {reason}")
            else:
                logger.info(f"     ❌ {model_name}: FAILED - {result.get('error', 'Unknown error')}")
        except Exception as e:
            logger.warning(f"     ⚠️  {model_name}: Exception - {e}")
    
    # Select best model (lowest AIC from valid models)
    if not valid_models:
        logger.warning(f"     ⚠️  No valid models found for {case_name}")
        return {'best_model': None, 'all_models': all_results, 'reason': 'No valid models'}
    
    best_model = min(valid_models, key=lambda m: m.get('aic', float('inf')))
    logger.info(f"     ✅ SELECTED: {best_model['model_type']} (AIC={best_model['aic']:.2f}, R²={best_model['r2']:.4f})")
    
    # Holdout R² and MAE (when test set exists)
    if spend_test is not None and revenue_test is not None:
        pred = best_model['predict_func'](spend_test)
        pred = np.asarray(pred, dtype=float)
        ss_res = np.sum((revenue_test - pred) ** 2)
        ss_tot = np.sum((revenue_test - np.mean(revenue_test)) ** 2)
        best_model['holdout_r2'] = float(1 - ss_res / ss_tot) if ss_tot > 0 else None
        best_model['holdout_mae'] = float(np.mean(np.abs(revenue_test - pred)))
        if best_model.get('holdout_r2') is not None:
            logger.info(f"     • Holdout R²={best_model['holdout_r2']:.4f}, Holdout MAE={best_model['holdout_mae']:.2f}")
    
    # Residual checks on fit data (train if holdout, else full)
    pred_fit = best_model['predict_func'](spend_fit)
    pred_fit = np.asarray(pred_fit, dtype=float)
    resid = revenue_fit - pred_fit
    best_model['residual_mean'] = float(np.mean(resid))
    best_model['residual_std'] = float(np.std(resid)) if len(resid) > 1 else 0.0
    if SCIPY_AVAILABLE and hasattr(stats, 'skew') and len(resid) >= 3:
        best_model['residual_skew'] = float(stats.skew(resid))
    else:
        best_model['residual_skew'] = np.nan
    if SCIPY_AVAILABLE and hasattr(stats, 'shapiro') and 3 <= len(resid) <= 5000:
        try:
            _, p = stats.shapiro(resid)
            best_model['normality_p'] = float(p)
            best_model['normality_reject'] = bool(p < 0.05)
        except Exception:
            best_model['normality_p'] = None
            best_model['normality_reject'] = None
    else:
        best_model['normality_p'] = None
        best_model['normality_reject'] = None
    
    return {
        'best_model': best_model,
        'all_models': all_results,
        'valid_models': valid_models,
        'reason': 'Success'
    }


def perform_eda_analysis(
    data: pd.DataFrame,
    client_label: str = "Unknown"
) -> Dict[str, Any]:
    """
    Perform Exploratory Data Analysis (EDA) on spend-revenue relationships.
    
    Returns:
        Dictionary with EDA results and recommendations
    """
    logger.info("  " + "="*80)
    logger.info(f"  📊 EXPLORATORY DATA ANALYSIS (EDA): {client_label}")
    logger.info("  " + "="*80)
    
    if data.empty:
        return {}
    
    # Find entity column (Entity for product-level, else Brand)
    entity_col = None
    if 'Entity' in data.columns:
        entity_col = 'Entity'
    else:
        for col in data.columns:
            if col.lower() == 'brand':
                entity_col = col
                break
    
    results = {
        'total_observations': len(data),
        'brands': data[entity_col].nunique() if entity_col else 0,
        'date_range': None,
        'n_periods': None,
        'seasonality_note': None,
        'spend_revenue_stats': {},
        'sample_sizes': {},
        'relationship_patterns': {},
        'model_recommendations': []
    }
    
    # Date and seasonality (for reliability-improvement notes)
    if 'Date' in data.columns:
        d = pd.to_datetime(data['Date'], errors='coerce').dropna()
        if len(d) > 0:
            results['date_range'] = (d.min(), d.max())
            results['n_periods'] = int(d.nunique())
            results['seasonality_note'] = 'Date available; consider adding seasonal terms (month, Fourier) or deseasonalization to spend-revenue models.'
            logger.info(f"  📅 Date range: {d.min().date()} to {d.max().date()} ({results['n_periods']} unique periods)")
    
    # Find spend and revenue columns (check exact names first, then patterns)
    spend_col = None
    revenue_col = None
    
    # Check for exact column names first
    exact_spend_cols = ['Cost (USD)', 'cost (usd)', 'Spend', 'spend']
    exact_revenue_cols = ['Conversion Value (USD)', 'conversion value (usd)', 'GA4 Revenue', 'ga4 revenue', 'Revenue', 'revenue']
    
    for col in data.columns:
        if col in exact_spend_cols or 'Cost (USD)' in col:
            spend_col = col
            break
        if 'cost' in col.lower() or ('spend' in col.lower() and 'cost' not in col.lower()):
            if spend_col is None:
                spend_col = col
    
    for col in data.columns:
        if col in exact_revenue_cols or 'Conversion Value (USD)' in col or 'GA4 Revenue' in col:
            revenue_col = col
            break
        if 'revenue' in col.lower() or 'conversion.value' in col.lower() or 'conversion value' in col.lower():
            if revenue_col is None:
                revenue_col = col
    
    if not spend_col or not revenue_col:
        logger.warning(f"  ⚠️  Could not find spend/revenue columns")
        logger.warning(f"     Available columns: {list(data.columns)[:20]}...")
        logger.warning(f"     Looking for spend column matching: {exact_spend_cols}")
        logger.warning(f"     Looking for revenue column matching: {exact_revenue_cols}")
        return results
    
    logger.info(f"  ✅ Found spend column: '{spend_col}'")
    logger.info(f"  ✅ Found revenue column: '{revenue_col}'")
    
    # Filter to valid data
    data_clean = data[[spend_col, revenue_col]].copy()
    data_clean.columns = ['Spend', 'Revenue']
    data_clean = data_clean[(data_clean['Spend'] > 0) & (data_clean['Revenue'] > 0)].copy()
    
    if data_clean.empty:
        logger.warning("  ⚠️  No valid spend/revenue data")
        return results
    
    # Basic statistics
    results['spend_revenue_stats'] = {
        'spend_mean': data_clean['Spend'].mean(),
        'spend_median': data_clean['Spend'].median(),
        'revenue_mean': data_clean['Revenue'].mean(),
        'revenue_median': data_clean['Revenue'].median(),
    }
    
    # Correlation
    if len(data_clean) > 1:
        correlation = data_clean['Spend'].corr(data_clean['Revenue'])
        results['relationship_patterns'] = {
            'correlation': correlation,
            'correlation_squared': correlation ** 2
        }
        logger.info(f"  📊 Spend-Revenue Correlation: r={correlation:.4f}, r²={correlation**2:.4f}")
    
    # Sample size analysis (and observations_per_brand: valid spend/revenue counts, same definition as modeling)
    if entity_col:
        entity_counts = data.groupby(entity_col).size()
        n_lt_8 = (entity_counts < 8).sum()
        lt8 = entity_counts[entity_counts < 8]
        results['sample_sizes'] = {
            'min': entity_counts.min(),
            'max': entity_counts.max(),
            'median': entity_counts.median(),
            'mean': entity_counts.mean(),
            'brands_with_n_ge_8': (entity_counts >= 8).sum(),
            'brands_with_n_lt_8': int(n_lt_8),
            'brands_with_n_lt_8_list': lt8.index.tolist()[:100],
            'brands_with_n_lt_8_detail': [(str(b), int(n)) for b, n in lt8.items()][:50],
        }
        logger.info(f"  📊 Entities with n≥8: {results['sample_sizes']['brands_with_n_ge_8']}")
        if n_lt_8 > 0:
            logger.info(f"  📊 Entities with n<8 (excluded from model testing): {n_lt_8}")
            for b, n in list(lt8.items())[:10]:
                logger.info(f"     • {b} (n={n})")
        # observations_per_brand: valid counts per entity (product or brand) — keys match comparison_df lookup
        try:
            data_valid = data.loc[data_clean.index]
            results['observations_per_brand'] = {str(k).strip(): int(v) for k, v in data_valid.groupby(entity_col).size().items()}
        except Exception:
            results['observations_per_brand'] = {}
    
    return results


def calculate_model_reliability_score(
    r2: float,
    p_value: Optional[float],
    n: int,
    adj_r2: Optional[float] = None
) -> Tuple[int, str]:
    """
    Calculate reliability score (0-100) and category.
    Uses adj_r2 when provided and lower than r2 to avoid rewarding overfitting.
    
    Returns:
        Tuple of (score, category)
    """
    score = 0
    r2_use = r2
    if adj_r2 is not None and not (isinstance(adj_r2, float) and np.isnan(adj_r2)):
        r2_use = min(r2, adj_r2)
    
    # R² score (0-50 points)
    if r2_use >= 0.80:
        score += 50
    elif r2_use >= 0.50:
        score += 40
    elif r2_use >= 0.30:
        score += 30
    elif r2_use >= 0.15:
        score += 10
    
    # Statistical significance (0-30 points)
    if p_value is not None:
        if p_value < 0.001:
            score += 30
        elif p_value < 0.01:
            score += 25
        elif p_value < 0.05:
            score += 20
        elif p_value < 0.10:
            score += 10
    
    # Sample size (0-20 points)
    if n >= 20:
        score += 20
    elif n >= 15:
        score += 15
    elif n >= 10:
        score += 12
    elif n >= 8:
        score += 8
    
    # Overfitting risk: soft penalty when high R² with small n (n<12 and R²>0.90); use raw r2
    if n < 12 and r2 > 0.90:
        score = max(0, score - 5)
    
    # Categorize (use "Low" to match RELIABILITY DISTRIBUTION / 0–39 points)
    if score >= 60:
        category = "Reliable"
    elif score >= 40:
        category = "Moderate"
    else:
        category = "Low"
    
    return score, category


def analyze_historical_data_for_cos_improvement(
    historical_data: pd.DataFrame,
    client_label: str = "Unknown",
    business_metrics: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Main statistical analysis function that tests models, performs EDA, and calculates opportunities.
    
    This is a comprehensive function that orchestrates all statistical analysis.
    """
    logger.info("  " + "="*80)
    logger.info(f"  📊 STATISTICAL ANALYSIS FOR COS IMPROVEMENT: {client_label}")
    logger.info("  " + "="*80)
    
    if historical_data.empty:
        logger.warning("  ⚠️  Historical data is empty")
        return {}
    
    # Perform EDA
    eda_results = perform_eda_analysis(historical_data, client_label)
    
    # Find spend and revenue columns (check exact names first, then patterns)
    spend_col = None
    revenue_col = None
    
    # Check for exact column names first
    for col in historical_data.columns:
        if col == 'Cost (USD)' or 'Cost (USD)' in col:
            spend_col = col
            break
        if ('cost' in col.lower() or 'spend' in col.lower()) and spend_col is None:
            spend_col = col
    
    for col in historical_data.columns:
        if col == 'Conversion Value (USD)' or 'Conversion Value (USD)' in col or 'GA4 Revenue' in col:
            revenue_col = col
            break
        if ('revenue' in col.lower() or 'conversion.value' in col.lower() or 'conversion value' in col.lower()) and revenue_col is None:
            revenue_col = col
    
    if not spend_col or not revenue_col:
        logger.error(f"  ❌ Could not find spend/revenue columns")
        logger.error(f"     Available columns: {list(historical_data.columns)}")
        logger.error(f"     Looking for: 'Cost (USD)' or similar for spend")
        logger.error(f"     Looking for: 'Conversion Value (USD)' or 'GA4 Revenue' for revenue")
        return {}
    
    logger.info(f"  ✅ Using spend column: '{spend_col}'")
    logger.info(f"  ✅ Using revenue column: '{revenue_col}'")
    
    # Test models per entity (product or brand)
    brand_models = {}
    
    # Use Entity column (product or brand) from prepared data
    entity_col = 'Entity' if 'Entity' in historical_data.columns else None
    if not entity_col:
        for col in ['Brand', 'brand']:
            if col in historical_data.columns:
                entity_col = col
                break
    
    if entity_col:
        entity_label = 'product' if entity_col == 'Entity' and any(c in historical_data.columns for c in ['Normalized_Product_Name', 'Product Name', 'Product Title']) else 'brand'
        logger.info(f"  📊 Testing models per {entity_label} (need ≥8 observations; products with <8 fall back to brand-level)...")
        use_deseason = 'revenue_deseason' in historical_data.columns and 'spend_deseason' in historical_data.columns
        
        # Precompute brand-level data for product fallback (when product has <8 obs)
        brand_level_data = None
        brand_col = next((c for c in ['Brand', 'brand'] if c in historical_data.columns), None)
        if entity_label == 'product' and brand_col:
            brand_agg = historical_data.groupby([brand_col, 'Date'], as_index=False).agg({
                spend_col: 'sum', revenue_col: 'sum'
            })
            if use_deseason:
                brand_agg['month'] = pd.to_datetime(brand_agg['Date'], errors='coerce').dt.month
                monthly_rev = brand_agg.groupby('month')[revenue_col].transform('mean')
                global_rev = brand_agg[revenue_col].mean()
                brand_agg['revenue_deseason'] = brand_agg[revenue_col] - (monthly_rev - global_rev)
                monthly_spend = brand_agg.groupby('month')[spend_col].transform('mean')
                global_spend = brand_agg[spend_col].mean()
                brand_agg['spend_deseason'] = brand_agg[spend_col] - (monthly_spend - global_spend)
            brand_level_data = brand_agg
        
        for entity in historical_data[entity_col].unique():
            entity_str = str(entity).strip()
            if not entity_str:
                continue
            entity_data = historical_data[historical_data[entity_col] == entity]
            # Use deseasonalized series when all values are positive; otherwise raw
            if use_deseason:
                ds_rev = pd.to_numeric(entity_data['revenue_deseason'], errors='coerce').values
                ds_sp = pd.to_numeric(entity_data['spend_deseason'], errors='coerce').values
                if np.nanmin(ds_rev) > 0 and np.nanmin(ds_sp) > 0:
                    entity_spend = ds_sp
                    entity_revenue = ds_rev
                else:
                    entity_spend = pd.to_numeric(entity_data[spend_col], errors='coerce').values
                    entity_revenue = pd.to_numeric(entity_data[revenue_col], errors='coerce').values
            else:
                entity_spend = pd.to_numeric(entity_data[spend_col], errors='coerce').values
                entity_revenue = pd.to_numeric(entity_data[revenue_col], errors='coerce').values
            entity_dates = entity_data['Date'].values if 'Date' in entity_data.columns else None
            
            valid_mask = (entity_spend > 0) & (entity_revenue > 0) & np.isfinite(entity_spend) & np.isfinite(entity_revenue)
            n_valid = valid_mask.sum()
            
            if n_valid >= 8:
                spend_v = entity_spend[valid_mask]
                revenue_v = entity_revenue[valid_mask]
                dates_v = entity_dates[valid_mask] if entity_dates is not None else None
                model_results = test_all_models_for_case(
                    spend_v, revenue_v, case_name=entity_str, min_n=8, dates=dates_v
                )
                if model_results.get('best_model'):
                    model_results['sample_size'] = n_valid
                    brand_models[entity_str] = model_results
            elif entity_label == 'product' and brand_level_data is not None and brand_col and len(entity_data) > 0:
                # Fallback: use brand-level data for this product
                product_brand = entity_data[brand_col].iloc[0]
                if pd.notna(product_brand) and str(product_brand).strip() and str(product_brand) != UNMATCHED_BRAND_LABEL:
                    brand_data = brand_level_data[brand_level_data[brand_col] == product_brand]
                    if use_deseason and 'revenue_deseason' in brand_data.columns:
                        b_spend = pd.to_numeric(brand_data['spend_deseason'], errors='coerce').values
                        b_rev = pd.to_numeric(brand_data['revenue_deseason'], errors='coerce').values
                    else:
                        b_spend = pd.to_numeric(brand_data[spend_col], errors='coerce').values
                        b_rev = pd.to_numeric(brand_data[revenue_col], errors='coerce').values
                    b_dates = brand_data['Date'].values if 'Date' in brand_data.columns else None
                    b_valid = (b_spend > 0) & (b_rev > 0) & np.isfinite(b_spend) & np.isfinite(b_rev)
                    if b_valid.sum() >= 8:
                        model_results = test_all_models_for_case(
                            b_spend[b_valid], b_rev[b_valid], case_name=f"{entity_str} (brand fallback)",
                            min_n=8, dates=b_dates[b_valid] if b_dates is not None else None
                        )
                        if model_results.get('best_model'):
                            model_results['sample_size'] = int(b_valid.sum())
                            model_results['fallback_to_brand'] = True
                            brand_models[entity_str] = model_results
                            logger.debug(f"     • {entity_str}: {n_valid} obs → using brand '{product_brand}' ({b_valid.sum()} obs)")
                    else:
                        logger.debug(f"     • {entity_str}: {n_valid} valid obs, brand '{product_brand}' also has <8 - skipping")
                else:
                    logger.debug(f"     • {entity_str}: {n_valid} valid observations (need ≥8) - no brand for fallback, skipping")
            else:
                logger.debug(f"     • {entity_str}: {n_valid} valid observations (need ≥8) - skipping")
    else:
        logger.warning("  ⚠️  Entity/Brand column not found - cannot test models")
    
    logger.info(f"  ✅ Tested models for {len(brand_models)} entities (products/brands)")
    
    # Brand-level ML models (aggregate by Brand+Date, fit per brand)
    brand_level_models = {}
    if brand_col and entity_label == 'product' and brand_level_data is not None:
        for brand in brand_level_data[brand_col].unique():
            brand_str = str(brand).strip()
            if not brand_str:
                continue
            b_data = brand_level_data[brand_level_data[brand_col] == brand]
            if use_deseason and 'revenue_deseason' in b_data.columns:
                b_spend = pd.to_numeric(b_data['spend_deseason'], errors='coerce').values
                b_rev = pd.to_numeric(b_data['revenue_deseason'], errors='coerce').values
            else:
                b_spend = pd.to_numeric(b_data[spend_col], errors='coerce').values
                b_rev = pd.to_numeric(b_data[revenue_col], errors='coerce').values
            b_valid = (b_spend > 0) & (b_rev > 0) & np.isfinite(b_spend) & np.isfinite(b_rev)
            if b_valid.sum() >= 8:
                b_dates = b_data['Date'].values if 'Date' in b_data.columns else None
                model_results = test_all_models_for_case(
                    b_spend[b_valid], b_rev[b_valid], case_name=brand_str, min_n=8,
                    dates=b_dates[b_valid] if b_dates is not None else None
                )
                if model_results.get('best_model'):
                    brand_level_models[brand_str] = model_results
        logger.info(f"  ✅ Brand-level ML models: {len(brand_level_models)} brands")
    
    # Global ML model (aggregate by Date only)
    ml_global_cos, ml_global_rel = 0.0, 0.0
    global_agg = historical_data.groupby('Date', as_index=False).agg({spend_col: 'sum', revenue_col: 'sum'})
    g_spend = pd.to_numeric(global_agg[spend_col], errors='coerce').values
    g_rev = pd.to_numeric(global_agg[revenue_col], errors='coerce').values
    g_valid = (g_spend > 0) & (g_rev > 0) & np.isfinite(g_spend) & np.isfinite(g_rev)
    if g_valid.sum() >= 8:
        g_dates = global_agg['Date'].values if 'Date' in global_agg.columns else None
        global_res = test_all_models_for_case(
            g_spend[g_valid], g_rev[g_valid], case_name="global", min_n=8,
            dates=g_dates[g_valid] if g_dates is not None else None
        )
        if global_res.get('best_model'):
            tot_spend, tot_rev = float(g_spend[g_valid].sum()), float(g_rev[g_valid].sum())
            te_frac = _compute_total_expenses_frac(None, business_metrics or {}) if business_metrics else 0.0
            ml_global_cos, ml_global_rel, _ = calculate_ml_optimized_cos_target(
                global_res, tot_spend / max(1, g_valid.sum()), tot_rev / max(1, g_valid.sum()), 0.0, total_expenses_frac=te_frac
            )
            logger.info(f"  ✅ Global ML: COS={ml_global_cos:.2f}%, Rel={ml_global_rel*100:.1f}")
    
    return {
        'eda_results': eda_results,
        'brand_models': brand_models,
        'brand_level_models': brand_level_models,
        'ml_global_cos': ml_global_cos,
        'ml_global_rel': ml_global_rel,
        'client_label': client_label
    }

# ============================================================================
# COS CALCULATION FUNCTIONS
# ============================================================================

def estimate_shipping_cost_pct(aov: float) -> float:
    """Estimate shipping cost percentage based on AOV."""
    if aov < 50:
        return 17.5
    elif aov < 200:
        return 12.5
    elif aov < 500:
        return 7.5
    else:
        return 5.0


def calculate_margin_based_ltv_multiplier(margin_pct: float) -> float:
    """Calculate LTV multiplier based on margin percentage."""
    if margin_pct >= 40:
        return 1.5
    elif margin_pct >= 30:
        return 1.4
    elif margin_pct >= 25:
        return 1.3
    elif margin_pct >= 20:
        return 1.25
    else:
        return 1.2


def calculate_ml_optimized_cos_target(
    brand_model: Dict[str, Any],
    current_spend: float,
    current_revenue: float,
    margin_pct: float,
    total_expenses_frac: float = 0.0
) -> Tuple[float, float, str]:
    """
    Calculate ML-optimized COS target using brand-specific statistical model.
    
    Uses the best-fit model to find optimal spend that maximizes profit.
    Profit = Revenue * (1 - total_expenses) - Spend when total_expenses_frac > 0;
    otherwise Profit = Revenue - Spend (legacy).
    
    Args:
        brand_model: Model results from test_all_models_for_case (contains best_model)
        current_spend: Current average daily spend for this brand
        current_revenue: Current average daily revenue for this brand
        margin_pct: Net margin percentage (legacy, unused when total_expenses_frac provided)
        total_expenses_frac: Total expenses as fraction 0-1 (COGS+shipping+processing+other). When >0, profit optimization uses it.
    
    Returns:
        Tuple of (ml_cos, confidence_r2, method_name)
        - ml_cos: ML-optimized COS percentage (0-100)
        - confidence_r2: Model R² (0-1) as confidence score
        - method_name: Model type used (e.g., "power_law", "quadratic")
    """
    if not brand_model.get('best_model'):
        return 0.0, 0.0, "No Model"
    
    best = brand_model['best_model']
    model_type = best.get('model_type', 'unknown')
    r2 = best.get('r2', 0.0)
    predict_func = best.get('predict_func')
    
    if not predict_func or r2 < 0.15:
        return 0.0, r2, model_type
    
    try:
        # Find optimal spend that maximizes profit = Revenue - Spend
        # We'll search in a range around current spend
        if current_spend > 0:
            search_range = np.linspace(current_spend * 0.1, current_spend * 3.0, 100)
        else:
            # If no current spend, use a reasonable range based on revenue
            if current_revenue > 0:
                search_range = np.linspace(current_revenue * 0.01, current_revenue * 0.5, 100)
            else:
                return 0.0, r2, model_type
        
        # Calculate profit for each spend level
        profits = []
        for spend_val in search_range:
            try:
                # Handle both scalar and array inputs
                if hasattr(predict_func, '__call__'):
                    predicted_revenue = predict_func(spend_val)
                    # Handle numpy arrays
                    if isinstance(predicted_revenue, np.ndarray):
                        predicted_revenue = float(predicted_revenue[0]) if len(predicted_revenue) > 0 else 0
                    else:
                        predicted_revenue = float(predicted_revenue)
                else:
                    continue
                
                if predicted_revenue > 0 and not np.isnan(predicted_revenue) and np.isfinite(predicted_revenue):
                    # Profit = Revenue*(1 - total_expenses) - Spend when expenses given; else Revenue - Spend
                    if total_expenses_frac > 0:
                        profit = predicted_revenue * (1.0 - total_expenses_frac) - spend_val
                    else:
                        profit = predicted_revenue - spend_val
                    if not np.isnan(profit) and np.isfinite(profit):
                        profits.append((spend_val, predicted_revenue, profit))
            except Exception as e:
                logger.debug(f"     • Error predicting revenue for spend={spend_val}: {e}")
                continue
        
        if not profits:
            return 0.0, r2, model_type
        
        # Find optimal spend (maximizes profit)
        optimal_spend, optimal_revenue, _ = max(profits, key=lambda x: x[2])
        
        if optimal_revenue > 0:
            ml_cos = (optimal_spend / optimal_revenue) * 100
            # Cap at reasonable limits
            ml_cos = max(0.0, min(100.0, ml_cos))
            return ml_cos, r2, model_type
        else:
            return 0.0, r2, model_type
            
    except Exception as e:
        logger.warning(f"  ⚠️  Error calculating ML-optimized COS: {e}")
        return 0.0, r2, model_type


def compute_mathematical_reliability(has_margin: bool, using_cogs_override: bool) -> float:
    """
    Compute Mathematical method reliability (0–100) from input quality.
    Mathematical COS is not from a fitted model; reliability reflects how
    well the formula’s inputs (margin or COGS) are known for this brand.
    
    - Margin from data: 85 (Reliable; margin can reflect mix/vintage)
    - COGS override when margin missing: 70 (Structured input, not brand-specific)
    - Fallback 50% COGS: 55 (Moderate; no brand-level cost info)
    
    Returns:
        Reliability score 0–100, aligned with Reliability (60–100)=Reliable, 40–59=Moderate.
    """
    if has_margin:
        return 85.0
    if using_cogs_override:
        return 70.0
    return 55.0


def calculate_hybrid_math_multi_cos_target(
    mathematical_cos: float,
    multi_cos: float,
    multi_confidence: float,
    math_reliability: float = 85.0,
) -> float:
    """
    Calculate hybrid COS by blending Mathematical and Multivariate methods.
    Hybrid = (Math × Math_Weight) + (Multi × Multi_Weight)
    Weights based on math_reliability (0-100) and multi_confidence (0-1).
    """
    math_w = math_reliability / 100.0 if math_reliability else 0.85
    multi_w = max(0, min(1, multi_confidence))
    total = math_w + multi_w
    if total <= 0:
        return mathematical_cos
    hybrid = (mathematical_cos * math_w + multi_cos * multi_w) / total
    return max(0.0, min(100.0, hybrid))


def calculate_hybrid_cos_target(
    mathematical_cos: float,
    ml_cos: float,
    ml_confidence: float,
    holdout_r2: Optional[float] = None,
    math_reliability: Optional[float] = None,
    residual_caution: bool = False
) -> float:
    """
    Calculate hybrid COS by combining Mathematical and ML-Optimized methods.
    
    Formula: Hybrid = (Mathematical × Math_Weight) + (ML × ML_Weight)
    Where weights are based on confidence scores.
    - Hld.R² < 0: blend more toward Mathematical (factor 0.5; 0.25 if Hld.R² < -1).
    - residual_caution (|Resid_skew|>2 or Norm_reject): extra factor 0.6 on ML confidence.
    When math_reliability is provided, Mathematical weight uses it (0–100 scale); else 100%.
    
    Args:
        mathematical_cos: Mathematical COS percentage
        ml_cos: ML-optimized COS percentage
        ml_confidence: ML model R² (0-1) as confidence
        holdout_r2: Optional holdout R²; if < 0, ml_confidence is reduced before weighting.
        math_reliability: Optional Mathematical reliability 0–100; if None, 100 is used.
        residual_caution: If True (|Resid_skew|>2 or Norm_reject), reduce ML weight further.
    
    Returns:
        Hybrid COS percentage
    """
    math_confidence = (math_reliability / 100.0) if math_reliability is not None else 1.0
    # Low holdout (negative holdout R²): blend more toward Mathematical
    if holdout_r2 is not None and holdout_r2 < 0:
        ml_confidence = ml_confidence * (0.25 if holdout_r2 < -1 else 0.5)
    # Residual caution (high |Resid_skew| or Norm_reject): prefer Math / conservative Hybrid
    if residual_caution:
        ml_confidence = ml_confidence * 0.6
    
    # Calculate weights based on confidence
    total_confidence = math_confidence + ml_confidence
    if total_confidence == 0:
        return mathematical_cos
    
    math_weight = math_confidence / total_confidence
    ml_weight = ml_confidence / total_confidence
    
    # Weighted average
    hybrid_cos = (mathematical_cos * math_weight) + (ml_cos * ml_weight)
    
    return max(0.0, min(100.0, hybrid_cos))


def select_best_cos_method_math_multi_hybrid(
    mathematical_cos: float,
    multivariate_cos: Optional[float] = None,
    multivariate_confidence: float = 0.0,
    multivariate_overfitting: bool = False,
    has_margin: bool = True,
    using_cogs_override: bool = False,
) -> Tuple[float, str, float]:
    """
    Rule-based selection among Mathematical, Multivariate, and Hybrid (Math+Multi).
    Uses rules (not direct reliability comparison) since Math and Multi metrics differ.

    Rules:
    - Multi overfitting → prefer Math or Hybrid
    - Multi holdout R² < 0.30 → prefer Math
    - No margin/COGS → prefer Multi when reliable (≥0.30, not overfitting)
    - When uncertain → prefer Hybrid (conservative blend)
    """
    math_rel = compute_mathematical_reliability(has_margin, using_cogs_override)
    has_multi = multivariate_cos is not None and multivariate_confidence >= 0.30 and not multivariate_overfitting
    hybrid_cos = calculate_hybrid_math_multi_cos_target(
        mathematical_cos,
        multivariate_cos if multivariate_cos is not None else mathematical_cos,
        multivariate_confidence,
        math_rel,
    )

    if multivariate_overfitting:
        return mathematical_cos, "Mathematical", math_rel
    if multivariate_confidence < 0.30 and multivariate_cos is not None:
        return mathematical_cos, "Mathematical", math_rel
    if not has_margin and not using_cogs_override and has_multi:
        return multivariate_cos, "Multivariate", multivariate_confidence * 100
    if has_multi and multivariate_confidence >= 0.50:
        return multivariate_cos, "Multivariate", multivariate_confidence * 100
    if has_multi:
        return hybrid_cos, "Hybrid (Math + Multi)", (math_rel + multivariate_confidence * 100) / 2
    return mathematical_cos, "Mathematical", math_rel


def calculate_ideal_cos_target(
    margin_pct: float,
    aov: Optional[float] = None,
    shipping_pct: Optional[float] = None,
    processing_pct: float = 2.9,
    other_fees_pct: float = 0.0,
    desired_profit_pct: float = 0.0,
    use_dynamic_shipping: bool = True,
    use_margin_based_ltv: bool = True,
    cogs_pct_override: Optional[float] = None,
    optimize_for_lifetime: bool = False,
    ltv: Optional[float] = None,
) -> float:
    """
    Calculate ideal COS target using StatBid COS Calculator formula.
    Uses the 6 business metrics (COGS, shipping, processing, other; AOV for dynamic shipping; LTV for Lifetime).
    - Initial (optimize_for_lifetime=False): Target Marginal COS = (1 - total_expenses) * 100
    - Lifetime (optimize_for_lifetime=True): Target Paid COS = ((1 - total_expenses) * revenue_basis) / 2 * 100
    
    Args:
        margin_pct: Net margin percentage (ignored for COGS when cogs_pct_override is set)
        aov: Average Order Value (for dynamic shipping or LTV/AOV when Lifetime)
        shipping_pct: Shipping cost percentage (if not using dynamic)
        processing_pct: Processing fees percentage
        other_fees_pct: Other fees percentage
        desired_profit_pct: Desired profit percentage (included in total_expenses; Target COS = margin − ops − profit)
        use_dynamic_shipping: Whether to estimate shipping from AOV
        use_margin_based_ltv: Whether to calculate LTV from margin when Lifetime and LTV/AOV not provided
        cogs_pct_override: If set, use instead of (100-margin_pct)/100 (e.g. when margin is missing)
        optimize_for_lifetime: If False use Marginal COS (Initial); if True use Paid COS (Lifetime)
        ltv: Average Lifetime Revenue (for revenue_basis = LTV/AOV when optimize_for_lifetime)
    
    Returns:
        Ideal COS target as percentage
    """
    # COGS: override from business metrics or derive from margin
    if cogs_pct_override is not None:
        cogs_pct = float(cogs_pct_override)
    elif margin_pct is not None and not pd.isna(margin_pct):
        cogs_pct = (100 - float(margin_pct)) / 100
    else:
        cogs_pct = 0.5  # fallback
    
    # Determine shipping
    if use_dynamic_shipping and aov is not None:
        shipping_pct_used = estimate_shipping_cost_pct(float(aov))
    elif shipping_pct is not None:
        shipping_pct_used = float(shipping_pct)
    else:
        shipping_pct_used = 12.0  # Default
    
    # Total expenses (COGS + shipping + processing + other + desired profit)
    total_expenses = cogs_pct + (shipping_pct_used / 100) + (processing_pct / 100) + (other_fees_pct / 100) + (desired_profit_pct / 100)
    
    # Revenue basis: LTV skipped; use margin-based multiplier or 1.25 (never LTV/AOV).
    if use_margin_based_ltv and margin_pct is not None and not pd.isna(margin_pct):
        revenue_basis = calculate_margin_based_ltv_multiplier(float(margin_pct))
    else:
        revenue_basis = 1.25  # Default
    
    # Initial (Marginal COS): full available margin; Lifetime (Paid COS): half * revenue_basis
    if optimize_for_lifetime:
        ideal_cos = ((1 - total_expenses) * revenue_basis) / 2 * 100
    else:
        ideal_cos = (1 - total_expenses) * 100
    
    # Cap at 0% minimum (cannot be negative)
    ideal_cos = max(0.0, ideal_cos)
    
    return ideal_cos


def _get_revenue_from_row(row: Optional[Union[pd.Series, Dict[str, Any]]]) -> float:
    """Get revenue from row (Revenue (USD), Conversion Value (USD), or GA4 Revenue). Returns 0 if missing.
    Row may be a Series or a dict (e.g. {'Margin_Pct': ...} from compute_multivariate_cos_per_entity)."""
    if row is None:
        return 0.0
    keys = row.index if hasattr(row, 'index') else (row.keys() if isinstance(row, dict) else ())
    for col in ['Revenue (USD)', 'Conversion Value (USD)', 'GA4 Revenue']:
        if col in keys:
            v = pd.to_numeric(row.get(col), errors='coerce')
            if v is not None and not pd.isna(v) and float(v) > 0:
                return float(v)
    return 0.0


def _compute_total_expenses_frac(row: Optional[pd.Series], bm: Dict[str, Any]) -> float:
    """Compute total expenses as fraction (0-1) from row margin and business_metrics. Used for profit optimization and capping.
    Includes COGS, shipping, processing, other, and desired_profit_pct (profit-goal Target COS).
    When row has Cost_Product (dollar COGS from rawdata) and revenue > 0, COGS% = Cost_Product / revenue (per-product).
    Else when row has Margin_Pct, COGS% = (100 - Margin_Pct)/100. Else uses default COGS from bm."""
    cogs_pct = None
    if row is not None:
        cost_product = pd.to_numeric(row.get('Cost_Product'), errors='coerce')
        rev = _get_revenue_from_row(row)
        if cost_product is not None and not pd.isna(cost_product) and cost_product >= 0 and rev > 0:
            cogs_pct = min(1.0, max(0.0, float(cost_product) / rev))
    if cogs_pct is None and row is not None and row.get('Margin_Pct') is not None and pd.notna(row.get('Margin_Pct')):
        cogs_pct = (100 - float(row.get('Margin_Pct'))) / 100
    if cogs_pct is None:
        cogs_pct = float(bm.get('cogs_pct', 50) or 50) / 100
    sh = float(bm.get('shipping_pct', 12) or 12) / 100
    proc = float(bm.get('processing_pct', 2.9) or 2.9) / 100
    oth = float(bm.get('other_pct', 0) or 0) / 100
    desired_profit = float(bm.get('desired_profit_pct', 0) or 0) / 100
    return min(1.0, max(0.0, cogs_pct + sh + proc + oth + desired_profit))


def _get_math_max_cap(row: Optional[pd.Series], bm: Dict[str, Any]) -> float:
    """Return mathematical max COS (1 - total_expenses)*100 for capping ML/Multi targets. Row can be None for default."""
    te = _compute_total_expenses_frac(row, bm)
    return max(0.0, (1.0 - te) * 100)


def _ideal_cos_for_row(row: pd.Series, bm: Dict[str, Any]) -> float:
    """Helper to call calculate_ideal_cos_target with business_metrics and row.
    When row has Cost_Product (dollar COGS from rawdata) and revenue > 0, uses COGS% = Cost_Product/revenue (per-product)."""
    cogs_pct_override = None
    cost_product = pd.to_numeric(row.get('Cost_Product'), errors='coerce')
    rev = _get_revenue_from_row(row)
    if cost_product is not None and not pd.isna(cost_product) and cost_product >= 0 and rev > 0:
        cogs_pct_override = min(1.0, max(0.0, float(cost_product) / rev))
    if cogs_pct_override is None and pd.isna(row.get('Margin_Pct')) and bm.get('cogs_pct') is not None:
        cogs_pct_override = bm['cogs_pct'] / 100
    margin_pct = (100 - bm['cogs_pct']) if (pd.isna(row.get('Margin_Pct')) and bm.get('cogs_pct') is not None) else row.get('Margin_Pct', 0)
    return calculate_ideal_cos_target(
        margin_pct=margin_pct,
        aov=bm.get('aov'),
        shipping_pct=bm.get('shipping_pct'),
        processing_pct=bm.get('processing_pct', 2.9),
        other_fees_pct=bm.get('other_pct', 0),
        desired_profit_pct=float(bm.get('desired_profit_pct', 0) or 0),
        use_dynamic_shipping=bool(bm.get('aov') is not None and bm.get('shipping_pct') is None),
        use_margin_based_ltv=True,  # LTV skipped; always use margin-based multiplier
        cogs_pct_override=cogs_pct_override,
        optimize_for_lifetime=bool(bm.get('optimize_for_lifetime', False)),
        ltv=None,  # LTV skipped
    )


def calculate_actual_cos(spend: float, revenue: float) -> float:
    """Calculate actual COS from spend and revenue."""
    if revenue == 0 or pd.isna(revenue) or pd.isna(spend):
        return 0.0
    return (spend / revenue) * 100


def load_margin_data_from_product_feed(
    product_feed_path: Union[str, Path],
    *,
    sep: str = "\t",
    brand_col: Optional[str] = None,
    margin_col: Optional[str] = None,
    cost_col: Optional[str] = None,
    revenue_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build per-brand margin from a product-level feed (e.g. GMC/TSV with brand, cost, revenue, margin).
    Each row is one product/variant; margin can be per-row or derived from cost/revenue.
    Returns a DataFrame with columns Brand, Margin_Pct (one row per brand) for use as margin_data.

    Expected columns (auto-detected if not provided):
    - Brand: 'brand', 'Brand', etc.
    - Margin: 'margin' (0–1 decimal → converted to %), or 'Margin_Pct', 'Margin %', etc.
    - Optional: 'cost', 'revenue' to compute blended margin per brand when margin column missing.

    Aggregation: per brand, Margin_Pct = 100 * (1 - sum(cost)/sum(revenue)) when revenue > 0,
    else revenue-weighted average of row margin (or simple average if no revenue).
    """
    path = Path(product_feed_path)
    if not path.exists():
        logger.warning(f"  [Product feed] File not found: {path}")
        return pd.DataFrame()
    try:
        # TSV often has quoted fields
        df = pd.read_csv(path, sep=sep, low_memory=False, dtype=str)
        df = df.rename(columns=lambda c: c.strip().strip('"') if isinstance(c, str) else c)
    except Exception as e:
        logger.error(f"  [Product feed] Error reading {path}: {e}")
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()

    # Resolve brand column
    brand_candidates = [brand_col] if brand_col else ["Brand", "brand", "Brand Name", "brand name"]
    brand_col_actual = None
    for c in brand_candidates:
        if c and c in df.columns:
            brand_col_actual = c
            break
    if not brand_col_actual:
        for c in df.columns:
            if str(c).strip().lower() == "brand":
                brand_col_actual = c
                break
    if not brand_col_actual:
        logger.error(f"  [Product feed] No brand column found. Columns: {list(df.columns)[:20]}")
        return pd.DataFrame()

    # Resolve margin / cost / revenue
    def _numeric(series):
        return pd.to_numeric(series.astype(str).str.replace("%", "").str.replace("$", "").str.replace(",", "").str.strip(), errors="coerce")

    margin_series = None
    if margin_col and margin_col in df.columns:
        margin_series = _numeric(df[margin_col])
    else:
        for col in ["margin", "Margin_Pct", "Margin %", "Margin", "margin_pct", "Net Margin"]:
            if col in df.columns:
                m = _numeric(df[col])
                if m.max() <= 1.5 and m.min() >= -0.01:
                    margin_series = m * 100  # was 0–1
                else:
                    margin_series = m
                break
    cost_series = None
    revenue_series = None
    if cost_col and cost_col in df.columns:
        cost_series = _numeric(df[cost_col])
    elif "cost" in df.columns:
        cost_series = _numeric(df["cost"])
    if revenue_col and revenue_col in df.columns:
        revenue_series = _numeric(df[revenue_col])
    elif "revenue" in df.columns:
        revenue_series = _numeric(df["revenue"])
    elif "price" in df.columns:
        revenue_series = _numeric(df["price"])

    # Normalize brand and drop empty
    df = df.copy()
    df["_brand"] = df[brand_col_actual].astype(str).str.strip()
    df = df[df["_brand"].str.len() > 0]
    if df.empty:
        return pd.DataFrame()

    if cost_series is not None and revenue_series is not None:
        df["_cost"] = cost_series
        df["_revenue"] = revenue_series
        df = df[df["_revenue"].fillna(0) > 0]
        if df.empty:
            return pd.DataFrame()
        agg = df.groupby("_brand").agg(_cost=("_cost", "sum"), _revenue=("_revenue", "sum")).reset_index()
        agg["Margin_Pct"] = (1 - agg["_cost"] / agg["_revenue"]) * 100
        out = agg[["_brand", "Margin_Pct"]].rename(columns={"_brand": "Brand"})
    elif margin_series is not None:
        df["_margin_pct"] = margin_series
        if (df["_margin_pct"].max() or 0) <= 1.5 and (df["_margin_pct"].min() or 0) >= -0.01:
            df["_margin_pct"] = df["_margin_pct"] * 100
        if revenue_series is not None:
            df["_revenue"] = revenue_series
            df = df[df["_revenue"].fillna(0) > 0]
            w = df.groupby("_brand").apply(lambda g: (g["_margin_pct"] * g["_revenue"]).sum() / g["_revenue"].sum()).reset_index(name="Margin_Pct")
            w = w.rename(columns={"_brand": "Brand"})
            out = w
        else:
            out = df.groupby("_brand")["_margin_pct"].mean().reset_index()
            out = out.rename(columns={"_brand": "Brand", "_margin_pct": "Margin_Pct"})
    else:
        logger.error("  [Product feed] Need either 'margin' or 'cost' + 'revenue' (or 'price') columns.")
        return pd.DataFrame()

    out = out[out["Margin_Pct"].notna() & (out["Margin_Pct"] >= 0) & (out["Margin_Pct"] <= 100)]
    logger.info(f"  [Product feed] Built margin for {len(out)} brands from {path.name}")
    if len(out) > 0:
        logger.info(f"     • Margin range: {out['Margin_Pct'].min():.2f}% - {out['Margin_Pct'].max():.2f}%")
    return out


def _rawdata_path_for_client(client_label: str) -> Optional[Path]:
    """Resolve rawdata .txt path for a client (e.g. BaseballMonkey -> baseballmonkey_rawdata.txt)."""
    if not client_label or not str(client_label).strip():
        return None
    label = str(client_label).strip()
    if "HockeyMonkey CA" in label or label == "HockeyMonkey CA":
        fname = "hockeymonkeyca_rawdata.txt"
    elif "HockeyMonkey" in label:
        fname = "hockeymonkeyus_rawdata.txt"
    else:
        fname = label.replace(" ", "").replace("(", "").replace(")", "").lower() + "_rawdata.txt"
    path = BASE_DIR / fname
    return path if path.exists() else None


def load_rawdata_product_margin(client_label: str) -> pd.DataFrame:
    """
    Load per-product margin (and COGS/cost when available) from rawdata file (*_rawdata.txt) for joining with joined data.
    Returns DataFrame with columns: Normalized_Product_ID, Margin_Pct_Product (0-100), and optionally Cost_Product (COGS per product).
    Join key: Normalized_Product_ID matches joined_df's Normalized_Product_ID (offerId/sku normalized: strip, lower).
    Per-product is primary; brand-level margin is used only as fallback when product-level is missing.
    """
    path = _rawdata_path_for_client(client_label)
    if path is None:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, sep="\t", quotechar='"', low_memory=False, encoding="utf-8")
    except Exception as e:
        logger.warning(f"  [Rawdata] Error reading {path.name}: {e}")
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()
    # SKU column (same as offerId in GMC/Ads)
    sku_col = None
    for c in ["sku", "id", "offerId"]:
        if c in df.columns:
            sku_col = c
            break
    if not sku_col:
        logger.warning(f"  [Rawdata] No sku/id column in {path.name}")
        return pd.DataFrame()
    df["Normalized_Product_ID"] = df[sku_col].astype(str).str.strip().str.lower().replace(["", "nan", "none"], np.nan)
    df = df.dropna(subset=["Normalized_Product_ID"])
    # Margin: use existing margin (0-1 -> *100) or (1 - cost/price)*100
    def _num(s):
        return pd.to_numeric(s.astype(str).str.replace("%", "").str.replace("$", "").str.replace(",", "").str.strip(), errors="coerce")
    margin_pct = None
    if "margin" in df.columns:
        m = _num(df["margin"])
        if m.notna().any() and m.max() <= 1.5 and m.min() >= -0.01:
            margin_pct = m * 100
        else:
            margin_pct = m
    if margin_pct is None and "cost" in df.columns and ("revenue" in df.columns or "price" in df.columns):
        cost = _num(df["cost"])
        rev = _num(df["revenue"]) if "revenue" in df.columns else _num(df["price"])
        margin_pct = np.where(rev > 0, (1 - cost / rev) * 100, np.nan)
    if margin_pct is None:
        logger.warning(f"  [Rawdata] No margin or cost/revenue in {path.name}")
        return pd.DataFrame()
    df["Margin_Pct_Product"] = margin_pct
    df = df[df["Margin_Pct_Product"].notna() & (df["Margin_Pct_Product"] >= 0) & (df["Margin_Pct_Product"] <= 100)]
    out_cols = ["Normalized_Product_ID", "Margin_Pct_Product"]
    if "cost" in df.columns:
        cost_num = _num(df["cost"])
        if cost_num.notna().any():
            df["Cost_Product"] = cost_num
            out_cols.append("Cost_Product")
    out = df[out_cols].drop_duplicates(subset=["Normalized_Product_ID"], keep="first")
    logger.info(f"  [Rawdata] Loaded product margin from {path.name}: {len(out):,} products" + (" (with Cost_Product)" if "Cost_Product" in out_cols else ""))
    return out


def merge_rawdata_margin_into_joined(joined_df: pd.DataFrame, rawdata_margin_df: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join rawdata per-product margin (and COGS when available) into joined_df on Normalized_Product_ID.
    Adds Margin_Pct_Product; optionally Cost_Product (COGS per product). Rows without a match keep NaN.
    Per-product is primary; brand-level margin is used only as fallback later.
    """
    if joined_df.empty or rawdata_margin_df.empty:
        return joined_df
    if "Normalized_Product_ID" not in joined_df.columns:
        return joined_df
    cols = [c for c in rawdata_margin_df.columns if c in ["Normalized_Product_ID", "Margin_Pct_Product", "Cost_Product"]]
    if "Margin_Pct_Product" not in cols:
        return joined_df
    merged = joined_df.merge(
        rawdata_margin_df[cols],
        on="Normalized_Product_ID",
        how="left",
    )
    n = merged["Margin_Pct_Product"].notna().sum()
    total = len(merged)
    pct_common = (100.0 * n / total) if total else 0.0
    logger.info(f"  [Rawdata] Merged product margin into joined: {n:,} rows have Margin_Pct_Product (per-product primary)")
    logger.info(f"  [Rawdata] Common IDs (joined vs rawdata on Normalized_Product_ID): {pct_common:.1f}% of joined rows ({n:,} / {total:,})")
    n_with_id = joined_df["Normalized_Product_ID"].notna().sum()
    if n_with_id > 0:
        pct_of_ids = (100.0 * n / n_with_id)
        logger.info(f"  [Rawdata] Of rows with Normalized_Product_ID present: {pct_of_ids:.1f}% matched rawdata ({n:,} / {n_with_id:,})")
    if "Cost_Product" in merged.columns:
        n_cost = merged["Cost_Product"].notna().sum()
        pct_cost = (100.0 * n_cost / total) if total else 0.0
        logger.info(f"  [Rawdata] COGS per product (Cost_Product): {n_cost:,} rows ({pct_cost:.1f}% of joined)")
    return merged


def generate_rawdata_eda_report(client_label: str, output_dir: Optional[Path] = None) -> Optional[Path]:
    """
    Generate an EDA .txt report for the client's rawdata file (*_rawdata.txt).
    Describes file path, shape, columns, dtypes, null counts, numeric stats, and sample values.
    If no rawdata file exists for the client, writes a short report stating that.
    Returns the report path, or None on error.
    """
    if output_dir is None:
        output_dir = REPORTS_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = (client_label or "Unknown").replace(" ", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"{safe_name}_Rawdata_EDA_{timestamp}.txt"
    sep = "=" * 70
    lines = [
        f"RAWDATA EXPLORATORY DATA ANALYSIS (EDA) - {client_label}",
        f"Generated: {datetime.now().isoformat()}",
        "",
        "This report describes the client's rawdata file (product feed) used for",
        "per-product margin/COGS when available. File pattern: {Client}_rawdata.txt (TSV).",
        "",
        sep,
    ]
    path = _rawdata_path_for_client(client_label)
    if path is None:
        lines.append("  No rawdata file found for this client.")
        lines.append(f"  Looked in: {BASE_DIR}")
        lines.append("  Expected filename pattern: <client>_rawdata.txt (e.g. baseballmonkey_rawdata.txt)")
        lines.append("")
        lines.append(sep)
        # try:
        #     report_path.write_text("\n".join(lines), encoding="utf-8")
        #     logger.info(f"  📄 Rawdata EDA report (no file): {report_path.name}")
        #     return report_path
        # except Exception as e:
        #     logger.warning(f"  ⚠️  Failed to write rawdata EDA report: {e}")
        return None
    lines.append(f"  File: {path}")
    lines.append(f"  Absolute path: {path.resolve()}")
    lines.append("")
    df = None
    for sep_char, name in [("\t", "TSV"), (",", "CSV")]:
        try:
            df = pd.read_csv(path, sep=sep_char, quotechar='"', low_memory=False, encoding="utf-8")
            if df.shape[1] >= 2:
                lines.append(f"  Detected separator: {name}")
                break
            df = None
        except Exception:
            continue
    if df is None or df.empty:
        lines.append("  Could not load rawdata file (read failed or empty).")
        lines.append("")
        lines.append(sep)
        # try:
        #     report_path.write_text("\n".join(lines), encoding="utf-8")
        #     logger.info(f"  📄 Rawdata EDA report (load failed): {report_path.name}")
        #     return report_path
        # except Exception as e:
        #     logger.warning(f"  ⚠️  Failed to write rawdata EDA report: {e}")
        return None
    lines.append(f"  Rows: {len(df):,}  |  Columns: {len(df.columns)}")
    lines.append("")
    lines.append(sep)
    lines.append("COLUMNS OVERVIEW")
    lines.append(sep)
    for col in df.columns:
        s = df[col]
        d = s.dtype
        nnull = s.isna().sum()
        nnull_pct = 100.0 * nnull / len(df) if len(df) else 0
        sample = s.dropna().head(3).astype(str).tolist()
        sample_str = ", ".join(sample) if sample else "(all null)"
        lines.append(f"  • {col!r}")
        lines.append(f"      dtype: {d}  |  nulls: {nnull:,} ({nnull_pct:.1f}%)")
        lines.append(f"      sample: {sample_str}")
        if pd.api.types.is_numeric_dtype(s):
            try:
                num = pd.to_numeric(s, errors="coerce").dropna()
                if len(num) > 0:
                    lines.append(f"      min: {num.min()}  max: {num.max()}  mean: {num.mean():.4f}")
            except Exception:
                pass
        lines.append("")
    lines.append(sep)
    lines.append("KEY COLUMNS (if present)")
    lines.append(sep)
    key_cols = ["sku", "id", "offerId", "brand", "Brand", "margin", "Margin_Pct", "cost", "revenue", "price", "price (USD)"]
    for k in key_cols:
        if k in df.columns:
            s = df[k].dropna()
            if len(s) > 0:
                lines.append(f"  {k!r}: n_non_null={len(s):,}")
                try:
                    num = pd.to_numeric(s, errors="coerce")
                    if num.notna().all() or num.notna().any():
                        lines.append(f"      range: {num.min()} .. {num.max()}")
                except Exception:
                    pass
                sample = s.head(5).astype(str).tolist()
                lines.append(f"      sample: {sample}")
            else:
                lines.append(f"  {k!r}: (all null)")
            lines.append("")
    if "brand" in df.columns or "Brand" in df.columns:
        bcol = "Brand" if "Brand" in df.columns else "brand"
        lines.append(f"  Value counts ({bcol}), top 10:")
        try:
            vc = df[bcol].value_counts().head(10)
            for val, cnt in vc.items():
                lines.append(f"      {val!r}: {cnt:,}")
        except Exception:
            pass
        lines.append("")
    lines.append(sep)
    lines.append("END OF RAWDATA EDA REPORT")
    # try:
    #     report_path.write_text("\n".join(lines), encoding="utf-8")
    #     logger.info(f"  📄 Rawdata EDA report saved: {report_path.name}")
    #     return report_path
    # except Exception as e:
    #     logger.warning(f"  ⚠️  Failed to write rawdata EDA report: {e}")
    return None


def load_margin_data(client_name: str) -> pd.DataFrame:
    """
    Load margin data from CSV file.
    If no Margin CSV exists, tries to build per-brand margin from a product feed
    ({Client Name} Product Feed.tsv / .csv) when present.

    Expected files:
    - {Client Name} Margin.csv  (Brand, Margin_Pct)
    - {Client Name} Product Feed.tsv or .csv  (brand, margin or cost+revenue) — used as fallback
    """
    margin_file = BASE_DIR / f"{client_name} Margin.csv"
    logger.info("  [Load] Looking for margin file...")
    if not margin_file.exists():
        # Fallback: HockeyMonkey CA → HockeyMonkeyCA Margin.csv; HockeyMonkey (US) → HockeyMonkeyUS Margin.csv
        fallback = None
        if client_name == "HockeyMonkey CA":
            fallback = BASE_DIR / "HockeyMonkeyCA Margin.csv"
        elif client_name == "HockeyMonkey":
            fallback = BASE_DIR / "HockeyMonkeyUS Margin.csv"
        if fallback and fallback.exists():
            margin_file = fallback
            logger.info(f"  [Load] Using fallback margin file: {margin_file.name}")
        else:
            logger.warning(f"  [Load] Margin file not found: {margin_file}")
            # Try per-product feed: build per-brand margin from product feed
            for ext, sep in [(".tsv", "\t"), (".csv", ",")]:
                product_feed = BASE_DIR / f"{client_name} Product Feed{ext}"
                if product_feed.exists():
                    logger.info(f"  [Load] Using product feed to build per-brand margin: {product_feed.name}")
                    return load_margin_data_from_product_feed(product_feed, sep=sep)
            return pd.DataFrame()
    
    try:
        logger.info(f"  [Load] Reading {margin_file.name}...")
        df = pd.read_csv(margin_file)
        logger.info(f"  [Load] Raw margin columns: {list(df.columns)}")
        
        # Standardize column names
        if 'Brand' not in df.columns:
            # Try common alternatives (check exact match first, then case-insensitive)
            brand_found = False
            for col in df.columns:
                if col == 'Brand' or col == 'brand':
                    df['Brand'] = df[col]
                    logger.info(f"  ✅ Found 'Brand' column")
                    brand_found = True
                    break
            
            if not brand_found:
                # Try common alternatives (case-insensitive, whitespace-tolerant)
                for col in df.columns:
                    col_clean = col.strip().lower()
                    if col_clean in ['row labels', 'brand name', 'brand', 'product', 'product name']:
                        df['Brand'] = df[col]
                        logger.info(f"  ✅ Mapped '{col}' to 'Brand'")
                        brand_found = True
                        break
            
            if not brand_found:
                logger.error(f"  ❌ Could not find Brand column in margin file")
                logger.error(f"     Available columns: {list(df.columns)}")
                logger.error(f"     Expected one of: ['Row Labels', 'Brand Name', 'Brand', 'Product', 'Product Name']")
                return pd.DataFrame()
        
        if 'Margin_Pct' not in df.columns:
            margin_found = False
            # Try exact matches first
            exact_matches = ['Average of Net Marg', 'Average of Net Margin', 'Margin %', 'Margin', 'Net Margin', 'margin_pct', 'margin', 'Margin_Pct']
            for col in exact_matches:
                if col in df.columns:
                    # Handle percentage strings (e.g., "33%", "36%")
                    margin_series = df[col].astype(str).str.replace('%', '').str.replace('$', '').str.replace(',', '').str.strip()
                    df['Margin_Pct'] = pd.to_numeric(margin_series, errors='coerce')
                    logger.info(f"  ✅ Mapped '{col}' to 'Margin_Pct'")
                    logger.info(f"     • Sample values: {df['Margin_Pct'].head(3).tolist()}")
                    margin_found = True
                    break
            
            # If not found, try case-insensitive and whitespace-tolerant matching
            if not margin_found:
                for col in df.columns:
                    col_clean = col.strip().lower()
                    if any(pattern.lower() in col_clean for pattern in ['net margin', 'margin %', 'margin', 'margin_pct']):
                        # Handle percentage strings (e.g., "33%", "36%")
                        margin_series = df[col].astype(str).str.replace('%', '').str.replace('$', '').str.replace(',', '').str.strip()
                        df['Margin_Pct'] = pd.to_numeric(margin_series, errors='coerce')
                        logger.info(f"  ✅ Mapped '{col}' (case-insensitive match) to 'Margin_Pct'")
                        logger.info(f"     • Sample values: {df['Margin_Pct'].head(3).tolist()}")
                        margin_found = True
                        break
            
            if not margin_found:
                logger.error(f"  ❌ Could not find margin column in margin file")
                logger.error(f"     Available columns: {list(df.columns)}")
                logger.error(f"     Expected one of: ['Average of Net Marg', 'Average of Net Margin', 'Margin %', 'Margin', 'Net Margin', 'margin_pct', 'margin']")
                return pd.DataFrame()
        
        # Verify required columns exist
        if 'Brand' not in df.columns:
            logger.error(f"  ❌ Could not find Brand column in margin file")
            logger.error(f"     Available columns: {list(df.columns)}")
            return pd.DataFrame()
        
        if 'Margin_Pct' not in df.columns:
            logger.error(f"  ❌ Could not create Margin_Pct column")
            logger.error(f"     Available columns: {list(df.columns)}")
            return pd.DataFrame()
        
        # Remove "Grand Total" rows
        df = df[~df['Brand'].astype(str).str.contains('Grand Total', case=False, na=False)]
        
        logger.info(f"  [Load] Margin data loaded: {len(df)} brands.")
        logger.info(f"     • Columns: {list(df.columns)}")
        logger.info(f"     • Brands with valid margin: {df['Margin_Pct'].notna().sum()}")
        if df['Margin_Pct'].notna().sum() > 0:
            logger.info(f"     • Margin range: {df['Margin_Pct'].min():.2f}% - {df['Margin_Pct'].max():.2f}%")
        
        return df
        
    except Exception as e:
        logger.error(f"  [Load] Error loading margin: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return pd.DataFrame()


def _compute_default_cogs_from_margin_file(client_name: str) -> Optional[float]:
    """
    Compute average COGS % from margin file when no business_metrics JSON override exists.
    COGS% = 100 - Margin_Pct (margin is gross margin %).
    Returns mean across brands with valid margin, or None if no margin file / no valid data.
    """
    margin_file = BASE_DIR / f"{client_name} Margin.csv"
    if client_name == "HockeyMonkey CA":
        fallback = BASE_DIR / "HockeyMonkeyCA Margin.csv"
        margin_file = fallback if fallback.exists() else margin_file
    elif client_name == "HockeyMonkey":
        fallback = BASE_DIR / "HockeyMonkeyUS Margin.csv"
        margin_file = fallback if fallback.exists() else margin_file
    if not margin_file.exists():
        return None
    try:
        df = pd.read_csv(margin_file)
        if 'Margin_Pct' not in df.columns:
            for col in ['Margin_Pct', 'Margin %', 'Margin', 'margin_pct', 'margin', 'Average of Net Marg', 'Average of Net Margin']:
                if col in df.columns:
                    s = df[col].astype(str).str.replace('%', '').str.replace('$', '').str.replace(',', '').str.strip()
                    df['Margin_Pct'] = pd.to_numeric(s, errors='coerce')
                    break
        if 'Margin_Pct' not in df.columns:
            return None
        valid = df['Margin_Pct'].notna() & (df['Margin_Pct'] >= 0) & (df['Margin_Pct'] <= 100)
        if valid.sum() == 0:
            return None
        cogs_pct = (100 - df.loc[valid, 'Margin_Pct']).mean()
        return round(float(cogs_pct), 2)
    except Exception:
        return None


def load_business_metrics(client_name: str, margin_data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Load COS Calculator business metrics (AOV, LTV, COGS, shipping, processing, other).
    Used in ideal COS calculations and displayed in the HTML report.
    Looks for cos_business_metrics.json or {Client}_business_metrics.json in BASE_DIR.
    When no JSON override for COGS exists: computes default COGS from margin file (COGS% = 100 - Margin_Pct).
    """
    logger.info("  [Load] Loading business metrics...")
    defaults = {
        'aov': 200.0,
        'ltv': 250.0,
        'cogs_pct': 50.0,
        'shipping_pct': 12.0,
        'processing_pct': 2.9,
        'other_pct': 0.0,
        'desired_profit_pct': 0.0,
        'optimize_for_lifetime': False,
    }
    for path in [
        BASE_DIR / f"{client_name.replace(' ', '_')}_business_metrics.json",
        BASE_DIR / "cos_business_metrics.json",
    ]:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                out = dict(defaults)
                kmap = {
                    'average_order_value': 'aov', 'Average Order Value': 'aov', 'aov': 'aov',
                    'average_lifetime_revenue': 'ltv', 'Average Lifetime Revenue': 'ltv', 'ltv': 'ltv',
                    'average_cogs_pct': 'cogs_pct', 'Average COGS %': 'cogs_pct', 'cogs_pct': 'cogs_pct',
                    'average_shipping_pct': 'shipping_pct', 'Average Shipping %': 'shipping_pct', 'shipping_pct': 'shipping_pct',
                    'average_processing_pct': 'processing_pct', 'Average Processing %': 'processing_pct', 'processing_pct': 'processing_pct',
                    'other_per_transaction_pct': 'other_pct', 'Other %': 'other_pct', 'other_pct': 'other_pct',
                    'desired_profit_pct': 'desired_profit_pct', 'Desired Profit %': 'desired_profit_pct',
                    'optimize_for_lifetime': 'optimize_for_lifetime', 'Optimize For Lifetime': 'optimize_for_lifetime',
                }
                for k, v in data.items():
                    key = kmap.get(k, k)
                    if key in out and v is not None:
                        try:
                            out[key] = float(v) if key != 'optimize_for_lifetime' else bool(v)
                        except (TypeError, ValueError):
                            pass
                # Prefer margin-derived COGS when JSON has cogs_pct=0 and margin data provides computed value (per-client data over generic default)
                computed_cogs = None
                if margin_data is not None and not margin_data.empty and 'Margin_Pct' in margin_data.columns:
                    valid = margin_data['Margin_Pct'].notna() & (margin_data['Margin_Pct'] >= 0) & (margin_data['Margin_Pct'] <= 100)
                    if valid.sum() > 0:
                        computed_cogs = round((100 - margin_data.loc[valid, 'Margin_Pct']).mean(), 2)
                if computed_cogs is None:
                    computed_cogs = _compute_default_cogs_from_margin_file(client_name)
                if computed_cogs is not None and (out.get('cogs_pct') is None or float(out.get('cogs_pct') or 0) == 0):
                    out['cogs_pct'] = computed_cogs
                    logger.info(f"  [Load] Business metrics from {path.name}: COGS from margin file ({computed_cogs}%); AOV=${out['aov']:.0f}, LTV=${out['ltv']:.0f}, Shipping={out['shipping_pct']}%, Processing={out['processing_pct']}%, Other={out['other_pct']}%, OptimizeForLifetime={out['optimize_for_lifetime']}")
                else:
                    logger.info(f"  [Load] Business metrics from {path.name}: AOV=${out['aov']:.0f}, LTV=${out['ltv']:.0f}, COGS={out['cogs_pct']}%, Shipping={out['shipping_pct']}%, Processing={out['processing_pct']}%, Other={out['other_pct']}%, OptimizeForLifetime={out['optimize_for_lifetime']}")
                return out
            except Exception as e:
                logger.warning(f"  ⚠️  Could not parse {path.name}: {e}, using defaults")
                break
    # No JSON or parse failed: try to compute COGS from margin file
    computed_cogs = None
    if margin_data is not None and not margin_data.empty and 'Margin_Pct' in margin_data.columns:
        valid = margin_data['Margin_Pct'].notna() & (margin_data['Margin_Pct'] >= 0) & (margin_data['Margin_Pct'] <= 100)
        if valid.sum() > 0:
            computed_cogs = round((100 - margin_data.loc[valid, 'Margin_Pct']).mean(), 2)
    if computed_cogs is None:
        computed_cogs = _compute_default_cogs_from_margin_file(client_name)
    if computed_cogs is not None:
        defaults['cogs_pct'] = computed_cogs
        logger.info(f"  [Load] Using default business metrics (COGS calculated from margin file: {computed_cogs}%): AOV=${defaults['aov']:.0f}, LTV=${defaults['ltv']:.0f}, COGS={defaults['cogs_pct']}%, Shipping={defaults['shipping_pct']}%, Processing={defaults['processing_pct']}%, Other={defaults['other_pct']}%, OptimizeForLifetime={defaults['optimize_for_lifetime']}")
    else:
        logger.info(f"  [Load] Using default business metrics: AOV=${defaults['aov']:.0f}, LTV=${defaults['ltv']:.0f}, COGS={defaults['cogs_pct']}% (no margin file), Shipping={defaults['shipping_pct']}%, Processing={defaults['processing_pct']}%, Other={defaults['other_pct']}%, OptimizeForLifetime={defaults['optimize_for_lifetime']}")
    return dict(defaults)


def identify_overspenders_underspenders(
    comparison_df: pd.DataFrame,
    brand_models: Dict[str, Dict[str, Any]],
    client_label: str = "Unknown"
) -> pd.DataFrame:
    """
    Identify overspenders and underspenders, calculate money impact using statistical models.
    
    Args:
        comparison_df: DataFrame with Actual_COS, Ideal_COS, Brand, etc.
        brand_models: Dictionary of brand-specific models from statistical analysis
        client_label: Client name for logging
    
    Returns:
        DataFrame with overspender/underspender classifications and money metrics
    """
    logger.info("  " + "="*80)
    logger.info(f"  💰 IDENTIFYING OVERSENDERS & UNDERSPENDERS: {client_label}")
    logger.info("  " + "="*80)
    
    if comparison_df.empty:
        return pd.DataFrame()
    
    result_df = comparison_df.copy()
    
    # Calculate actual COS if not present
    if 'Actual_COS' not in result_df.columns:
        spend_col = None
        revenue_col = None
        
        # Check for exact column names first
        for col in result_df.columns:
            if col == 'Cost (USD)' or 'Cost (USD)' in col:
                spend_col = col
                break
            if ('cost' in col.lower() or 'spend' in col.lower()) and spend_col is None:
                spend_col = col
        
        for col in result_df.columns:
            if col == 'Conversion Value (USD)' or 'Conversion Value (USD)' in col or 'GA4 Revenue' in col:
                revenue_col = col
                break
            if ('revenue' in col.lower() or 'conversion.value' in col.lower() or 'conversion value' in col.lower()) and revenue_col is None:
                revenue_col = col
        
        if spend_col and revenue_col:
            logger.info(f"  ✅ Calculating Actual_COS using '{spend_col}' / '{revenue_col}'")
            result_df['Actual_COS'] = (
                pd.to_numeric(result_df[spend_col], errors='coerce') /
                pd.to_numeric(result_df[revenue_col], errors='coerce').replace(0, np.nan)
            ) * 100
        else:
            logger.warning(f"  ⚠️  Could not find spend/revenue columns in result_df")
            logger.warning(f"     Available columns: {list(result_df.columns)[:30]}")
            result_df['Actual_COS'] = 0
    
    # Classify using only Actual vs Expected COS and their difference (no Target for status).
    # Overspender: Actual > Expected. Underspender: Actual < Expected. No "Efficient but Capped" (Target not used).
    exp_col = 'Expected_COS' if 'Expected_COS' in result_df.columns else None
    exp_val = pd.to_numeric(result_df[exp_col], errors='coerce') if (exp_col and exp_col in result_df.columns) else None
    result_df['Status'] = 'Unknown'
    # When Expected is missing or 0, we cannot compare; mark Not Profitable
    if exp_val is not None and exp_val.notna().any():
        no_bench = (exp_val.isna()) | (exp_val <= 0)
    else:
        no_bench = pd.Series(True, index=result_df.index)
    result_df.loc[no_bench, 'Status'] = 'Not Profitable'
    # Benchmark = Expected only (no Target)
    bench = exp_val
    oversp = (result_df['Actual_COS'] > bench) & bench.notna() & (bench > 0)
    result_df.loc[oversp, 'Status'] = 'Overspender'
    undersp = (result_df['Actual_COS'] < bench) & bench.notna()
    result_df.loc[undersp, 'Status'] = 'Underspender'
    
    # Money impact: Excess_Spend (overspenders), Money_Left_on_Table (underspenders)
    # Use same revenue source as Actual_COS: prefer Conversion Value (USD) if > 0, else GA4 Revenue (for LIMITED_FIELDS / GA4 fallback)
    result_df['Money_Left_on_Table'] = 0.0
    result_df['Excess_Spend'] = 0.0
    _spend = None
    _rev = None
    for c in result_df.columns:
        if c == 'Cost (USD)' or (isinstance(c, str) and 'Cost (USD)' in c):
            _spend = c
            break
        if _spend is None and isinstance(c, str) and ('cost' in c.lower() or 'spend' in c.lower()):
            _spend = c
    # Revenue: same logic as compute_comparison_df — use column with positive total so Money Left on Table uses GA4 when Ads revenue is 0 (LIMITED_FIELDS)
    conv_col = next((c for c in result_df.columns if c == 'Conversion Value (USD)' or (isinstance(c, str) and 'Conversion Value (USD)' in c)), None)
    ga4_col = next((c for c in result_df.columns if c == 'GA4 Revenue'), None)
    conv_sum = pd.to_numeric(result_df[conv_col], errors='coerce').fillna(0).sum() if conv_col else 0
    ga4_sum = pd.to_numeric(result_df[ga4_col], errors='coerce').fillna(0).sum() if ga4_col else 0
    if conv_sum > 0:
        _rev = conv_col
    elif ga4_sum > 0:
        _rev = ga4_col
        logger.info(f"  ✅ Money impact using GA4 Revenue (Conversion Value was zero)")
    elif ga4_col:
        _rev = ga4_col
        logger.info(f"  ✅ Money impact using GA4 Revenue (fallback for LIMITED_FIELDS)")
    else:
        for c in result_df.columns:
            if c == 'Conversion Value (USD)' or (isinstance(c, str) and ('Conversion Value (USD)' in c or c == 'GA4 Revenue')):
                _rev = c
                break
            if _rev is None and isinstance(c, str) and ('revenue' in c.lower() or 'conversion value' in c.lower() or 'conversion.value' in c.lower()):
                _rev = c
    # Fallback for LIMITED_FIELDS: ensure we use GA4 Revenue when Ads columns exist but are zero
    if _spend is None and ('Cost (USD)' in result_df.columns or any('Cost (USD)' in str(c) for c in result_df.columns)):
        _spend = next((c for c in result_df.columns if c == 'Cost (USD)' or 'Cost (USD)' in str(c)), None)
    if _rev is None and 'GA4 Revenue' in result_df.columns:
        _rev = 'GA4 Revenue'
        logger.info(f"  ✅ Money impact using GA4 Revenue (fallback for LIMITED_FIELDS)")
    if _spend and _rev:
        cost = pd.to_numeric(result_df[_spend], errors='coerce').fillna(0)
        rev = pd.to_numeric(result_df[_rev], errors='coerce').fillna(0)
        # Use Expected COS for ideal spend when available (report benchmark); else Target (Ideal_COS)
        ideal_cos_col = result_df['Expected_COS'] if ('Expected_COS' in result_df.columns and result_df['Expected_COS'].notna().any()) else result_df['Ideal_COS']
        ideal_spend = rev * (pd.to_numeric(ideal_cos_col, errors='coerce').fillna(0) / 100)
        oversp = result_df['Status'] == 'Overspender'
        undersp = result_df['Status'] == 'Underspender'
        result_df.loc[oversp, 'Excess_Spend'] = (cost - ideal_spend).loc[oversp].clip(lower=0).fillna(0).values
        result_df.loc[undersp, 'Money_Left_on_Table'] = (ideal_spend - cost).loc[undersp].clip(lower=0).fillna(0).values
        logger.info(f"  ✅ Money impact: Excess_Spend=${result_df['Excess_Spend'].sum():,.2f}, Money_Left_on_Table=${result_df['Money_Left_on_Table'].sum():,.2f}")
    else:
        logger.warning(f"  ⚠️  Could not find spend/revenue columns for money impact (need '{_spend or 'spend'}', '{_rev or 'revenue'}')")
    
    logger.info(f"  ✅ Classified {len(result_df)} brands")

    # Summarize counts for overspenders and underspenders
    logger.info(f"     • Overspenders: {(result_df['Status'] == 'Overspender').sum()}")
    logger.info(f"     • Underspenders: {(result_df['Status'] == 'Underspender').sum()}")

    # Compute and log the average Expected COS across entities (report benchmark)
    if 'Expected_COS' in result_df.columns and result_df['Expected_COS'].notna().any():
        avg_exp = pd.to_numeric(result_df['Expected_COS'], errors='coerce').dropna()
        if not avg_exp.empty:
            logger.info(f"     • Average Expected COS: {avg_exp.mean():.2f}%")
        else:
            logger.info("     • Average Expected COS: N/A")
    elif 'Ideal_COS' in result_df.columns:
        avg_ideal = pd.to_numeric(result_df['Ideal_COS'], errors='coerce').dropna()
        if not avg_ideal.empty:
            logger.info(f"     • Average Expected COS (fallback Ideal): {avg_ideal.mean():.2f}%")
        else:
            logger.info("     • Average Expected COS: N/A")
    
    return result_df

# ============================================================================
# HTML REPORT GENERATION
# ============================================================================

def get_html_display_table(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the same filters used for the HTML report table. Returns the filtered
    DataFrame (same columns as input). Used so Excel can save only the table
    that is displayed in the HTML report.
    """
    if comparison_df is None or comparison_df.empty:
        return comparison_df
    df = comparison_df.copy()
    original_count = len(df)
    if 'Status' in df.columns:
        not_profitable_mask = df['Status'] == 'Not Profitable'
        if not_profitable_mask.any():
            df = df[~not_profitable_mask].copy()
    elif 'Ideal_COS' in df.columns:
        zero_ideal_mask = (df['Ideal_COS'] == 0) | (df['Ideal_COS'].isna())
        if zero_ideal_mask.any():
            df = df[~zero_ideal_mask].copy()
    if 'Actual_COS' in df.columns:
        na_actual_mask = df['Actual_COS'].isna()
        if na_actual_mask.any():
            df = df[~na_actual_mask].copy()
    if 'COS_Method_Used' in df.columns:
        both_na_mask = df['COS_Method_Used'] == 'N/A (both Math & Multi)'
        if both_na_mask.any():
            df = df[~both_na_mask].copy()
    HTML_MIN_OBSERVATIONS = 8
    if 'n_observations' in df.columns:
        n_obs = pd.to_numeric(df['n_observations'], errors='coerce')
        low_n = n_obs.notna() & (n_obs < HTML_MIN_OBSERVATIONS)
        if low_n.any():
            df = df[~low_n].copy()
    low_rev_col = next((c for c in ['Revenue (USD)', 'Revenue', 'GA4 Revenue'] if c in df.columns), None)
    min_rev_threshold = HTML_MIN_REVENUE_FALLBACK
    if low_rev_col:
        rev_num = pd.to_numeric(df[low_rev_col], errors='coerce').fillna(0)
        rev_positive = rev_num[rev_num > 0]
        if len(rev_positive) >= 20:
            min_rev_threshold = max(1.0, float(np.percentile(rev_positive, HTML_MIN_REVENUE_PERCENTILE)))
        low_rev_mask = rev_num < min_rev_threshold
        if low_rev_mask.any():
            df = df[~low_rev_mask].copy()
    max_cos_threshold = HTML_MAX_ACTUAL_COS_FALLBACK
    if 'Actual_COS' in df.columns:
        ac = pd.to_numeric(df['Actual_COS'], errors='coerce')
        ac_valid = ac[(ac > 0) & (ac < np.inf) & ac.notna() & (ac <= 10000)]
        if len(ac_valid) >= 20:
            max_cos_threshold = min(2000.0, float(np.percentile(ac_valid, HTML_MAX_ACTUAL_COS_PERCENTILE)))
        ac = ac.fillna(0)
        extreme_mask = ac > max_cos_threshold
        if extreme_mask.any():
            df = df[~extreme_mask].copy()
    if 'Target_COS' in df.columns:
        tc = pd.to_numeric(df['Target_COS'], errors='coerce').fillna(0)
        invalid_target = (tc <= 0)
        if invalid_target.any():
            df = df[~invalid_target].copy()
    # Keep only products with selected reliability (Scale Conf) over 65%
    HTML_MIN_RELIABILITY_PCT = 65.0
    rel_col = 'Scale_Confidence' if 'Scale_Confidence' in df.columns else ('COS_Confidence_Pct' if 'COS_Confidence_Pct' in df.columns else None)
    if rel_col:
        rel_num = pd.to_numeric(df[rel_col], errors='coerce')
        low_rel = rel_num.notna() & (rel_num <= HTML_MIN_RELIABILITY_PCT)
        if low_rel.any():
            df = df[~low_rel].copy()
    return df


def generate_html_report(
    comparison_df: pd.DataFrame,
    client_label: str = "Unknown",
    output_dir: Optional[Path] = None,
    unmatched_df: Optional[pd.DataFrame] = None,
    business_metrics: Optional[Dict[str, Any]] = None,
    brand_weekly_df: Optional[pd.DataFrame] = None,
    joined_df: Optional[pd.DataFrame] = None,
    cluster_summary_df: Optional[pd.DataFrame] = None,
    cluster_weekly_df: Optional[pd.DataFrame] = None,
    group_pt1_summary_df: Optional[pd.DataFrame] = None,
    group_pt1_weekly_df: Optional[pd.DataFrame] = None,
    show_main_table: bool = False,
) -> Path:
    """
    Generate interactive HTML report with Option 3 detection and dynamic labels.
    
    Filters out "Not Profitable" cases from HTML report (but keeps them in text reports).
    Rows with missing brand (#N/A Missing Brand) are included in the main table and HTML report as "No brand".
    When business_metrics is provided, a COS Calculator / Business Metrics section is shown.
    When joined_df is provided, a Data coverage block is shown (% rows with Cost > 0, GA4, etc.).
    When cluster_summary_df/cluster_weekly_df are provided, a price-band summary table and COS-over-time chart are shown.
    When group_pt1_summary_df/group_pt1_weekly_df are provided, a product type (PT1) summary table and PT1 COS-over-time chart are shown.
    
    Args:
        comparison_df: DataFrame with COS analysis results
        client_label: Client name
        output_dir: Output directory (defaults to REPORTS_DIR)
        unmatched_df: Optional DataFrame (legacy; now empty — missing brand included in main COS as "No brand")
        business_metrics: Optional dict with aov, ltv, cogs_pct, shipping_pct, processing_pct, other_pct, optimize_for_lifetime
        brand_weekly_df: Optional Brand x Week series for time chart
        joined_df: Optional raw joined data (GMC + Ads + GA4) for Data coverage stats
        cluster_summary_df: Optional price-band cluster summary (ClusterName, n_products, Actual_COS, Expected_COS, Headroom, Scale_Confidence)
        cluster_weekly_df: Optional Cluster x Week series for price-band time chart (ClusterName dropdown)
        group_pt1_summary_df: Optional product type (PT1) summary for second group table
        group_pt1_weekly_df: Optional PT1 x Week series for PT1 time chart
    
    Returns:
        Path to generated HTML file
    """
    if output_dir is None:
        output_dir = REPORTS_DIR
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"{client_label.replace(' ', '_')}_Report_{timestamp}.html"
    
    logger.info("  " + "="*80)
    logger.info(f"  📄 GENERATING HTML REPORT: {client_label}")
    logger.info("  " + "="*80)
    
    # Log columns received
    logger.info(f"  📊 DataFrame columns received: {list(comparison_df.columns)}")
    if 'COS_Method_Used' in comparison_df.columns:
        logger.info(f"  ✅ COS_Method_Used found - sample: {comparison_df['COS_Method_Used'].head(3).tolist()}")
    else:
        logger.warning(f"  ⚠️  COS_Method_Used NOT in DataFrame columns")
    if 'COS_Confidence_Pct' in comparison_df.columns:
        logger.info(f"  ✅ COS_Confidence_Pct found - sample: {comparison_df['COS_Confidence_Pct'].head(3).tolist()}")
    else:
        logger.warning(f"  ⚠️  COS_Confidence_Pct NOT in DataFrame columns")

    # Missing brand rows are included in comparison_df and HTML report as "No brand"
    # (see get_html_display_table for shared filter logic used by both HTML and Excel.)

    original_count = len(comparison_df)
    comparison_df = get_html_display_table(comparison_df)
    logger.info(f"  📊 HTML display table: {len(comparison_df)} entities (filtered from {original_count})")

    # Restrict time series chart to brands that appear in the filtered display table (reliability > 65%, etc.)
    if brand_weekly_df is not None and not brand_weekly_df.empty and 'Brand' in brand_weekly_df.columns and 'Brand' in comparison_df.columns:
        allowed_brands = set(comparison_df['Brand'].dropna().astype(str).str.strip().unique())
        before_ts = len(brand_weekly_df)
        brand_weekly_df = brand_weekly_df.loc[brand_weekly_df['Brand'].astype(str).str.strip().isin(allowed_brands)].copy()
        if before_ts > len(brand_weekly_df):
            logger.info(f"  📈 Time series: restricted to {len(brand_weekly_df):,} rows (brands in display table only, was {before_ts:,})")

    # Detect whether product-level information is available.  We treat product-level
    # data as present only when a dedicated 'Product' column exists (created
    # during aggregation) or when a product name/title column contains non-empty
    # values.  The 'Entity' column alone is not used for detection because it
    # may contain brand names when product-level data is missing.
    has_product_name = False
    has_brand = 'Brand' in comparison_df.columns
    if 'Product' in comparison_df.columns:
        # The aggregation step inserts a 'Product' column when product-level
        # grouping has been performed.  Use it to detect product-level data.
        has_product_name = comparison_df['Product'].notna().any() and (
            comparison_df['Product'].astype(str).str.strip() != ''
        ).any()
    else:
        # Fall back to checking original product name/title columns.  Do not
        # consider the 'Entity' column here, as it may contain brand names.
        for col in ['Product Name', 'Product Title', 'product_name', 'product_title']:
            if col in comparison_df.columns:
                has_product_name = comparison_df[col].notna().any() and (
                    comparison_df[col].astype(str).str.strip() != ''
                ).any()
                if has_product_name:
                    break

    # Option 3 mode: Brand exists but product-level data is not available
    is_option_3_mode = has_brand and not has_product_name
    if is_option_3_mode:
        logger.info(
            "  ✅ Detected Option 3 mode: Using Brand-level analysis (product-level columns not available)"
        )

    # Dynamic labels for the main table.  When product-level data exists
    # (is_option_3_mode is False), label the first column "Product"; otherwise
    # label it "Brand".
    selection_label = "Brand" if is_option_3_mode else "Product"
    selection_label_lower = selection_label.lower()
    
    # Calculate summary statistics
    total_overspenders = (comparison_df.get('Status', pd.Series()) == 'Overspender').sum()
    total_underspenders = (comparison_df.get('Status', pd.Series()) == 'Underspender').sum()
    
    total_money_left = pd.to_numeric(
        comparison_df.get('Money_Left_on_Table', pd.Series()), errors='coerce'
    ).sum() if 'Money_Left_on_Table' in comparison_df.columns else 0
    
    total_excess_spend = pd.to_numeric(
        comparison_df.get('Excess_Spend', pd.Series()), errors='coerce'
    ).sum() if 'Excess_Spend' in comparison_df.columns else 0

    # Compute average Expected COS across all rows (report benchmark)
    avg_expected_cos: Optional[float] = None  # type: ignore[no-redef]
    if 'Expected_COS' in comparison_df.columns:
        _exp_vals = pd.to_numeric(comparison_df['Expected_COS'], errors='coerce').dropna()
        if not _exp_vals.empty:
            avg_expected_cos = float(_exp_vals.mean())
    if avg_expected_cos is None and 'Ideal_COS' in comparison_df.columns:
        _ideal_vals = pd.to_numeric(comparison_df['Ideal_COS'], errors='coerce').dropna()
        if not _ideal_vals.empty:
            avg_expected_cos = float(_ideal_vals.mean())

    if avg_expected_cos is None:
        avg_expected_cos_display = "N/A"
    else:
        try:
            avg_expected_cos_display = f"{avg_expected_cos:.2f}%"
        except Exception:
            avg_expected_cos_display = "N/A"
    
    # Top 10 overspenders and underspenders for bar charts
    overspenders_labels, overspenders_values = [], []
    underspenders_labels, underspenders_values = [], []
    if 'Status' in comparison_df.columns and 'Excess_Spend' in comparison_df.columns:
        ov = comparison_df.loc[comparison_df['Status'] == 'Overspender'].copy()
        ov['_v'] = pd.to_numeric(ov['Excess_Spend'], errors='coerce')
        ov = ov.dropna(subset=['_v'])
        top10_ov = ov.nlargest(10, '_v')
        for _, row in top10_ov.iterrows():
            n = str(row.get('Entity') or row.get('Brand') or row.get('Product Name') or row.get('brand') or 'Unknown')
            overspenders_labels.append(n)
            overspenders_values.append(float(row['_v']))
    if 'Status' in comparison_df.columns and 'Money_Left_on_Table' in comparison_df.columns:
        un = comparison_df.loc[comparison_df['Status'] == 'Underspender'].copy()
        un['_v'] = pd.to_numeric(un['Money_Left_on_Table'], errors='coerce')
        un = un.dropna(subset=['_v'])
        top10_un = un.nlargest(10, '_v')
        for _, row in top10_un.iterrows():
            n = str(row.get('Entity') or row.get('Brand') or row.get('Product Name') or row.get('brand') or 'Unknown')
            underspenders_labels.append(n)
            underspenders_values.append(float(row['_v']))
    chart_top10_json = json.dumps({
        'overspenders': {'labels': overspenders_labels, 'values': overspenders_values},
        'underspenders': {'labels': underspenders_labels, 'values': underspenders_values},
    })
    chart_top10_json = re.sub(r'(?i)</script>', r'\\u003c\\/script\\u003e', chart_top10_json)

    # Top 10 by product type (PT1) and by price band: overspenders = sum(Excess_Spend), underspenders = sum(Money_Left_on_Table)
    pt1_top10_overspend = {'labels': [], 'values': []}
    pt1_top10_underspend = {'labels': [], 'values': []}
    price_top10_overspend = {'labels': [], 'values': []}
    price_top10_underspend = {'labels': [], 'values': []}
    entity_col_merge = next((c for c in ['Entity', 'Brand', 'Product Name', 'Normalized_Product_Name', 'Product'] if c in comparison_df.columns), None)
    if (
        entity_col_merge
        and joined_df is not None
        and not joined_df.empty
        and 'Status' in comparison_df.columns
        and 'Excess_Spend' in comparison_df.columns
        and 'Money_Left_on_Table' in comparison_df.columns
    ):
        comp = comparison_df.copy()
        comp['_entity'] = comp[entity_col_merge].astype(str).str.strip()
        comp['_excess'] = pd.to_numeric(comp['Excess_Spend'], errors='coerce').fillna(0)
        comp['_money_left'] = pd.to_numeric(comp['Money_Left_on_Table'], errors='coerce').fillna(0)
        j_merge = joined_df.copy()
        j_entity_col = entity_col_merge if entity_col_merge in joined_df.columns else next((c for c in ['Entity', 'Brand', 'Product Name', 'Product'] if c in joined_df.columns), None)
        if j_entity_col is not None:
            j_merge['_entity'] = j_merge[j_entity_col].astype(str).str.strip()
            # Entity -> PT1 mapping from joined_df (so PT1 bars work even when merge loses rows)
            if 'PT1' in j_merge.columns:
                entity_to_pt1 = j_merge.dropna(subset=['_entity', 'PT1']).groupby('_entity')['PT1'].first().to_dict()
                comp['PT1'] = comp['_entity'].map(entity_to_pt1)
                comp['PT1'] = comp['PT1'].fillna('Unknown').astype(str).str.strip().replace('', 'Unknown')
            else:
                comp['PT1'] = 'Unknown'
            # By PT1 (product type) – use comp so we don't rely on merge
            if 'PT1' in comp.columns:
                pt1_ov = comp.loc[comp['Status'] == 'Overspender'].groupby('PT1', as_index=False)['_excess'].sum()
                pt1_ov = pt1_ov.nlargest(10, '_excess')
                if not pt1_ov.empty:
                    pt1_top10_overspend['labels'] = [str(x).strip() or 'Unknown' for x in pt1_ov['PT1'].tolist()]
                    pt1_top10_overspend['values'] = [float(x) for x in pt1_ov['_excess'].tolist()]
                pt1_un = comp.loc[comp['Status'] == 'Underspender'].groupby('PT1', as_index=False)['_money_left'].sum()
                pt1_un = pt1_un.nlargest(10, '_money_left')
                if not pt1_un.empty:
                    pt1_top10_underspend['labels'] = [str(x).strip() or 'Unknown' for x in pt1_un['PT1'].tolist()]
                    pt1_top10_underspend['values'] = [float(x) for x in pt1_un['_money_left'].tolist()]
            # Price band: need entity -> Cluster from joined_df, then merge for cluster_summary_df names
            agg_dict = {}
            if 'Cluster' in j_merge.columns:
                agg_dict['Cluster'] = ('Cluster', 'first')
            if agg_dict:
                entity_pt1 = j_merge.dropna(subset=['_entity']).groupby('_entity', as_index=False).agg(**agg_dict)
            else:
                entity_pt1 = pd.DataFrame(columns=['_entity'])
            if 'Cluster' not in entity_pt1.columns:
                entity_pt1['Cluster'] = 'All'
            comp_merged = comp.merge(entity_pt1, on='_entity', how='inner')
            if not comp_merged.empty and 'Cluster' in comp_merged.columns:
                cluster_to_name = {}
                if cluster_summary_df is not None and not cluster_summary_df.empty and 'ClusterName' in cluster_summary_df.columns and 'Cluster' in cluster_summary_df.columns:
                    cluster_to_name = dict(zip(cluster_summary_df['Cluster'].astype(str), cluster_summary_df['ClusterName'].astype(str)))
                comp_merged['_price_band'] = comp_merged['Cluster'].astype(str).map(lambda c: cluster_to_name.get(c, c))
                price_ov = comp_merged.loc[comp_merged['Status'] == 'Overspender'].groupby('_price_band', as_index=False)['_excess'].sum()
                price_ov = price_ov.nlargest(10, '_excess')
                if not price_ov.empty:
                    price_top10_overspend['labels'] = [str(x).strip() or 'Unknown' for x in price_ov['_price_band'].tolist()]
                    price_top10_overspend['values'] = [float(x) for x in price_ov['_excess'].tolist()]
                price_un = comp_merged.loc[comp_merged['Status'] == 'Underspender'].groupby('_price_band', as_index=False)['_money_left'].sum()
                price_un = price_un.nlargest(10, '_money_left')
                if not price_un.empty:
                    price_top10_underspend['labels'] = [str(x).strip() or 'Unknown' for x in price_un['_price_band'].tolist()]
                    price_top10_underspend['values'] = [float(x) for x in price_un['_money_left'].tolist()]
    elif (
        'PT1' in comparison_df.columns
        and 'Status' in comparison_df.columns
        and 'Excess_Spend' in comparison_df.columns
        and 'Money_Left_on_Table' in comparison_df.columns
    ):
        # Wholistic mode: comparison_df already has PT1 with "ProductType-ClientName" (e.g. Cameras-BaseballMonkey)
        comp = comparison_df.copy()
        comp['_excess'] = pd.to_numeric(comp['Excess_Spend'], errors='coerce').fillna(0)
        comp['_money_left'] = pd.to_numeric(comp['Money_Left_on_Table'], errors='coerce').fillna(0)
        pt1_ov = comp.loc[comp['Status'] == 'Overspender'].groupby('PT1', as_index=False)['_excess'].sum()
        pt1_ov = pt1_ov.nlargest(10, '_excess')
        if not pt1_ov.empty:
            pt1_top10_overspend['labels'] = [str(x).strip() or 'Unknown' for x in pt1_ov['PT1'].tolist()]
            pt1_top10_overspend['values'] = [float(x) for x in pt1_ov['_excess'].tolist()]
        pt1_un = comp.loc[comp['Status'] == 'Underspender'].groupby('PT1', as_index=False)['_money_left'].sum()
        pt1_un = pt1_un.nlargest(10, '_money_left')
        if not pt1_un.empty:
            pt1_top10_underspend['labels'] = [str(x).strip() or 'Unknown' for x in pt1_un['PT1'].tolist()]
            pt1_top10_underspend['values'] = [float(x) for x in pt1_un['_money_left'].tolist()]
    chart_pt1_price_json = json.dumps({
        'pt1_overspenders': pt1_top10_overspend,
        'pt1_underspenders': pt1_top10_underspend,
        'price_overspenders': price_top10_overspend,
        'price_underspenders': price_top10_underspend,
    })
    chart_pt1_price_json = re.sub(r'(?i)</script>', r'\\u003c\\/script\\u003e', chart_pt1_price_json)
    
    # Calculate COS method distribution
    if 'COS_Method_Used' in comparison_df.columns:
        method_counts = comparison_df['COS_Method_Used'].value_counts()
        method_summary = ", ".join([f"{method}: {count}" for method, count in method_counts.items()])
        logger.info(f"  📊 COS Method Summary: {method_summary}")
    else:
        method_summary = "Mathematical: All"
    
    # Detect "revenue only / zero Ads spend" (LIMITED_FIELDS): all Actual COS are 0%, GA4 revenue used
    all_actual_cos_zero = False
    revenue_only_note_html = ""
    revenue_only_note_extra = ""
    if "Actual_COS" in comparison_df.columns and len(comparison_df) > 0:
        ac = pd.to_numeric(comparison_df["Actual_COS"], errors="coerce")
        all_actual_cos_zero = (ac == 0).all() and ac.notna().any()
    if all_actual_cos_zero:
        revenue_only_note_html = """
        <div style="background: #fef3c7; padding: 12px; border-radius: 8px; margin: 15px 0; border-left: 4px solid #d97706;">
            <p style="margin: 0;"><strong>📌 Revenue data (no Google Ads spend):</strong> For this account, Google Ads spend is unavailable (LIMITED_FIELDS). 
            Actual COS is computed from <strong>GA4 Revenue</strong>; with zero Ads cost, Actual COS is <strong>0%</strong> for all brands. 
            All brands are therefore classified as <strong>Underspenders</strong>. 
            <strong>Money Left on Table</strong> and underspender counts reflect target spend vs. 0% actual—interpret with caution when no Ads spend data is present.</p>
        </div>"""
        revenue_only_note_extra = " When Actual COS is 0% for all brands (GA4 revenue, no Google Ads spend), all brands appear as Underspenders; see note above."
    
    # Data coverage block (when joined_df provided): % Cost > 0, % GA4, n for modeling, spend excluded
    data_coverage_section = ""
    if joined_df is not None and not joined_df.empty:
        n_j = len(joined_df)
        cost_col_j = next((c for c in joined_df.columns if c == 'Cost (USD)' or 'Cost (USD)' in str(c)), None)
        ga4_col_j = next((c for c in joined_df.columns if c == 'GA4 Revenue'), None)
        rev_col_j = next((c for c in joined_df.columns if c == 'Revenue (USD)' or 'Revenue (USD)' in str(c)), None)
        lines_dc = [f"<strong>Data coverage</strong> (raw joined rows: {n_j:,})"]
        if cost_col_j:
            cost_num = pd.to_numeric(joined_df[cost_col_j], errors='coerce').fillna(0)
            n_cost_pos = (cost_num > 0).sum()
            pct_cost = 100.0 * n_cost_pos / n_j if n_j else 0
            lines_dc.append(f"Rows with Cost &gt; 0: {n_cost_pos:,} ({pct_cost:.1f}%)")
        if ga4_col_j:
            ga4_num = pd.to_numeric(joined_df[ga4_col_j], errors='coerce').fillna(0)
            n_ga4 = (ga4_num > 0).sum()
            pct_ga4 = 100.0 * n_ga4 / n_j if n_j else 0
            lines_dc.append(f"Rows with GA4 Revenue &gt; 0: {n_ga4:,} ({pct_ga4:.1f}%)")
        n_ent = len(comparison_df)
        n_exp = (pd.to_numeric(comparison_df.get('Scale_Confidence', pd.Series()), errors='coerce').fillna(0) > 0).sum() if 'Scale_Confidence' in comparison_df.columns else 0
        lines_dc.append(f"Entities in report: {n_ent:,} (with Expected COS: {n_exp:,})")
        if 'n_observations' in comparison_df.columns:
            nobs = pd.to_numeric(comparison_df['n_observations'], errors='coerce').dropna()
            if len(nobs) > 0:
                lines_dc.append(f"n_observations (modeling): mean {nobs.mean():.1f}, min {int(nobs.min())}")
        if unmatched_df is not None and not unmatched_df.empty:
            cost_un = next((c for c in unmatched_df.columns if c == 'Cost (USD)' or 'Cost (USD)' in str(c)), None)
            if cost_un:
                spend_excl = pd.to_numeric(unmatched_df[cost_un], errors='coerce').fillna(0).sum()
                if spend_excl > 0 and cost_col_j:
                    total_spend = pd.to_numeric(joined_df[cost_col_j], errors='coerce').fillna(0).sum()
                    pct_excl = 100.0 * spend_excl / (total_spend + spend_excl) if (total_spend + spend_excl) > 0 else 0
                    lines_dc.append(f"Spend excluded (missing brand): ${spend_excl:,.0f} ({pct_excl:.1f}%)")
        data_coverage_section = '<div id="data-coverage" style="margin: 20px 0; padding: 12px 16px; background: #f0f9ff; border-radius: 8px; border-left: 4px solid #0284c7; font-size: 0.9em;"><p style="margin: 0 0 8px 0;">' + "</p><p style=\"margin: 0 0 4px 0;\">".join(lines_dc) + "</p></div>"
    
    # Ensure COS columns exist (for table and JSON)
    if 'COS_Method_Used' not in comparison_df.columns:
        comparison_df['COS_Method_Used'] = 'Mathematical'
    if 'COS_Confidence_Pct' not in comparison_df.columns:
        comparison_df['COS_Confidence_Pct'] = 100.0
    
    # Build per-brand table server-side so it is always visible (does not depend on JS)
    def _fmt_cos(v):
        if v is None: return 'N/A'
        try:
            x = float(v)
            if np.isnan(x): return 'N/A'
            return f"{x:.2f}%" if x != 0 else "0.00%"
        except (TypeError, ValueError):
            return 'N/A'
    def _roas(v):
        if v is None: return 'N/A'
        try:
            x = float(v)
            if np.isnan(x) or x <= 0: return 'N/A'
            return f"{100/x:.2f}x"
        except (TypeError, ValueError):
            return 'N/A'
    _dash = "—"  # em dash for N/A
    # When Expected COS is 0 or very small but Scale Conf. is high, the model predicts profit-max at minimal spend (don't scale up)
    def _fmt_expected_cos(exp_val, scale_conf=None):
        if exp_val is None or (isinstance(exp_val, float) and np.isnan(exp_val)) or float(exp_val or 0) < 0:
            return _dash, ""
        x = float(exp_val)
        conf = float(scale_conf or 0) if scale_conf is not None else 0
        if x < 0.5 and conf >= 50:
            return "&lt;0.5%", ' title="Model suggests minimal spend (profit-max at very low COS); high confidence."'
        return f"{x:.2f}%" if x != 0 else "0.00%", ""
    def _rel(v):
        if v is None or (isinstance(v, float) and np.isnan(v)): return _dash
        try:
            x = float(v)
            if np.isnan(x): return _dash
            return f"{x:.1f}%" if x <= 100 else f"{x:.0f}%"
        except (TypeError, ValueError): return _dash
    def _headroom(v):
        if v is None or (isinstance(v, float) and np.isnan(v)): return _dash
        try:
            x = float(v)
            if np.isnan(x): return _dash
            return f"{x:+.2f}%" if x != 0 else "0.00%"
        except (TypeError, ValueError): return _dash
    has_client_col = "Client" in comparison_df.columns
    _rows = []
    for _, row in comparison_df.iterrows():
        name = str(row.get('Entity') or row.get('Brand') or row.get('Product Name') or row.get('brand') or 'Unknown')
        status = str(row.get('Status') or 'Unknown')
        sc = 'overspender' if status == 'Overspender' else ('underspender' if status == 'Underspender' else ('efficient-capped' if status == 'Efficient but Capped' else ''))
        actual_s = _fmt_cos(row.get('Actual_COS'))
        exp_val = row.get('Expected_COS')
        scale_conf = row.get('Scale_Confidence') or row.get('COS_Target_Rel')
        if exp_val is not None and pd.notna(exp_val) and float(exp_val or 0) >= 0:
            exp_s, exp_title = _fmt_expected_cos(exp_val, scale_conf)
            exp_s = f'<span{exp_title}>{exp_s}</span>' if exp_title else exp_s
        else:
            exp_s = _dash
        headroom_s = _headroom(row.get('Headroom'))
        conf_s = _rel(row.get('Scale_Confidence') or row.get('COS_Target_Rel'))
        ml_val = row.get('ML_Confidence')
        multi_val = row.get('Multivariate_Confidence')
        ml_s = _rel(float(ml_val) * 100 if ml_val is not None and pd.notna(ml_val) else (0.0 if ml_val == 0 else None))
        multi_s = _rel(float(multi_val) * 100 if multi_val is not None and pd.notna(multi_val) else (0.0 if multi_val == 0 else None))
        # ML levels: per-entity, per-brand, global
        ml_ent_cos = row.get('ML_Optimized_COS')
        ml_ent_rel = float(ml_val) * 100 if ml_val is not None and pd.notna(ml_val) else None
        ml_pb_cos = row.get('ML_Per_Brand_COS')
        ml_pb_rel = row.get('ML_Per_Brand_Rel')
        ml_gl_cos = row.get('ML_Global_COS')
        ml_gl_rel = row.get('ML_Global_Rel')
        ml_ent_cos_s = _rel(ml_ent_cos) if ml_ent_cos is not None and pd.notna(ml_ent_cos) and float(ml_ent_cos) >= 0 else _dash
        ml_ent_rel_s = _rel(ml_ent_rel) if ml_ent_rel is not None and ml_ent_rel >= 0 else _dash
        ml_pb_cos_s = _rel(ml_pb_cos) if ml_pb_cos is not None and pd.notna(ml_pb_cos) and float(ml_pb_cos) >= 0 else _dash
        ml_pb_rel_s = _rel(ml_pb_rel) if ml_pb_rel is not None and pd.notna(ml_pb_rel) and float(ml_pb_rel) >= 0 else _dash
        ml_gl_cos_s = _rel(ml_gl_cos) if ml_gl_cos is not None and pd.notna(ml_gl_cos) and float(ml_gl_cos) >= 0 else _dash
        ml_gl_rel_s = _rel(ml_gl_rel) if ml_gl_rel is not None and pd.notna(ml_gl_rel) and float(ml_gl_rel) >= 0 else _dash
        cells = f'<td>{html.escape(name)}</td><td>{html.escape(status)}</td><td>{actual_s}</td><td>{exp_s}</td><td>{headroom_s}</td><td>{conf_s}</td>'
        if has_client_col:
            client_val = html.escape(str(row.get("Client", "") or ""))
            cells = f'<td>{client_val}</td>' + cells
        _rows.append(f'<tr class="{sc}">{cells}</tr>')
    _ncol = 7 if has_client_col else 6
    _body = "\n".join(_rows) if _rows else f'<tr><td colspan="{_ncol}" style="text-align: center; padding: 20px; color: #999;">No brands/products to display</td></tr>'
    _header = ""
    if has_client_col:
        _header += "<th>Client ↕</th>"
    _header += f"<th>{selection_label} ↕</th><th>Status ↕</th><th>Actual COS ↕</th><th>Expected COS ↕</th><th>Headroom ↕</th><th>Scale Conf. ↕</th>"
    brands_table_html = f'<table class="brands-main-table"><thead><tr>{_header}</tr></thead><tbody>{_body}</tbody></table>'

    # Cluster summary table (when clustering was run)
    cluster_table_html = ""
    if cluster_summary_df is not None and not cluster_summary_df.empty and "ClusterName" in cluster_summary_df.columns:
        def _fmt_cos_c(v):
            if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
            try:
                x = float(v)
                if np.isnan(x): return "—"
                return f"{x:.1f}%" if x <= 100 else f"{x:.0f}%"
            except (TypeError, ValueError): return "—"
        def _headroom_c(v):
            if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
            try:
                x = float(v)
                if np.isnan(x): return "—"
                return f"{x:+.2f}%" if x != 0 else "0.00%"
            except (TypeError, ValueError): return "—"
        def _rel_c(v):
            if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
            try:
                x = float(v)
                if np.isnan(x): return "—"
                return f"{x:.1f}%" if 0 <= x <= 100 else f"{x:.0f}%"
            except (TypeError, ValueError): return "—"
        def _range_s(mn, mx):
            if mn is None or (isinstance(mn, float) and np.isnan(mn)): mn = 0
            if mx is None or (isinstance(mx, float) and np.isnan(mx)): mx = 0
            try:
                a, b = float(mn), float(mx)
                return f"${a:,.0f} – ${b:,.0f}" if a != b else f"${a:,.0f}"
            except (TypeError, ValueError):
                return "—"
        c_rows = []
        for _, row in cluster_summary_df.iterrows():
            name = str(row.get("ClusterName") or row.get("Cluster") or "Unknown").strip() or "Unknown"
            try:
                n_prod = int(pd.to_numeric(row.get("n_products", 0), errors="coerce") or 0)
            except (TypeError, ValueError):
                n_prod = 0
            actual_s = _fmt_cos_c(row.get("Actual_COS")) or "—"
            exp_s = _fmt_cos_c(row.get("Expected_COS")) or "—"
            headroom_s = _headroom_c(row.get("Headroom")) or "—"
            conf_s = _rel_c(row.get("Scale_Confidence")) or "—"
            try:
                spend_s = f"${float(pd.to_numeric(row.get('Total_Spend'), errors='coerce') or 0):,.0f}"
            except (TypeError, ValueError):
                spend_s = "—"
            try:
                rev_s = f"${float(pd.to_numeric(row.get('Total_Revenue'), errors='coerce') or 0):,.0f}"
            except (TypeError, ValueError):
                rev_s = "—"
            spend_range_s = _range_s(row.get("Min_Spend"), row.get("Max_Spend")) or "—"
            rev_range_s = _range_s(row.get("Min_Revenue"), row.get("Max_Revenue")) or "—"
            c_rows.append(f'<tr><td>{html.escape(name)}</td><td>{n_prod}</td><td>{actual_s}</td><td>{exp_s}</td><td>{headroom_s}</td><td>{conf_s}</td><td>{spend_s}</td><td>{rev_s}</td><td>{spend_range_s}</td><td>{rev_range_s}</td></tr>')
        c_body = "\n".join(c_rows) if c_rows else '<tr><td colspan="10" style="text-align: center; padding: 20px; color: #999;">No clusters</td></tr>'
        cluster_table_html = (
            f'<h4 style="margin: 24px 0 12px 0;">📊 Group summary by price band (K-Means)</h4>'
            f'<div style="max-height: 480px; overflow-y: auto; margin-bottom: 16px;">'
            f'<table class="brands-main-table"><thead><tr><th>Group ↕</th><th>n products ↕</th><th>Actual COS ↕</th><th>Expected COS ↕</th><th>Headroom ↕</th><th>Scale Conf. ↕</th><th>Total Spend ↕</th><th>Total Revenue ↕</th><th>Spend range (min–max) ↕</th><th>Revenue range (min–max) ↕</th></tr></thead><tbody>{c_body}</tbody></table>'
            f'</div>'
        )

    # Business Metrics / COS Calculator section (6 metrics as editable inputs; changing them recalculates the table)
    # P2 #16: Optimize for Lifetime is currently off (optimize_for_lifetime=False); AOV/LTV only used when on. To re-enable: wire HTML checkbox and getMetricsFromInputs.
    _bm = business_metrics if business_metrics is not None else {'aov': 200.0, 'ltv': 250.0, 'cogs_pct': 50.0, 'shipping_pct': 12.0, 'processing_pct': 2.9, 'other_pct': 0.0, 'optimize_for_lifetime': False}
    _cogs = float(_bm.get('cogs_pct') or 50) / 100
    _sh = float(_bm.get('shipping_pct') or 12) / 100
    _proc = float(_bm.get('processing_pct') or 2.9) / 100
    _oth = float(_bm.get('other_pct') or 0) / 100
    _te = _cogs + _sh + _proc + _oth
    _target_marginal = max(0.0, (1 - _te) * 100)
    _rb = 1.25  # LTV skipped; fixed revenue basis for Target Paid COS
    _target_paid = max(0.0, ((1 - _te) * _rb) / 2 * 100)
    _v = lambda k, d: str(int(float(_bm.get(k) or d))) if k == 'aov' else f"{float(_bm.get(k) or d):.1f}"
    business_metrics_section = f'''
        <div id="bm-section" style="background: #1e293b; color: #e2e8f0; padding: 16px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #3b82f6;">
            <h4 style="margin: 0 0 12px 0;">🧮 COS Calculator – Business Metrics</h4>
            <p style="margin: 0 0 10px 0; font-size: 0.95em;">Edit these metrics and press <strong>Update table</strong> to refresh COS Target, Target ROAS, and the table. <strong>HTML uses your inputs</strong>; Excel Mathematical uses margin file when available. COS Target and Target ROAS depend on: COGS, Shipping, Processing, Other. LTV is skipped.</p>
            <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 10px 20px; margin: 10px 0;">
                <div><label for="bm-aov"><strong>Average Order Value ($)</strong></label><br/><input type="number" id="bm-aov" value="{_v('aov',200)}" min="1" step="1" style="width:100px;padding:6px;color:#1e293b;" /></div>
                <div><label for="bm-cogs"><strong>Average COGS (%)</strong></label><br/><input type="number" id="bm-cogs" value="{_v('cogs_pct',50)}" min="0" max="100" step="0.1" style="width:100px;padding:6px;color:#1e293b;" /></div>
                <div><label for="bm-shipping"><strong>Average Shipping (%)</strong></label><br/><input type="number" id="bm-shipping" value="{_v('shipping_pct',12)}" min="0" max="100" step="0.1" style="width:100px;padding:6px;color:#1e293b;" /></div>
                <div><label for="bm-processing"><strong>CC / Processing (%)</strong></label><br/><input type="number" id="bm-processing" value="{_v('processing_pct',2.9)}" min="0" max="100" step="0.1" style="width:100px;padding:6px;color:#1e293b;" /></div>
                <div><label for="bm-other"><strong>Other Per-Transaction (%)</strong></label><br/><input type="number" id="bm-other" value="{_v('other_pct',0)}" min="0" max="100" step="0.1" style="width:100px;padding:6px;color:#1e293b;" /></div>
            </div>
            <div style="margin: 12px 0 8px 0; display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
                <button type="button" id="bm-submit" onclick="recalcTable()" style="background:#3b82f6;color:#fff;border:none;padding:10px 20px;border-radius:6px;cursor:pointer;font-weight:600;">Update table</button>
                <span style="font-size: 0.9em; color: #94a3b8;">Applies metrics above to Target Marginal/Paid COS and the table.</span>
            </div>
            <p id="bm-targets" style="margin: 0; font-size: 0.9em;"><strong>Target Marginal COS:</strong> ''' + f'{_target_marginal:.1f}%' + ''' &nbsp;|&nbsp; <strong>Target Paid COS:</strong> ''' + f'{_target_paid:.1f}%' + '''</p>
        </div>'''
    
    # Error log capture: auto-save .txt to Downloads when errors occur; fallback Download/Copy if blocked
    _report_err_script = (
        '    <script>\n'
        'window.__reportLogBasename=' + json.dumps(output_file.stem) + ';\n'
        'window.__reportErrors=[];\n'
        'window.onerror=function(msg,url,line,col,err){window.__reportErrors.push({t:"error",ts:new Date().toISOString(),msg:String(msg),url:url||"",line:line,col:col,stack:(err&&err.stack)||""});if(typeof window.__reportShowLogUI==="function")window.__reportShowLogUI();return false;}\n'
        'window.onunhandledrejection=function(e){window.__reportErrors.push({t:"rejection",ts:new Date().toISOString(),msg:(e.reason&&(e.reason.message||String(e.reason)))||"Promise rejection"});if(typeof window.__reportShowLogUI==="function")window.__reportShowLogUI();}\n'
        'window.__reportGetLogText=function(){var L=["COS Analysis HTML Report - Error Log","Report: "+(window.__reportLogBasename||"unknown")+".html","Logged: "+new Date().toISOString(),"","--- Errors ---"];window.__reportErrors.forEach(function(e){L.push("["+e.ts+"] "+e.t.toUpperCase()+": "+e.msg);if(e.url||e.line!=null||e.col!=null)L.push("  at "+(e.url||"")+(e.line!=null?":"+e.line:"")+(e.col!=null?":"+e.col:""));if(e.stack)L.push(String(e.stack));L.push("");});return L.join("\\n");}\n'
        'window.__reportDoDownload=function(){var b=new Blob([window.__reportGetLogText()],{type:"text/plain;charset=utf-8"});var a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=(window.__reportLogBasename||"report")+"_errors.txt";a.click();URL.revokeObjectURL(a.href);};\n'
        'window.__reportShowLogUI=function(){}\n'
        '    </script>\n'
    )
    
    # COS evolution over time (weekly): dropdown + line chart (Actual vs Target) per entity (brand or product).
    # Uses same selection_label as main table so wording matches (Brand vs Product).
    cos_evolution_section = ""
    if brand_weekly_df is not None and not brand_weekly_df.empty and 'Brand' in brand_weekly_df.columns and 'WeekStr' in brand_weekly_df.columns:
        def _ts_val(v):
            if v is None: return None
            try:
                x = float(v)
                return None if (np.isnan(x) or np.isinf(x)) else x
            except (TypeError, ValueError):
                return None
        # Time series is always by brand; show all brands that have weekly data (no filter by main table entity)
        ts_dropdown_brands = sorted(brand_weekly_df['Brand'].dropna().astype(str).str.strip().unique().tolist())
        brand_time_series = {}
        for b in ts_dropdown_brands:
            d = brand_weekly_df[brand_weekly_df['Brand'].astype(str).str.strip() == b].sort_values('WeekStr')
            brand_time_series[b] = {
                'weeks': d['WeekStr'].astype(str).tolist(),
                'actual': [_ts_val(v) for v in d['Actual_COS']],
                'expected': [_ts_val(v) for v in d['Expected_COS']] if 'Expected_COS' in d.columns else [None] * len(d),
            }
        if not ts_dropdown_brands:
            cos_evolution_section = ""
        else:
            ts_data_json = json.dumps(brand_time_series, default=str)
            ts_data_json = re.sub(r'(?i)</script>', r'\\u003c\\/script\\u003e', ts_data_json)
            ts_dropdown_options = '\n                '.join(
                f'<option value="{html.escape(b)}"{" selected" if i == 0 else ""}>{html.escape(b)}</option>'
                for i, b in enumerate(ts_dropdown_brands)
            )
            cos_evolution_section = f'''
        <div id="cos-evolution-section" style="background: #f8f9fa; padding: 16px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #8b5cf6;">
            <h4 style="margin: 0 0 8px 0;">📈 COS Evolution Over Time (by week)</h4>
            <p style="margin: 0 0 12px 0; font-size: 0.95em;">Select a <strong>brand</strong> to see <strong>Actual COS</strong> vs <strong>Expected COS</strong> per week. Data is aggregated by brand and weekly (Monday–Sunday).</p>
            <div style="margin-bottom: 12px;">
                <label for="ts-brand-select"><strong>Brand:</strong></label>
                <select id="ts-brand-select" style="margin-left: 8px; padding: 6px 10px; min-width: 200px; font-size: 1em;">{ts_dropdown_options}
                </select>
            </div>
            <div style="max-width: 800px;"><canvas id="chart-cos-evolution" width="600" height="300"></canvas></div>
            <script type="application/json" id="ts-data">{ts_data_json}</script>
            <script>
            (function(){{
                var sel = document.getElementById("ts-brand-select");
                var el = document.getElementById("ts-data");
                if (!sel || !el) return;
                var data;
                try {{ data = JSON.parse(el.textContent); }} catch (e) {{ return; }}
                if (typeof Chart === "undefined") return;
                function draw(key) {{
                    var d = key ? data[key] : null;
                    if (window.__cosEvolutionChart) {{ window.__cosEvolutionChart.destroy(); window.__cosEvolutionChart = null; }}
                    if (!d || !d.weeks || d.weeks.length === 0) return;
                    window.__cosEvolutionChart = new Chart(document.getElementById("chart-cos-evolution"), {{
                        type: "line",
                        data: {{
                            labels: d.weeks,
                            datasets: [
                                {{ label: "Actual COS (%)", data: d.actual, borderColor: "rgb(59, 130, 246)", backgroundColor: "rgba(59, 130, 246, 0.1)", fill: false, tension: 0.2, spanGaps: true }},
                                {{ label: "Expected COS (%)", data: d.expected, borderColor: "rgb(234, 179, 8)", backgroundColor: "rgba(234, 179, 8, 0.1)", fill: false, tension: 0.2, spanGaps: true }}
                            ]
                        }},
                        options: {{
                            responsive: true,
                            maintainAspectRatio: true,
                            plugins: {{ legend: {{ display: true }} }},
                            scales: {{ x: {{ title: {{ display: true, text: "Week (start date)" }} }}, y: {{ beginAtZero: true, title: {{ display: true, text: "COS (%)" }} }} }}
                        }}
                    }});
                }}
                sel.addEventListener("change", function() {{ var b = sel.value; if (b) draw(b); else if (window.__cosEvolutionChart) {{ window.__cosEvolutionChart.destroy(); window.__cosEvolutionChart = null; }} }});
                if (sel.value) draw(sel.value);
            }})();
            </script>
        </div>'''

    # Cluster COS evolution over time (weekly): dropdown by ClusterName, same chart structure as brand.
    cluster_evolution_section = ""
    if cluster_weekly_df is not None and not cluster_weekly_df.empty and "ClusterName" in cluster_weekly_df.columns and "WeekStr" in cluster_weekly_df.columns:
        def _ts_val_c(v):
            if v is None: return None
            try:
                x = float(v)
                return None if (np.isnan(x) or np.isinf(x)) else x
            except (TypeError, ValueError):
                return None
        ts_cluster_names = sorted(cluster_weekly_df["ClusterName"].dropna().astype(str).str.strip().unique().tolist())
        cluster_time_series = {}
        for cn in ts_cluster_names:
            d = cluster_weekly_df[cluster_weekly_df["ClusterName"].astype(str).str.strip() == cn].sort_values("WeekStr")
            cluster_time_series[cn] = {
                "weeks": d["WeekStr"].astype(str).tolist(),
                "actual": [_ts_val_c(v) for v in d["Actual_COS"]],
                "expected": [_ts_val_c(v) for v in d["Expected_COS"]] if "Expected_COS" in d.columns else [None] * len(d),
            }
        if ts_cluster_names:
            ts_cluster_json = json.dumps(cluster_time_series, default=str)
            ts_cluster_json = re.sub(r"(?i)</script>", r"\\u003c\\/script\\u003e", ts_cluster_json)
            ts_cluster_options = "\n                ".join(
                f'<option value="{html.escape(cn)}"{ " selected" if i == 0 else ""}>{html.escape(cn)}</option>'
                for i, cn in enumerate(ts_cluster_names)
            )
            cluster_evolution_section = f'''
        <div id="cluster-cos-evolution-section" style="background: #f0fdf4; padding: 16px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #22c55e;">
            <h4 style="margin: 0 0 8px 0;">📈 COS Evolution Over Time by price band (by week)</h4>
            <p style="margin: 0 0 12px 0; font-size: 0.95em;">Select a <strong>price band</strong> to see <strong>Actual COS</strong> vs <strong>Expected COS</strong> per week.</p>
            <div style="margin-bottom: 12px;">
                <label for="ts-cluster-select"><strong>Price band:</strong></label>
                <select id="ts-cluster-select" style="margin-left: 8px; padding: 6px 10px; min-width: 220px; font-size: 1em;">{ts_cluster_options}
                </select>
            </div>
            <div style="max-width: 800px;"><canvas id="chart-cluster-cos-evolution" width="600" height="300"></canvas></div>
            <script type="application/json" id="ts-cluster-data">{ts_cluster_json}</script>
            <script>
            (function(){{
                var sel = document.getElementById("ts-cluster-select");
                var el = document.getElementById("ts-cluster-data");
                if (!sel || !el) return;
                var data;
                try {{ data = JSON.parse(el.textContent); }} catch (e) {{ return; }}
                if (typeof Chart === "undefined") return;
                function draw(key) {{
                    var d = key ? data[key] : null;
                    if (window.__clusterCosChart) {{ window.__clusterCosChart.destroy(); window.__clusterCosChart = null; }}
                    if (!d || !d.weeks || d.weeks.length === 0) return;
                    window.__clusterCosChart = new Chart(document.getElementById("chart-cluster-cos-evolution"), {{
                        type: "line",
                        data: {{
                            labels: d.weeks,
                            datasets: [
                                {{ label: "Actual COS (%)", data: d.actual, borderColor: "rgb(59, 130, 246)", backgroundColor: "rgba(59, 130, 246, 0.1)", fill: false, tension: 0.2, spanGaps: true }},
                                {{ label: "Expected COS (%)", data: d.expected, borderColor: "rgb(234, 179, 8)", backgroundColor: "rgba(234, 179, 8, 0.1)", fill: false, tension: 0.2, spanGaps: true }}
                            ]
                        }},
                        options: {{
                            responsive: true,
                            maintainAspectRatio: true,
                            plugins: {{ legend: {{ display: true }} }},
                            scales: {{ x: {{ title: {{ display: true, text: "Week (start date)" }} }}, y: {{ beginAtZero: true, title: {{ display: true, text: "COS (%)" }} }} }}
                        }}
                    }});
                }}
                sel.addEventListener("change", function() {{ var b = sel.value; if (b) draw(b); else if (window.__clusterCosChart) {{ window.__clusterCosChart.destroy(); window.__clusterCosChart = null; }} }});
                if (sel.value) draw(sel.value);
            }})();
            </script>
        </div>'''

    # Product type (PT1) summary table and evolution chart
    pt1_table_html = ""
    pt1_evolution_section = ""
    if group_pt1_summary_df is not None and not group_pt1_summary_df.empty and "ClusterName" in group_pt1_summary_df.columns:
        def _fmt_cos_pt1(v):
            if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
            try:
                x = float(v)
                if np.isnan(x): return "—"
                return f"{x:.1f}%" if x <= 100 else f"{x:.0f}%"
            except (TypeError, ValueError): return "—"
        def _headroom_pt1(v):
            if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
            try:
                x = float(v)
                if np.isnan(x): return "—"
                return f"{x:+.2f}%" if x != 0 else "0.00%"
            except (TypeError, ValueError): return "—"
        def _rel_pt1(v):
            if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
            try:
                x = float(v)
                if np.isnan(x): return "—"
                return f"{x:.1f}%" if 0 <= x <= 100 else f"{x:.0f}%"
            except (TypeError, ValueError): return "—"
        def _range_pt1(mn, mx):
            if mn is None or (isinstance(mn, float) and np.isnan(mn)): mn = 0
            if mx is None or (isinstance(mx, float) and np.isnan(mx)): mx = 0
            try:
                a, b = float(mn), float(mx)
                return f"${a:,.0f} – ${b:,.0f}" if a != b else f"${a:,.0f}"
            except (TypeError, ValueError):
                return "—"
        p_rows = []
        for _, row in group_pt1_summary_df.iterrows():
            name = str(row.get("ClusterName") or row.get("Cluster") or "Unknown").strip() or "Unknown"
            try:
                n_prod = int(pd.to_numeric(row.get("n_products", 0), errors="coerce") or 0)
            except (TypeError, ValueError):
                n_prod = 0
            actual_s = _fmt_cos_pt1(row.get("Actual_COS")) or "—"
            exp_s = _fmt_cos_pt1(row.get("Expected_COS")) or "—"
            headroom_s = _headroom_pt1(row.get("Headroom")) or "—"
            conf_s = _rel_pt1(row.get("Scale_Confidence")) or "—"
            try:
                spend_s = f"${float(pd.to_numeric(row.get('Total_Spend'), errors='coerce') or 0):,.0f}"
            except (TypeError, ValueError):
                spend_s = "—"
            try:
                rev_s = f"${float(pd.to_numeric(row.get('Total_Revenue'), errors='coerce') or 0):,.0f}"
            except (TypeError, ValueError):
                rev_s = "—"
            spend_range_s = _range_pt1(row.get("Min_Spend"), row.get("Max_Spend")) or "—"
            rev_range_s = _range_pt1(row.get("Min_Revenue"), row.get("Max_Revenue")) or "—"
            p_rows.append(f'<tr><td>{html.escape(name)}</td><td>{n_prod}</td><td>{actual_s}</td><td>{exp_s}</td><td>{headroom_s}</td><td>{conf_s}</td><td>{spend_s}</td><td>{rev_s}</td><td>{spend_range_s}</td><td>{rev_range_s}</td></tr>')
        p_body = "\n".join(p_rows) if p_rows else '<tr><td colspan="10" style="text-align: center; padding: 20px; color: #999;">No product types</td></tr>'
        pt1_table_html = (
            f'<h4 style="margin: 24px 0 12px 0;">📊 Group summary by product type (PT1)</h4>'
            f'<div style="max-height: 480px; overflow-y: auto; margin-bottom: 16px;">'
            f'<table class="brands-main-table"><thead><tr><th>Product type ↕</th><th>n products ↕</th><th>Actual COS ↕</th><th>Expected COS ↕</th><th>Headroom ↕</th><th>Scale Conf. ↕</th><th>Total Spend ↕</th><th>Total Revenue ↕</th><th>Spend range (min–max) ↕</th><th>Revenue range (min–max) ↕</th></tr></thead><tbody>{p_body}</tbody></table>'
            f'</div>'
        )
    if group_pt1_weekly_df is not None and not group_pt1_weekly_df.empty and "ClusterName" in group_pt1_weekly_df.columns and "WeekStr" in group_pt1_weekly_df.columns:
        def _ts_val_pt1(v):
            if v is None: return None
            try:
                x = float(v)
                return None if (np.isnan(x) or np.isinf(x)) else x
            except (TypeError, ValueError):
                return None
        ts_pt1_names = sorted(group_pt1_weekly_df["ClusterName"].dropna().astype(str).str.strip().unique().tolist())
        pt1_time_series = {}
        for cn in ts_pt1_names:
            d = group_pt1_weekly_df[group_pt1_weekly_df["ClusterName"].astype(str).str.strip() == cn].sort_values("WeekStr")
            pt1_time_series[cn] = {
                "weeks": d["WeekStr"].astype(str).tolist(),
                "actual": [_ts_val_pt1(v) for v in d["Actual_COS"]],
                "expected": [_ts_val_pt1(v) for v in d["Expected_COS"]] if "Expected_COS" in d.columns else [None] * len(d),
            }
        if ts_pt1_names:
            ts_pt1_json = json.dumps(pt1_time_series, default=str)
            ts_pt1_json = re.sub(r"(?i)</script>", r"\\u003c\\/script\\u003e", ts_pt1_json)
            ts_pt1_options = "\n                ".join(
                f'<option value="{html.escape(cn)}"{ " selected" if i == 0 else ""}>{html.escape(cn)}</option>'
                for i, cn in enumerate(ts_pt1_names)
            )
            pt1_evolution_section = f'''
        <div id="pt1-cos-evolution-section" style="background: #eff6ff; padding: 16px; border-radius: 8px; margin: 20px 0; border-left: 4px solid #3b82f6;">
            <h4 style="margin: 0 0 8px 0;">📈 COS Evolution Over Time by product type (by week)</h4>
            <p style="margin: 0 0 12px 0; font-size: 0.95em;">Select a <strong>product type (PT1)</strong> to see <strong>Actual COS</strong> vs <strong>Expected COS</strong> per week.</p>
            <div style="margin-bottom: 12px;">
                <label for="ts-pt1-select"><strong>Product type:</strong></label>
                <select id="ts-pt1-select" style="margin-left: 8px; padding: 6px 10px; min-width: 220px; font-size: 1em;">{ts_pt1_options}
                </select>
            </div>
            <div style="max-width: 800px;"><canvas id="chart-pt1-cos-evolution" width="600" height="300"></canvas></div>
            <script type="application/json" id="ts-pt1-data">{ts_pt1_json}</script>
            <script>
            (function(){{
                var sel = document.getElementById("ts-pt1-select");
                var el = document.getElementById("ts-pt1-data");
                if (!sel || !el) return;
                var data;
                try {{ data = JSON.parse(el.textContent); }} catch (e) {{ return; }}
                if (typeof Chart === "undefined") return;
                function draw(key) {{
                    var d = key ? data[key] : null;
                    if (window.__pt1CosChart) {{ window.__pt1CosChart.destroy(); window.__pt1CosChart = null; }}
                    if (!d || !d.weeks || d.weeks.length === 0) return;
                    window.__pt1CosChart = new Chart(document.getElementById("chart-pt1-cos-evolution"), {{
                        type: "line",
                        data: {{
                            labels: d.weeks,
                            datasets: [
                                {{ label: "Actual COS (%)", data: d.actual, borderColor: "rgb(59, 130, 246)", backgroundColor: "rgba(59, 130, 246, 0.1)", fill: false, tension: 0.2, spanGaps: true }},
                                {{ label: "Expected COS (%)", data: d.expected, borderColor: "rgb(234, 179, 8)", backgroundColor: "rgba(234, 179, 8, 0.1)", fill: false, tension: 0.2, spanGaps: true }}
                            ]
                        }},
                        options: {{
                            responsive: true,
                            maintainAspectRatio: true,
                            plugins: {{ legend: {{ display: true }} }},
                            scales: {{ x: {{ title: {{ display: true, text: "Week (start date)" }} }}, y: {{ beginAtZero: true, title: {{ display: true, text: "COS (%)" }} }} }}
                        }}
                    }});
                }}
                sel.addEventListener("change", function() {{ var b = sel.value; if (b) draw(b); else if (window.__pt1CosChart) {{ window.__pt1CosChart.destroy(); window.__pt1CosChart = null; }} }});
                if (sel.value) draw(sel.value);
            }})();
            </script>
        </div>'''

    # Main table section: visible for wholistic (show_main_table), else commented out
    _table_inner = (
        "        <h3>📊 Products / Brands</h3>\n"
        "        <div id=\"how-to-read-table\" style=\"margin-bottom: 20px; padding: 16px 20px; background: #f8fafc; border-radius: 8px; border-left: 4px solid #3b82f6; font-size: 0.9em; color: #334155;\">\n"
        "            <strong>How to read this table</strong>\n"
        "            <p style=\"margin: 10px 0 0 0;\">Each row is a product or brand. Below: what each column means and how to act on Status and Headroom.</p>\n"
        "            <p style=\"margin: 12px 0 4px 0;\"><strong>Columns</strong></p>\n"
        "            <ul style=\"margin: 4px 0 12px 0; padding-left: 20px;\">\n"
        "                <li><strong>Actual COS</strong> — Current cost of sale % (spend / revenue).</li>\n"
        "                <li><strong>Expected COS</strong> — Model prediction: the spend/revenue % you would get if you ran at the model's optimal spend level. <strong>What period?</strong> The same length as your analysis: e.g. if your data is the last 12 months, Expected COS is the COS you'd get if you sustained that optimal spend over a 12‑month period (forward-looking: &quot;if I scale, where would COS be?&quot;, not what the past should have been). From best non-global ML/Multi by confidence (when global would win, we use second-best so products keep a product- or brand-specific signal).</li>\n"
        "                <li><strong>Headroom</strong> — Difference: Expected − Actual. Positive = Actual below Expected (room to scale). Negative = Actual above Expected (overspend).</li>\n"
        "                <li><strong>Scale Conf.</strong> — Reliability of the model used for Expected COS.</li>\n"
        "                <li><strong>&lt;0.5%</strong> — Expected COS shown as &quot;&lt;0.5%&quot; when the value is below 0.5% and Scale Conf. is high: the model predicts profit is maximized at minimal spend (do not scale up). Valid prediction, not missing data.</li>\n"
        "            </ul>\n"
        "            <p style=\"margin: 12px 0 4px 0;\"><strong>Status — what it means and what to do</strong></p>\n"
        "            <ul style=\"margin: 4px 0 12px 0; padding-left: 20px;\">\n"
        "                <li><strong>Overspender</strong> — Actual &gt; Expected COS. <em>Action: reduce spend or improve efficiency.</em></li>\n"
        "                <li><strong>Underspender</strong> — Actual &lt; Expected COS. Room to scale in principle. <em>Action: if Expected COS is not 0% or &lt;0.5%, consider scaling; Expected COS shows where you would land. If Expected COS is &lt;0.5% with high Scale Conf., do not scale up (profit-max at minimal spend).</em></li>\n"
        "                <li><strong>Not Profitable</strong> — Economic ceiling (Target) is 0 or missing (margin/COGS not viable). <em>Action: review margin or exclude from scale decisions.</em></li>\n"
        "            </ul>\n"
        "            <p style=\"margin: 12px 0 4px 0;\"><strong>Headroom — how to read it</strong></p>\n"
        "            <ul style=\"margin: 4px 0 12px 0; padding-left: 20px;\">\n"
        "                <li><strong>Headroom = Expected − Actual</strong> (difference only).</li>\n"
        "                <li><strong>Negative (e.g. −8.83%)</strong> — Actual is above Expected by that many points (overspend). Reduce spend.</li>\n"
        "                <li><strong>Positive (e.g. +6.94%)</strong> — Actual is below Expected by that many points (room to scale). If Expected COS is &lt;0.5% with high Scale Conf., do not scale up (profit-max at minimal spend).</li>\n"
        "            </ul>\n"
        "            <p style=\"margin: 8px 0 0 0; color: #64748b;\"><strong>Expected COS 0% or &lt;0.5% with high Scale Conf.</strong> — Model says profit is maximized at minimal spend (do not scale up). Valid prediction, not missing data.</p>\n"
        "            <p style=\"margin: 8px 0 0 0; display:none;\"><strong>Example:</strong> Actual 8%, Expected 10% → Headroom = 10% − 8% = +2% (room). Actual 12%, Expected 10% → Headroom = −2% (over) (room to scale before hitting ceiling). Action: consider scaling spend; Expected COS shows where you'd land if you scale.</p>\n"
        "        </div>\n"
        "        <div id=\"all-products-table\">" + brands_table_html + "</div>"
    )
    if show_main_table:
        main_table_section = _table_inner
    else:
        main_table_section = "        <!-- COMMENTED OUT: First long table (product/brand granularity) and how-to-read\n" + _table_inner + "\n        -->"

    # Generate HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>COS Analysis Report - {client_label}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 0;
            padding: 20px;
            background: #f5f5f5;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #1a73e8;
            border-bottom: 3px solid #1a73e8;
            padding-bottom: 10px;
        }}
        .summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }}
        .summary-card {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #1a73e8;
        }}
        .summary-card h3 {{
            margin: 0 0 10px 0;
            color: #333;
        }}
        .summary-card .value {{
            font-size: 2em;
            font-weight: bold;
            color: #1a73e8;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background: #1a73e8;
            color: white;
            position: sticky;
            top: 0;
        }}
        tr:hover {{
            background: #f5f5f5;
        }}
        .overspender {{
            color: #d32f2f;
            font-weight: bold;
        }}
        .underspender {{
            color: #388e3c;
            font-weight: bold;
        }}
        .efficient-capped {{
            color: #1976d2;
            font-weight: 500;
        }}
        select {{
            padding: 10px;
            font-size: 16px;
            border: 2px solid #1a73e8;
            border-radius: 4px;
            margin: 10px 0;
        }}
        .controls {{
            background: #e8f0fe;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
        }}
        .controls input {{
            padding: 8px;
            margin: 5px;
            border: 1px solid #ddd;
            border-radius: 4px;
        }}
        .controls input.valid {{
            border-color: #4caf50;
        }}
        .controls input.invalid {{
            border-color: #f44336;
        }}
        th {{
            cursor: pointer;
            user-select: none;
            position: relative;
        }}
        th:hover {{
            background-color: #e9ecef;
        }}
        th::after {{
            content: ' ↕';
            opacity: 0.5;
            font-size: 0.8em;
        }}
        button {{
            transition: background-color 0.3s;
        }}
        button:hover {{
            background-color: #5a6268 !important;
        }}
    </style>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
{_report_err_script}
</head>
<body>
    <div class="container">
        <h1>📊 COS Overspend/Underspend Analysis - {client_label}</h1>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="summary">
            <div class="summary-card">
                <h3>Overspenders</h3>
                <div class="value">{total_overspenders}</div>
            </div>
            <div class="summary-card">
                <h3>Underspenders</h3>
                <div class="value">{total_underspenders}</div>
            </div>
            <div class="summary-card">
                <h3>Money Left on Table</h3>
                <div class="value">${total_money_left:,.2f}</div>
            </div>
            <div class="summary-card">
                <h3>Excess Spend</h3>
                <div class="value">${total_excess_spend:,.2f}</div>
            </div>
            <div class="summary-card">
                <h3>Avg Expected COS</h3>
                <div class="value">{avg_expected_cos_display}</div>
            </div>
        </div>
        
        {data_coverage_section}
        
        <!-- COMMENTED OUT: Top 10 overspenders/underspenders bar charts (product granularity)
        <div id="top10-charts" style="display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin: 24px 0;">
            <div>
                <h4 style="margin: 0 0 12px 0;">Top 10 Overspenders (Excess Spend)</h4>
                <canvas id="chart-overspenders" width="400" height="300"></canvas>
            </div>
            <div>
                <h4 style="margin: 0 0 12px 0;">Top 10 Underspenders (Money Left on Table)</h4>
                <canvas id="chart-underspenders" width="400" height="300"></canvas>
            </div>
        </div>
        <script type="application/json" id="chart-top10-data">{chart_top10_json}</script>
        <script>
        (function(){{
            var el = document.getElementById('chart-top10-data');
            if (!el) return;
            var data;
            try {{ data = JSON.parse(el.textContent); }} catch (e) {{ return; }}
            if (typeof Chart === 'undefined') return;
            if (data.overspenders && data.overspenders.labels && data.overspenders.labels.length > 0) {{
                new Chart(document.getElementById('chart-overspenders'), {{
                    type: 'bar',
                    data: {{
                        labels: data.overspenders.labels,
                        datasets: [{{ label: 'Excess Spend ($)', data: data.overspenders.values, backgroundColor: 'rgba(185, 28, 28, 0.8)', borderColor: 'rgb(185, 28, 28)', borderWidth: 1 }}]
                    }},
                    options: {{
                        indexAxis: 'y',
                        responsive: true,
                        maintainAspectRatio: true,
                        plugins: {{ legend: {{ display: false }} }},
                        scales: {{ x: {{ beginAtZero: true, ticks: {{ callback: function(v) {{ return '$' + Number(v).toLocaleString(); }} }} }} }}
                    }}
                }});
            }}
            if (data.underspenders && data.underspenders.labels && data.underspenders.labels.length > 0) {{
                new Chart(document.getElementById('chart-underspenders'), {{
                    type: 'bar',
                    data: {{
                        labels: data.underspenders.labels,
                        datasets: [{{ label: 'Money Left on Table ($)', data: data.underspenders.values, backgroundColor: 'rgba(21, 128, 61, 0.8)', borderColor: 'rgb(21, 128, 61)', borderWidth: 1 }}]
                    }},
                    options: {{
                        indexAxis: 'y',
                        responsive: true,
                        maintainAspectRatio: true,
                        plugins: {{ legend: {{ display: false }} }},
                        scales: {{ x: {{ beginAtZero: true, ticks: {{ callback: function(v) {{ return '$' + Number(v).toLocaleString(); }} }} }} }}
                    }}
                }});
            }}
        }})();
        </script>
        -->
        
        <div id="top10-pt1-price-charts" style="display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin: 24px 0;">
            <div>
                <h4 style="margin: 0 0 12px 0;">Top 10 Product Types – Overspenders (Excess Spend)</h4>
                <canvas id="chart-pt1-overspenders" width="400" height="300"></canvas>
            </div>
            <div>
                <h4 style="margin: 0 0 12px 0;">Top 10 Product Types – Underspenders (Money Left on Table)</h4>
                <canvas id="chart-pt1-underspenders" width="400" height="300"></canvas>
            </div>
            <div>
                <h4 style="margin: 0 0 12px 0;">Top 10 Price Bands – Overspenders (Excess Spend)</h4>
                <canvas id="chart-price-overspenders" width="400" height="300"></canvas>
            </div>
            <div>
                <h4 style="margin: 0 0 12px 0;">Top 10 Price Bands – Underspenders (Money Left on Table)</h4>
                <canvas id="chart-price-underspenders" width="400" height="300"></canvas>
            </div>
        </div>
        <script type="application/json" id="chart-pt1-price-data">{chart_pt1_price_json}</script>
        <script>
        (function(){{
            var el = document.getElementById('chart-pt1-price-data');
            if (!el) return;
            var data;
            try {{ data = JSON.parse(el.textContent); }} catch (e) {{ return; }}
            if (typeof Chart === 'undefined') return;
            var opts = {{ indexAxis: 'y', responsive: true, maintainAspectRatio: true, plugins: {{ legend: {{ display: false }} }}, scales: {{ x: {{ beginAtZero: true, ticks: {{ callback: function(v) {{ return '$' + Number(v).toLocaleString(); }} }} }} }} }};
            if (data.pt1_overspenders && data.pt1_overspenders.labels && data.pt1_overspenders.labels.length > 0) {{
                new Chart(document.getElementById('chart-pt1-overspenders'), {{ type: 'bar', data: {{ labels: data.pt1_overspenders.labels, datasets: [{{ label: 'Excess Spend ($)', data: data.pt1_overspenders.values, backgroundColor: 'rgba(185, 28, 28, 0.8)', borderColor: 'rgb(185, 28, 28)', borderWidth: 1 }}] }}, options: opts }});
            }}
            if (data.pt1_underspenders && data.pt1_underspenders.labels && data.pt1_underspenders.labels.length > 0) {{
                new Chart(document.getElementById('chart-pt1-underspenders'), {{ type: 'bar', data: {{ labels: data.pt1_underspenders.labels, datasets: [{{ label: 'Money Left on Table ($)', data: data.pt1_underspenders.values, backgroundColor: 'rgba(21, 128, 61, 0.8)', borderColor: 'rgb(21, 128, 61)', borderWidth: 1 }}] }}, options: opts }});
            }}
            if (data.price_overspenders && data.price_overspenders.labels && data.price_overspenders.labels.length > 0) {{
                new Chart(document.getElementById('chart-price-overspenders'), {{ type: 'bar', data: {{ labels: data.price_overspenders.labels, datasets: [{{ label: 'Excess Spend ($)', data: data.price_overspenders.values, backgroundColor: 'rgba(185, 28, 28, 0.8)', borderColor: 'rgb(185, 28, 28)', borderWidth: 1 }}] }}, options: opts }});
            }}
            if (data.price_underspenders && data.price_underspenders.labels && data.price_underspenders.labels.length > 0) {{
                new Chart(document.getElementById('chart-price-underspenders'), {{ type: 'bar', data: {{ labels: data.price_underspenders.labels, datasets: [{{ label: 'Money Left on Table ($)', data: data.price_underspenders.values, backgroundColor: 'rgba(21, 128, 61, 0.8)', borderColor: 'rgb(21, 128, 61)', borderWidth: 1 }}] }}, options: opts }});
            }}
        }})();
        </script>
        
        {revenue_only_note_html}
        <!-- Note about actionable brands and exclusions intentionally omitted in HTML output -->
        
        <!-- COMMENTED OUT: COS evolution over time (time series chart by brand)
        {cos_evolution_section}
        -->
        {cluster_evolution_section}
        {pt1_evolution_section}

        {business_metrics_section}

        <!-- COS Calculation Method explanation intentionally omitted in HTML output -->
        
        {main_table_section}
        
        __ORPHAN_REMOVED__
                <li><strong>Expected COS</strong> — Model prediction: the spend/revenue % you would get if you ran at the model’s optimal spend level. <strong>What period?</strong> The same length as your analysis: e.g. if your data is the last 12 months, Expected COS is the COS you’d get if you sustained that optimal spend over a 12‑month period (forward-looking: &quot;if I scale, where would COS be?&quot;, not what the past should have been). From best non-global ML/Multi by confidence (when global would win, we use second-best so products keep a product- or brand-specific signal).</li>
                <li><strong>Headroom</strong> — Difference: Expected − Actual. Positive = Actual below Expected (room to scale). Negative = Actual above Expected (overspend).</li>
                <li><strong>Scale Conf.</strong> — Reliability of the model used for Expected COS.</li>
                <li><strong>&lt;0.5%</strong> — Expected COS shown as &quot;&lt;0.5%&quot; when the value is below 0.5% and Scale Conf. is high: the model predicts profit is maximized at minimal spend (do not scale up). Valid prediction, not missing data.</li>
            </ul>
            <p style="margin: 12px 0 4px 0;"><strong>Status — what it means and what to do</strong></p>
            <ul style="margin: 4px 0 12px 0; padding-left: 20px;">
                <li><strong>Overspender</strong> — Actual &gt; Expected COS. <em>Action: reduce spend or improve efficiency.</em></li>
                <li><strong>Underspender</strong> — Actual &lt; Expected COS. Room to scale in principle. <em>Action: if Expected COS is not 0% or &lt;0.5%, consider scaling; Expected COS shows where you would land. If Expected COS is &lt;0.5% with high Scale Conf., do not scale up (profit-max at minimal spend).</em></li>
                <li><strong>Not Profitable</strong> — Economic ceiling (Target) is 0 or missing (margin/COGS not viable). <em>Action: review margin or exclude from scale decisions.</em></li>
            </ul>
            <p style="margin: 12px 0 4px 0;"><strong>Headroom — how to read it</strong></p>
            <ul style="margin: 4px 0 12px 0; padding-left: 20px;">
                <li><strong>Headroom = Expected − Actual</strong> (difference only).</li>
                <li><strong>Negative (e.g. −8.83%)</strong> — Actual is above Expected by that many points (overspend). Reduce spend.</li>
                <li><strong>Positive (e.g. +6.94%)</strong> — Actual is below Expected by that many points (room to scale). If Expected COS is &lt;0.5% with high Scale Conf., do not scale up (profit-max at minimal spend).</li>
            </ul>
        <div id="granularity-note"’ style="margin-top: 20px; padding: 12px 16px; background: #f1f5f9; border-radius: 8px; border-left: 4px solid #64748b; font-size: 0.9em;">
            <strong>Economic-first COS Logic</strong>
            <p style="margin: 8px 0 0 0;">• <strong>Expected COS</strong> = model prediction at optimal spend over the <strong>same period as your analysis</strong> (the date range the model was fit on); forward-looking as &quot;where would COS be if I scale?&quot;. Best non-global when global would win; capped by economic ceiling when margin exists. • <strong>Headroom</strong> = Expected − Actual (difference only). • <strong>Scale Conf.</strong> = model reliability. Status uses only Actual vs Expected: <strong>Overspender</strong> = Actual &gt; Expected COS; <strong>Underspender</strong> = Actual &lt; Expected COS. Target COS is not used for status.</p>
        </div>
        {cluster_table_html}
        {pt1_table_html}
        
"""
    
    # Unmatched (missing brand): only in txt/Excel reports, not in HTML
    unmatched_section = ""

    # Build JSON for comparison data: avoid NaN/Inf and </script> which can cause
    # "Unexpected identifier" or invalid JS when embedded. Use application/json + JSON.parse.
    # Drop ML/Multi per-entity, per-brand, and global columns from HTML report (not displayed).
    _json_df = comparison_df.copy()
    for _col in ('ML_Optimized_COS', 'ML_Confidence', 'Multi_Per_Product_COS', 'Multi_Per_Product_Rel',
                 'ML_Per_Brand_COS', 'ML_Per_Brand_Rel', 'Multi_Per_Brand_COS', 'Multi_Per_Brand_Rel',
                 'ML_Global_COS', 'ML_Global_Rel'):
        if _col in _json_df.columns:
            _json_df = _json_df.drop(columns=[_col])
    def _nan_inf_to_none(obj):
        if isinstance(obj, dict):
            return {k: _nan_inf_to_none(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_nan_inf_to_none(x) for x in obj]
        if isinstance(obj, float) and (pd.isna(obj) or np.isinf(obj)):
            return None
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj
    try:
        _recs = _json_df.to_dict(orient='records')
        _recs = _nan_inf_to_none(_recs)
        _json_raw = json.dumps(_recs, default=str)
        # Prevent </script> (any case) from closing the script tag: use JSON-escape form
        # so the HTML parser never sees the raw sequence. \u003c = <, \/ = /, \u003e = >
        comparison_json_str = re.sub(r'(?i)</script>', r'\\u003c\\/script\\u003e', _json_raw)
        comparison_json_str = re.sub(r'\\u003c/(?i:script)>', r'\\u003c\\/script\\u003e', comparison_json_str)
    except Exception as _e:
        logger.warning(f"  ⚠️  Building JSON for HTML report: {_e}; using empty array.")
        comparison_json_str = '[]'
    
    html_content += """
""" + unmatched_section + """
    </div>
    
    <script type="application/json" id="comparison-data">""" + comparison_json_str + """</script>
    <script>
        var comparisonData;
        try {
            comparisonData = JSON.parse(document.getElementById('comparison-data').textContent);
        } catch (e) {
            console.error('Failed to parse comparison data:', e);
            if (window.__reportErrors) { window.__reportErrors.push({t:'error',ts:new Date().toISOString(),msg:'Failed to parse comparison data: '+e.message,url:'',line:null,col:null,stack:(e&&e.stack)||''}); if (typeof window.__reportShowLogUI==='function') window.__reportShowLogUI(); }
            comparisonData = [];
        }
        var isOption3Mode = """ + ('true' if is_option_3_mode else 'false') + """;
        var selectionLabel = isOption3Mode ? 'Brand' : 'Product';
        var selectionLabelLower = isOption3Mode ? 'brand' : 'product';
        function esc(s) { if (s == null) return ''; var t = String(s); return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;'); }
        window.recalcTable = function() { try { if (typeof window.updateTable === 'function') window.updateTable(); } catch (e) { console.error('recalcTable error:', e); if (window.__reportErrors) { window.__reportErrors.push({t:'error',ts:new Date().toISOString(),msg:'recalcTable/updateTable: '+e.message,url:'',line:null,col:null,stack:(e&&e.stack)||''}); if (typeof window.__reportShowLogUI==='function') window.__reportShowLogUI(); } } };
        
        // Business metrics from inputs (for dynamic COS/ROAS)
        function getMetricsFromInputs() {
            var g = function(id, def) { var e = document.getElementById(id); return e ? (e.value != null && e.value !== '' ? e.value : def) : def; };
            return {
                aov: g('bm-aov','200'), cogs_pct: g('bm-cogs','50'),
                shipping_pct: g('bm-shipping','12'), processing_pct: g('bm-processing','2.9'), other_pct: g('bm-other','0'),
                optimize_for_lifetime: false
            };
        }
        function parsePct(v, def) { var n = parseFloat(v); return (isNaN(n) ? def : n) / 100; }
        function parseNum(v, def) { var n = parseFloat(v); return (isNaN(n) ? def : n); }
        function updateBmTargets(bm) {
            var c = parsePct(bm.cogs_pct, 50), sh = parsePct(bm.shipping_pct, 12), pr = parsePct(bm.processing_pct, 2.9), o = parsePct(bm.other_pct, 0);
            var te = c+sh+pr+o, marginal = Math.max(0,(1-te)*100);
            var rb = 1.25;  // LTV skipped; use fixed revenue basis
            var paid = Math.max(0, ((1-te)*rb)/2*100);
            var el = document.getElementById('bm-targets'); if (el) el.innerHTML = '<strong>Target Marginal COS:</strong> '+marginal.toFixed(1)+'% &nbsp;|&nbsp; <strong>Target Paid COS:</strong> '+paid.toFixed(1)+'%';
        }
        function getDataWithComputed(data, bm) {
            return data.map(function(row) {
                var targetCos = (row.Target_COS != null && !isNaN(parseFloat(row.Target_COS))) ? parseFloat(row.Target_COS) : (row.Ideal_COS != null && !isNaN(parseFloat(row.Ideal_COS))) ? parseFloat(row.Ideal_COS) : null;
                var out = Object.assign({}, row);
                out._ideal = targetCos;
                out._targetRoas = (targetCos != null && targetCos > 0) ? (100/targetCos) : null;
                return out;
            });
        }
        // Filter and sort state
        var currentSortColumn = null;
        var currentSortDirection = 'asc';
        
        function filterData() { return comparisonData; }
        
        function sortData(data, column, direction) {
            return data.sort(function(a, b) {
                var aVal, bVal;
                switch(column) {
                    case 'client': aVal = (a.Client != null ? String(a.Client) : '').toLowerCase(); bVal = (b.Client != null ? String(b.Client) : '').toLowerCase(); break;
                    case 'brand': aVal = (a.Entity || a.Brand || a['Product Name'] || a.brand || 'Unknown').toLowerCase(); bVal = (b.Entity || b.Brand || b['Product Name'] || b.brand || 'Unknown').toLowerCase(); break;
                    case 'status': aVal = a.Status || 'Unknown'; bVal = b.Status || 'Unknown'; break;
                    case 'actual_cos': aVal = parseFloat(a.Actual_COS) || 0; bVal = parseFloat(b.Actual_COS) || 0; break;
                    case 'ideal_cos': aVal = (a._ideal!=null) ? a._ideal : (parseFloat(a.Ideal_COS) || 0); bVal = (b._ideal!=null) ? b._ideal : (parseFloat(b.Ideal_COS) || 0); break;
                    case 'current_roas': aVal = (a.Actual_COS!=null && a.Actual_COS>0) ? (100/a.Actual_COS) : 0; bVal = (b.Actual_COS!=null && b.Actual_COS>0) ? (100/b.Actual_COS) : 0; break;
                    case 'target_roas': aVal = a._targetRoas != null ? a._targetRoas : ((a.Ideal_COS!=null && a.Ideal_COS>0) ? (100/a.Ideal_COS) : 0); bVal = b._targetRoas != null ? b._targetRoas : ((b.Ideal_COS!=null && b.Ideal_COS>0) ? (100/b.Ideal_COS) : 0); break;
                    case 'method': aVal = (a.COS_Method_Used || a['COS_Method_Used'] || 'Mathematical').toLowerCase(); bVal = (b.COS_Method_Used || b['COS_Method_Used'] || 'Mathematical').toLowerCase(); break;
                    case 'confidence': aVal = parseFloat(a.COS_Confidence_Pct) || 100.0; bVal = parseFloat(b.COS_Confidence_Pct) || 100.0; break;
                    case 'target_cos': aVal = (a._ideal!=null) ? a._ideal : (parseFloat(a.Target_COS) || parseFloat(a.Ideal_COS) || -1); bVal = (b._ideal!=null) ? b._ideal : (parseFloat(b.Target_COS) || parseFloat(b.Ideal_COS) || -1); break;
                    case 'expected_cos': aVal = parseFloat(a.Expected_COS) || -1; bVal = parseFloat(b.Expected_COS) || -1; break;
                    case 'headroom': aVal = parseFloat(a.Headroom) || -999; bVal = parseFloat(b.Headroom) || -999; break;
                    case 'scale_conf': aVal = parseFloat(a.Scale_Confidence) || parseFloat(a.COS_Target_Rel) || -1; bVal = parseFloat(b.Scale_Confidence) || parseFloat(b.COS_Target_Rel) || -1; break;
                    case 'scale_conf_ml': aVal = (a.ML_Confidence != null && !isNaN(a.ML_Confidence)) ? (parseFloat(a.ML_Confidence) * 100) : -1; bVal = (b.ML_Confidence != null && !isNaN(b.ML_Confidence)) ? (parseFloat(b.ML_Confidence) * 100) : -1; break;
                    case 'scale_conf_multi': aVal = (a.Multivariate_Confidence != null && !isNaN(a.Multivariate_Confidence)) ? (parseFloat(a.Multivariate_Confidence) * 100) : -1; bVal = (b.Multivariate_Confidence != null && !isNaN(b.Multivariate_Confidence)) ? (parseFloat(b.Multivariate_Confidence) * 100) : -1; break;
                    case 'cos_target': aVal = (a._ideal!=null) ? a._ideal : (parseFloat(a.Target_COS) || -1); bVal = (b._ideal!=null) ? b._ideal : (parseFloat(b.Target_COS) || -1); break;
                    case 'cos_target_rel': aVal = parseFloat(a.Scale_Confidence) || parseFloat(a.COS_Target_Rel) || -1; bVal = parseFloat(b.Scale_Confidence) || parseFloat(b.COS_Target_Rel) || -1; break;
                    default: return 0;
                }
                if (aVal < bVal) return direction === 'asc' ? -1 : 1;
                if (aVal > bVal) return direction === 'asc' ? 1 : -1;
                return 0;
            });
        }
        
        function fmtCos(v) { if (v == null || isNaN(parseFloat(v))) return '—'; var x = parseFloat(v); return (x !== 0 ? x.toFixed(2) : '0.00') + '%'; }
        function fmtRel(v) { if (v == null || isNaN(parseFloat(v))) return '—'; var x = parseFloat(v); return x.toFixed(1) + '%'; }
        function renderTable(data) {
            var tableDiv = document.getElementById('all-products-table');
            if (!tableDiv) { console.error('Update table: all-products-table not found'); return; }
            var hasClient = data.length > 0 && data[0].Client !== undefined && data[0].Client !== null;
            var tableHtml = '<table class="brands-main-table"><thead><tr>';
            if (hasClient) tableHtml += '<th onclick="sortTable(\'client\')" style="cursor: pointer;">Client ↕</th>';
            tableHtml += '<th onclick="sortTable(\'brand\')" style="cursor: pointer;">' + selectionLabel + ' ↕</th>' +
                '<th onclick="sortTable(\'status\')" style="cursor: pointer;">Status ↕</th>' +
                '<th onclick="sortTable(\'actual_cos\')" style="cursor: pointer;">Actual COS ↕</th>' +
                '<th onclick="sortTable(\'expected_cos\')" style="cursor: pointer;">Expected COS ↕</th>' +
                '<th onclick="sortTable(\'headroom\')" style="cursor: pointer;">Headroom ↕</th>' +
                '<th onclick="sortTable(\'scale_conf\')" style="cursor: pointer;">Scale Conf. ↕</th>' +
                '</tr></thead><tbody>';
            var colSpan = hasClient ? 7 : 6;
            if (data.length === 0) {
                tableHtml += '<tr><td colspan="'+colSpan+'" style="text-align: center; padding: 20px; color: #999;">No brands/products to display</td></tr>';
            } else {
                data.forEach(function(row) {
                    var clientCell = hasClient ? '<td>'+esc(row.Client != null ? row.Client : '')+'</td>' : '';
                    var brand = row.Entity || row.Brand || row['Product Name'] || row.brand || 'Unknown';
                    var status = row.Status || 'Unknown';
                    var statusClass = status === 'Overspender' ? 'overspender' : status === 'Underspender' ? 'underspender' : status === 'Efficient but Capped' ? 'efficient-capped' : '';
                    var actualCos = (row.Actual_COS != null && !isNaN(row.Actual_COS) && row.Actual_COS !== 0) ? row.Actual_COS.toFixed(2) : (row.Actual_COS === 0 ? '0.00' : 'N/A');
                    var expVal = parseFloat(row.Expected_COS);
                    var expCos = (row.Expected_COS != null && !isNaN(expVal) && expVal >= 0) ? fmtCos(row.Expected_COS) : '—';
                    var headroom = (row.Headroom != null && !isNaN(parseFloat(row.Headroom))) ? (parseFloat(row.Headroom) >= 0 ? '+' : '') + parseFloat(row.Headroom).toFixed(2) + '%' : '—';
                    var confVal = parseFloat(row.Scale_Confidence != null ? row.Scale_Confidence : row.COS_Target_Rel);
                    var scaleConf = (confVal != null && !isNaN(confVal) && confVal >= 0) ? fmtRel(row.Scale_Confidence != null ? row.Scale_Confidence : row.COS_Target_Rel) : '—';
                    tableHtml += '<tr class="'+statusClass+'">'+clientCell+'<td>'+esc(brand)+'</td><td>'+esc(status)+'</td><td>'+esc(actualCos)+(actualCos!=='N/A'?'%':'')+'</td><td>'+esc(expCos)+'</td><td>'+esc(headroom)+'</td><td>'+esc(scaleConf)+'</td></tr>';
                });
            }
            tableHtml += '</tbody></table>';
            tableDiv.innerHTML = tableHtml;
        }
        
        window.sortTable = function(column) {
            if (currentSortColumn === column) { currentSortDirection = currentSortDirection === 'asc' ? 'desc' : 'asc'; } else { currentSortColumn = column; currentSortDirection = 'asc'; }
            var filtered = filterData(), bm = getMetricsFromInputs(), withC = getDataWithComputed(filtered, bm);
            var sorted = sortData(withC, currentSortColumn, currentSortDirection);
            renderTable(sorted);
        };
        
        window.updateTable = function() {
            var bm = getMetricsFromInputs();
            updateBmTargets(bm);
            var filtered = filterData(), withC = getDataWithComputed(filtered, bm);
            if (currentSortColumn) { withC = sortData(withC, currentSortColumn, currentSortDirection); }
            renderTable(withC);
        };
        
        // Wire Update table button (in case inline onclick is blocked or wrong scope)
        (function(){ var b = document.getElementById('bm-submit'); if (b) b.onclick = function() { if (window.recalcTable) window.recalcTable(); }; })();
        // Wire business-metric inputs so Target Marginal/Paid COS update as the user types (and on change) — no need to rely only on Update table
        (function(){ ['bm-aov','bm-cogs','bm-shipping','bm-processing','bm-other'].forEach(function(id){ var e=document.getElementById(id); if(e){ var fn=function(){ updateBmTargets(getMetricsFromInputs()); }; e.addEventListener('input',fn); e.addEventListener('change',fn); } }); })();
        
        window.updateTable();
    </script>
</body>
</html>
"""
    
    # Write file
    output_file.write_text(html_content, encoding='utf-8')
    logger.info(f"  ✅ HTML report saved: {output_file.name}")
    
    return output_file


def generate_statistical_methods_report(
    analysis_results: Dict[str, Any],
    client_label: str = "Unknown",
    output_dir: Optional[Path] = None,
    comparison_df: Optional[pd.DataFrame] = None,
) -> Path:
    """
    Generate statistical methods report documenting all methods applied.
    
    COS in this pipeline is Mathematical only (Target COS = (1 - total_expenses) * 100).
    No comparison with ML, Multivariate, or Hybrid models is performed.
    
    Args:
        analysis_results: Results from analyze_historical_data_for_cos_improvement
        client_label: Client name
        output_dir: Output directory (defaults to REPORTS_DIR)
        comparison_df: Optional DataFrame with Mathematical_COS, Actual_COS, Brand.
            If provided, adds a brief Mathematical vs Actual summary when Actual_COS is available.
    
    Returns:
        Path to generated report file
    """
    if output_dir is None:
        output_dir = REPORTS_DIR
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"{client_label.replace(' ', '_')}_Statistical_Methods_Report_{timestamp}.txt"
    
    logger.info(f"  📄 Generating statistical methods report...")
    
    report_lines = []
    report_lines.append("="*80)
    report_lines.append(f"STATISTICAL METHODS REPORT: {client_label}")
    report_lines.append("="*80)
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    # EDA Results
    if 'eda_results' in analysis_results:
        eda = analysis_results['eda_results']
        report_lines.append("="*80)
        report_lines.append("EXPLORATORY DATA ANALYSIS (EDA)")
        report_lines.append("="*80)
        report_lines.append(f"Total Observations: {eda.get('total_observations', 'N/A')}")
        report_lines.append(f"Number of Brands: {eda.get('brands', 'N/A')}")
        if 'relationship_patterns' in eda:
            r = eda['relationship_patterns'].get('correlation', 0)
            report_lines.append(f"Spend-Revenue Correlation: r={r:.4f}, r²={r**2:.4f}")
        if eda.get('date_range'):
            report_lines.append(f"Date range (modeling): {eda['date_range'][0]} to {eda['date_range'][1]}")
            report_lines.append("  Modeling uses this full range to maximize data; it may be wider than the config when using cached data.")
        if eda.get('n_periods') is not None:
            report_lines.append(f"Unique periods (dates): {eda['n_periods']}")
        report_lines.append("")

        # -----------------------------------------------------------------
        # Revenue calculation explanation
        # -----------------------------------------------------------------
        report_lines.append("Revenue Calculation Logic:")
        report_lines.append("  • For each product/date row, revenue is unified from multiple sources to avoid missing values.")
        report_lines.append("  • Ads Conversion Value (USD) is used as the primary revenue when available.")
        report_lines.append("  • When conversion value is missing or zero, revenue is approximated by multiplying the product price by the number of conversions (Price × Conversions).")
        report_lines.append("  • GA4 revenue is used as an override when GA4 contains matching product/date information; GA4 data does not reduce the dataset size.")
        report_lines.append("  • If revenue is still missing after these steps, it is not estimated; only products/entities with data to calculate Actual COS and/or Target COS are displayed.")
        report_lines.append("  • The column 'Revenue Source' in the joined data indicates which method was used for each row.")
        report_lines.append("")
    
    # -----------------------------------------------------------------
    # HTML TABLE COLUMNS (all columns in the HTML report)
    # -----------------------------------------------------------------
    report_lines.append("="*80)
    report_lines.append("HTML TABLE COLUMNS (all columns displayed in the HTML report)")
    report_lines.append("="*80)
    report_lines.append("")
    report_lines.append("The HTML report displays the following columns. All are documented here for reference.")
    report_lines.append("")
    report_lines.append("  • Product/Brand: Entity label (Product when product-level, Brand when brand-level only)")
    report_lines.append("  • Status: Overspender | Underspender | On Target | Not Profitable (vs COS Target)")
    report_lines.append("  • Actual COS: Spend / Revenue * 100 (unified revenue: Ads Conv Value > Price×Conv > GA4)")
    report_lines.append("")
    report_lines.append("")
    report_lines.append("  • Target COS: Economic ceiling (margin-based, from COGS + shipping + processing + other + desired profit).")
    report_lines.append("    Not blended with models. Used for Status, Excess Spend, Money Left.")
    report_lines.append("  • Expected COS: Model prediction (best ML/Multi). Scale Conf. = reliability of that predictor.")
    report_lines.append("")
    report_lines.append("  Only rows with COS Target Rel > 0 are displayed in the HTML table.")
    report_lines.append("  Products with Revenue below the 5th percentile (of positive revenues) or Actual COS above the 99th percentile are excluded (unreliable). Thresholds are data-driven.")
    report_lines.append("")
    
    # Summary statistics for HTML table columns (when comparison_df provided)
    if comparison_df is not None and not comparison_df.empty:
        report_lines.append("HTML TABLE COLUMN SUMMARY (from comparison data):")
        report_lines.append("-" * 80)
        html_cols = [
            ('Actual_COS', 'Actual COS'),
            ('COS_Target', 'COS Target'),
            ('COS_Target_Rel', 'COS Target Rel'),
        ]
        for col, label in html_cols:
            if col not in comparison_df.columns:
                continue
            s = pd.to_numeric(comparison_df[col], errors='coerce')
            valid = s.dropna()
            if len(valid) == 0:
                report_lines.append(f"  {label}: N/A (no valid values)")
            else:
                non_zero = (valid != 0).sum()
                pct = 100.0 * non_zero / len(comparison_df) if len(comparison_df) > 0 else 0
                # ML_Confidence and Multivariate_Confidence stored 0-1; Rel columns stored 0-100
                scale = 100.0 if col in ('ML_Confidence', 'Multivariate_Confidence') else 1.0
                report_lines.append(f"  {label}: n={len(valid):,}, non-zero={non_zero:,} ({pct:.1f}%), min={valid.min()*scale:.2f}, max={valid.max()*scale:.2f}, mean={valid.mean()*scale:.2f}")
        report_lines.append("")
    
    # Global multivariate model results (if available) — informational only; not used for COS (math only)
    if 'multivariate_model' in analysis_results and analysis_results['multivariate_model']:
        mm = analysis_results['multivariate_model']
        report_lines.append("="*80)
        report_lines.append("GLOBAL PRODUCT-LEVEL MULTIVARIATE MODEL (informational; COS uses Mathematical only)")
        report_lines.append("="*80)
        report_lines.append("")
        best_name = mm.get('best_model_name', 'N/A')
        best_r2 = mm.get('best_model_r2')
        best_mse = mm.get('best_model_mse')
        holdout_r2 = mm.get('holdout_r2')
        holdout_mae = mm.get('holdout_mae')
        overfitting_flag = mm.get('overfitting_flag', False)
        split_type = mm.get('split_type', 'unknown')
        feature_names = mm.get('feature_names', [])
        target_col = mm.get('target_col', 'N/A')
        report_lines.append(f"Selected Model: {best_name}")
        report_lines.append(f"Holdout split: {split_type}")
        if best_r2 is not None:
            report_lines.append(f"Holdout R²: {best_r2:.4f}")
        if best_mse is not None and best_mse != float('inf'):
            report_lines.append(f"Holdout MSE: {best_mse:.2f}")
        if holdout_mae is not None:
            report_lines.append(f"Holdout MAE: {holdout_mae:.2f}")
        report_lines.append(f"Number of features: {len(feature_names)}")
        report_lines.append(f"Target column: {target_col}")
        if overfitting_flag:
            report_lines.append("")
            report_lines.append("  ⚠️  OVERFITTING WARNING: Train R² is much higher than Holdout R².")
            report_lines.append("      Interpret COS recommendations from this model with caution.")
        multi_pb = analysis_results.get('multivariate_cos_per_brand') or {}
        multi_pe = analysis_results.get('multivariate_cos_per_entity') or {}
        if multi_pb:
            report_lines.append(f"Multi Per Brand: {len(multi_pb)} brands with multivariate COS (aggregated by Brand from same model)")
        if multi_pe:
            report_lines.append(f"Multi Per Entity (product): {len(multi_pe)} entities with multivariate COS from same model")
        report_lines.append("")
        # Per-entity (product) multivariate COS and confidence table
        if multi_pe:
            report_lines.append("PER-ENTITY (PRODUCT) MULTIVARIATE COS AND CONFIDENCE:")
            report_lines.append("  Entity = product name (or brand when product-level unavailable). Conf = holdout R² (0–1).")
            report_lines.append("-" * 80)
            report_lines.append(f"{'Entity':<50} {'Multi_COS_%':<12} {'Multi_Conf':<12}")
            report_lines.append("-" * 80)
            for entity, val in sorted(multi_pe.items(), key=lambda x: (x[1][0] if len(x[1]) > 0 else 0)):
                cos_val = val[0] if len(val) > 0 else 0.0
                conf_val = val[1] if len(val) > 1 else (analysis_results.get('multivariate_confidence') or 0.0)
                conf_val = conf_val if isinstance(conf_val, (int, float)) else 0.0
                ent_str = (str(entity) or "")[:48]
                report_lines.append(f"{ent_str:<50} {cos_val:<12.2f} {conf_val:<12.4f}")
            report_lines.append("-" * 80)
            report_lines.append("")
        # Per-brand multivariate COS and confidence table
        if multi_pb:
            report_lines.append("PER-BRAND MULTIVARIATE COS AND CONFIDENCE:")
            report_lines.append("  Aggregated by Brand from same product-level model. Conf = holdout R² (0–1).")
            report_lines.append("-" * 80)
            report_lines.append(f"{'Brand':<50} {'Multi_COS_%':<12} {'Multi_Conf':<12}")
            report_lines.append("-" * 80)
            for brand, val in sorted(multi_pb.items(), key=lambda x: (x[1][0] if len(x[1]) > 0 else 0)):
                cos_val = val[0] if len(val) > 0 else 0.0
                conf_val = val[1] if len(val) > 1 else (analysis_results.get('multivariate_confidence') or 0.0)
                conf_val = conf_val if isinstance(conf_val, (int, float)) else 0.0
                brand_str = (str(brand) or "")[:48]
                report_lines.append(f"{brand_str:<50} {cos_val:<12.2f} {conf_val:<12.4f}")
            report_lines.append("-" * 80)
            report_lines.append("")
        if mm.get('tested_models'):
            report_lines.append("Tested models (Holdout R², Holdout MSE, Train R², Holdout MAE):")
            for tm in mm['tested_models']:
                r2 = tm.get('r2')
                mse = tm.get('mse')
                tr = tm.get('train_r2')
                mae = tm.get('holdout_mae')
                r2_str = f"{r2:.4f}" if r2 is not None else "N/A"
                mse_str = f"{mse:.2f}" if mse is not None else "N/A"
                tr_str = f"{tr:.4f}" if tr is not None else "N/A"
                mae_str = f"{mae:.2f}" if mae is not None else "N/A"
                report_lines.append(f"  • {tm.get('model_name', 'N/A')}: Hld.R²={r2_str}, Hld.MSE={mse_str}, Train.R²={tr_str}, Hld.MAE={mae_str}")
            report_lines.append("")

    # Per-entity ML (per-product when product-level, else per-brand) — ML_Optimized_COS / Scale Conf. ML
    if 'brand_models' in analysis_results:
        bm = analysis_results['brand_models']
        n_entity_ml = len([k for k, m in bm.items() if m.get('best_model')])
        if n_entity_ml > 0:
            report_lines.append("="*80)
            report_lines.append("PER-ENTITY ML MODELS (used for ML_Optimized_COS / Scale Conf. ML)")
            report_lines.append("="*80)
            report_lines.append("  When product-level: one model per product (entity = product name). When brand-level: one per brand.")
            report_lines.append(f"  Entities with ML model: {n_entity_ml}")
            report_lines.append("")
    # Per-brand ML (separate from per-entity) — ML_Per_Brand_COS / ML_Per_Brand_Rel
    if 'brand_level_models' in analysis_results and analysis_results['brand_level_models']:
        blm = analysis_results['brand_level_models']
        report_lines.append("="*80)
        report_lines.append("PER-BRAND ML MODELS (used for ML_Per_Brand_COS / ML_Per_Brand_Rel)")
        report_lines.append("="*80)
        report_lines.append(f"  Brands with model: {len(blm)}")
        report_lines.append("")
    ml_gl_cos = analysis_results.get('ml_global_cos')
    ml_gl_rel = analysis_results.get('ml_global_rel')
    if (ml_gl_cos is not None and float(ml_gl_cos) > 0) or (ml_gl_rel is not None and float(ml_gl_rel) > 0):
        report_lines.append("="*80)
        report_lines.append("GLOBAL ML MODEL (used for ML_Global_COS / ML_Global_Rel)")
        report_lines.append("="*80)
        report_lines.append(f"ML Global COS: {float(ml_gl_cos or 0):.2f}%")
        report_lines.append(f"ML Global Rel (R²×100): {float(ml_gl_rel or 0)*100:.2f}%")
        report_lines.append("")
    
    # Count brands with models
    brands_with_models = 0
    if 'brand_models' in analysis_results:
        brands_with_models = len([b for b, m in analysis_results['brand_models'].items() if m.get('best_model')])
    
    # Brand Models (keyed by entity: product name when product-level, brand when brand-level)
    if 'brand_models' in analysis_results:
        report_lines.append("="*80)
        report_lines.append("SPEND-REVENUE RELATIONSHIP MODELS (per entity: product or brand)")
        report_lines.append("="*80)
        report_lines.append("  When analysis is product-level, each row is a product (entity = product name). When brand-level, each row is a brand.")
        report_lines.append(f"Entities with Selected Models: {brands_with_models}")
        report_lines.append("")
        if brands_with_models == 0:
            n_brands = analysis_results.get('eda_results', {}).get('brands', 'N/A')
            n_obs = analysis_results.get('eda_results', {}).get('total_observations', 'N/A')
            report_lines.append("  ────────────────────────────────────────────────────────────────────────────────")
            report_lines.append("  WHY 0 SELECTED MODELS? (THE JOIN *DID* USE BRANDS)")
            report_lines.append("  ────────────────────────────────────────────────────────────────────────────────")
            report_lines.append("")
            report_lines.append(f"  The join used Option 3 (Date+Brand). Your report shows 'Number of Brands: {n_brands}'")
            report_lines.append(f"  and 'Total Observations: {n_obs}', so Date×Brand aggregation and GA4-by-Brand")
            report_lines.append("  ran correctly. Brands are present in the aggregated data.")
            report_lines.append("")
            report_lines.append("  The reason for 0 selected spend–revenue models is: Spend (Cost from Google Ads)")
            report_lines.append("  is zero or near‑zero in the source. In the Pre‑join EDA, Google Ads 'Cost (USD)'")
            report_lines.append("  and 'Conversion Value (USD)' often show mean 0 and 1 unique value. Option 3")
            report_lines.append("  distributes Ads metrics by (Date, Brand); if Ads Cost is 0, every (Date,Brand)")
            report_lines.append("  gets 0. No spend–revenue relationship can be fitted → 0 selected models.")
            report_lines.append("")
            report_lines.append("  For LIMITED_FIELDS accounts, Actual_COS is still computed from GA4 Revenue when")
            report_lines.append("  Google Ads Conversion Value is zero; brands then appear in the report with 0% Actual_COS.")
            report_lines.append("")
            report_lines.append("  What to check: Pre‑join EDA → Google Ads (Cost (USD), Conversion Value (USD));")
            report_lines.append("  Google Ads query, date range, and Shopping campaign structure; GA4 revenue.")
            report_lines.append("")
        
        for brand, model_results in analysis_results['brand_models'].items():
            report_lines.append(f"\nBRAND: {brand}")
            if model_results.get('best_model'):
                best = model_results['best_model']
                report_lines.append(f"Selected Model: {best['model_type'].upper()} (AIC = {best.get('aic', 'N/A'):.2f})")
                report_lines.append(f"R²: {best.get('r2', 0):.4f}")
            report_lines.append("")
    
    # Reliability Metrics Table
    if 'brand_models' in analysis_results and brands_with_models > 0:
        report_lines.append("")
        report_lines.append("="*80)
        report_lines.append("RELIABILITY METRICS TABLE")
        report_lines.append("="*80)
        report_lines.append("")
        report_lines.append("This table helps assess the reliability of COS calculations for each brand.")
        report_lines.append("Use these metrics to determine confidence in the COS recommendations.")
        report_lines.append("")
        report_lines.append("RELIABILITY SCORING:")
        report_lines.append("  • Reliable (60-100 points): High confidence - R² ≥ 0.50, good sample size, statistically significant")
        report_lines.append("  • Moderate (40-59 points): Medium confidence - R² ≥ 0.30, adequate sample size")
        report_lines.append("  • Low (0-39 points): Low confidence - R² < 0.30 or small sample size")
        report_lines.append("")
        report_lines.append("METRICS EXPLANATION:")
        report_lines.append("  • R² (R-squared): Model fit quality (0-1, higher is better)")
        report_lines.append("    - R² ≥ 0.80: Excellent fit")
        report_lines.append("    - R² ≥ 0.50: Good fit")
        report_lines.append("    - R² ≥ 0.30: Moderate fit")
        report_lines.append("    - R² < 0.30: Poor fit")
        report_lines.append("  • AIC (Akaike Information Criterion): Model selection metric (lower is better)")
        report_lines.append("  • Sample Size (n): Number of observations used for model training")
        report_lines.append("    - n ≥ 20: Excellent (sufficient for robust models)")
        report_lines.append("    - n ≥ 15: Good (adequate for most models)")
        report_lines.append("    - n ≥ 10: Moderate (minimum for reliable models)")
        report_lines.append("    - n ≥ 8: Minimum (acceptable but limited)")
        report_lines.append("  • Reliability Score: Composite score (0-100) based on R², sample size, and statistical significance")
        report_lines.append("")
        report_lines.append("HOW TO EVALUATE:")
        report_lines.append("  • Reliability Score (0–100): R² up to 50 pts (≥0.80→50, ≥0.50→40, ≥0.30→30, ≥0.15→10);")
        report_lines.append("    p-value up to 30 (<0.001→30, <0.01→25, <0.05→20, <0.10→10); n up to 20 (≥20→20, ≥15→15, ≥10→12, ≥8→8).")
        report_lines.append("    Penalty −5 if n<12 and R²>0.90. Category: 60–100=Reliable, 40–59=Moderate, 0–39=Low.")
        report_lines.append("  • Adj.R²: Prefer close to R²; if much lower, model may overfit. Used in the score (min of R², Adj.R²) when available.")
        report_lines.append("  • p-value: <0.05 = statistically significant; <0.01 = strong; <0.001 = very strong.")
        report_lines.append("  • Hld.R² (holdout): >0 = model generalizes to unseen time; <0 or very negative = overfitting or non‑stationarity. Not in the score.")
        report_lines.append("    When Hld.R² < 0, model quality is low. (COS in this pipeline is Mathematical only.)")
        report_lines.append("  • Hld.MAE: Mean absolute error on holdout (same units as revenue). Lower is better; compare to brand’s typical revenue scale.")
        report_lines.append("  • Resid_mean: Ideally ≈0; large |mean| suggests systematic bias.")
        report_lines.append("  • Resid_std: Smaller is better (in revenue units).")
        report_lines.append("  • Resid_skew: |skew|<≈1 ≈ symmetric; |skew|>1–2 suggests asymmetry or outliers.")
        report_lines.append("  • Norm_p / Norm_reject: p<0.05 (reject=Yes) = residuals not normal; can flag outliers or misspecification.")
        report_lines.append("  • Mathematical (when used): Reliability 0–100 from input quality: margin present→85, COGS override (margin missing)→70, fallback 50% COGS→55. Not from a fitted model.")
        report_lines.append("")
        
        # Collect all brands with models for sorting
        reliability_data = []
        for brand, model_results in analysis_results['brand_models'].items():
            if model_results.get('best_model'):
                best = model_results['best_model']
                model_type = best.get('model_type', 'N/A').upper()
                r2 = best.get('r2', 0)
                aic = best.get('aic', float('inf'))
                
                # Get sample size from model_results
                sample_size = model_results.get('sample_size', 0)
                if sample_size == 0:
                    # Fallback: try to estimate from all_models if available
                    if 'all_models' in model_results and len(model_results['all_models']) > 0:
                        # Sample size should be consistent across all models
                        # We can't directly get it, so use a reasonable estimate
                        sample_size = 10  # Default estimate (minimum for model validation)
                    else:
                        sample_size = 10  # Default estimate
                
                # Calculate reliability score (with adj_r2 when available)
                p_value = best.get('p_value', None)
                adj_r2 = best.get('adj_r2', None)
                reliability_score, reliability_category = calculate_model_reliability_score(
                    r2, p_value, sample_size, adj_r2=adj_r2
                )
                
                reliability_data.append({
                    'brand': brand,
                    'model_type': model_type,
                    'r2': r2,
                    'adj_r2': adj_r2,
                    'aic': aic,
                    'p_value': p_value,
                    'sample_size': sample_size,
                    'reliability_score': reliability_score,
                    'category': reliability_category,
                    'holdout_r2': best.get('holdout_r2'),
                    'holdout_mae': best.get('holdout_mae'),
                    'residual_mean': best.get('residual_mean'),
                    'residual_std': best.get('residual_std'),
                    'residual_skew': best.get('residual_skew'),
                    'normality_p': best.get('normality_p'),
                    'normality_reject': best.get('normality_reject'),
                })
        
        # Sort by reliability score (descending) for better readability
        reliability_data.sort(key=lambda x: x['reliability_score'], reverse=True)
        
        # Main reliability table (extended with Adj.R², p-value, Holdout R², Holdout MAE)
        report_lines.append("  • Adj.R²: Adjusted R²; p-value: F-test (linear from regression, nonlinear from R²); Hld.R²/MAE: time-based holdout when n≥10.")
        report_lines.append("")
        report_lines.append("-" * 160)
        report_lines.append(f"{'Brand':<28} {'Model':<14} {'R²':<7} {'Adj.R²':<7} {'p-value':<8} {'AIC':<10} {'n':<5} {'Score':<6} {'Cat':<14} {'Hld.R²':<8} {'Hld.MAE':<8}")
        report_lines.append("-" * 165)
        
        for data in reliability_data:
            brand_name = (data['brand'] or '')[:26]
            model_type = (data['model_type'] or '')[:12]
            r2_str = f"{data['r2']:.4f}" if isinstance(data['r2'], (int, float)) else "N/A"
            adj = data.get('adj_r2')
            adj_str = f"{adj:.4f}" if isinstance(adj, (int, float)) and not np.isnan(adj) else "—"
            pv = data.get('p_value')
            pv_str = f"{pv:.4f}" if isinstance(pv, (int, float)) and pv is not None and not np.isnan(pv) else "—"
            aic_str = f"{data['aic']:.2f}" if isinstance(data['aic'], (int, float)) and data['aic'] != float('inf') else "N/A"
            try:
                sample_str = str(int(data['sample_size']))
            except (TypeError, ValueError):
                sample_str = "N/A"
            score_str = f"{data['reliability_score']:.1f}"
            category_str = (data['category'] or '')[:6]
            hr2 = data.get('holdout_r2')
            if hr2 is not None and isinstance(hr2, (int, float)) and hr2 < 0:
                category_str = (category_str + " Hld<0").strip()
            adj = data.get('adj_r2')
            if adj is not None and isinstance(adj, (int, float)) and not np.isnan(adj) and adj <= 0:
                category_str = (category_str + " Adj≤0").strip()
            # P2 #24: No holdout (n<10) when Hld.R²/Hld.MAE omitted
            n_val = data.get('sample_size') or 0
            if (hr2 is None and data.get('holdout_mae') is None) and n_val < 10:
                category_str = (category_str + " NoHld").strip()
            category_str = category_str[:14]
            hr2_str = f"{hr2:.4f}" if isinstance(hr2, (int, float)) and hr2 is not None else "—"
            hmae = data.get('holdout_mae')
            hmae_str = f"{hmae:.2f}" if isinstance(hmae, (int, float)) and hmae is not None else "—"
            report_lines.append(f"{brand_name:<28} {model_type:<14} {r2_str:<7} {adj_str:<7} {pv_str:<8} {aic_str:<10} {sample_str:<5} {score_str:<6} {category_str:<14} {hr2_str:<8} {hmae_str:<8}")
        
        report_lines.append("-" * 160)
        report_lines.append("")
        
        # RESIDUAL CHECKS
        report_lines.append("RESIDUAL CHECKS (on training/fit data):")
        report_lines.append("  mean=residual mean, std=residual std, skew=residual skewness; normality: Shapiro p-value, reject=True if p<0.05.")
        report_lines.append("-" * 100)
        report_lines.append(f"{'Brand':<28} {'Resid_mean':<12} {'Resid_std':<12} {'Resid_skew':<10} {'Norm_p':<10} {'Norm_reject':<10}")
        report_lines.append("-" * 100)
        for data in reliability_data:
            brand_name = (data['brand'] or '')[:26]
            rm = data.get('residual_mean')
            rm_str = f"{rm:.4f}" if isinstance(rm, (int, float)) else "—"
            rstd = data.get('residual_std')
            rstd_str = f"{rstd:.4f}" if isinstance(rstd, (int, float)) else "—"
            rsk = data.get('residual_skew')
            rsk_str = f"{rsk:.3f}" if isinstance(rsk, (int, float)) and not (isinstance(rsk, float) and np.isnan(rsk)) else "—"
            np_ = data.get('normality_p')
            np_str = f"{np_:.4f}" if isinstance(np_, (int, float)) and np_ is not None else "—"
            nrej = data.get('normality_reject')
            nrej_str = "Yes" if nrej is True else ("No" if nrej is False else "—")
            report_lines.append(f"{brand_name:<28} {rm_str:<12} {rstd_str:<12} {rsk_str:<10} {np_str:<10} {nrej_str:<10}")
        report_lines.append("-" * 100)
        report_lines.append("")
        
        # Summary statistics
        if reliability_data:
            scores = [d['reliability_score'] for d in reliability_data if isinstance(d['reliability_score'], (int, float))]
            r2_values = [d['r2'] for d in reliability_data if isinstance(d['r2'], (int, float))]
            
            report_lines.append("SUMMARY STATISTICS:")
            report_lines.append(f"  • Total Brands with Models: {len(reliability_data)}")
            if scores:
                report_lines.append(f"  • Average Reliability Score: {np.mean(scores):.1f}")
                report_lines.append(f"  • Median Reliability Score: {np.median(scores):.1f}")
                report_lines.append(f"  • Min Reliability Score: {min(scores):.1f}")
                report_lines.append(f"  • Max Reliability Score: {max(scores):.1f}")
            if r2_values:
                report_lines.append(f"  • Average R²: {np.mean(r2_values):.4f}")
                report_lines.append(f"  • Median R²: {np.median(r2_values):.4f}")
                report_lines.append(f"  • Min R²: {min(r2_values):.4f}")
                report_lines.append(f"  • Max R²: {max(r2_values):.4f}")
            
            # Count by category
            category_counts = {}
            for d in reliability_data:
                cat = d['category']
                category_counts[cat] = category_counts.get(cat, 0) + 1
            
            report_lines.append("")
            report_lines.append("RELIABILITY DISTRIBUTION:")
            for cat in ['Reliable', 'Moderate', 'Low']:
                count = category_counts.get(cat, 0)
                pct = (count / len(reliability_data)) * 100 if reliability_data else 0
                report_lines.append(f"  • {cat}: {count} brands ({pct:.1f}%)")
            report_lines.append("")
        else:
            report_lines.append("No reliability metrics available (no brands with valid models).")
            report_lines.append("")
        
        # RELIABILITY IMPROVEMENT RECOMMENDATIONS AND NOTES
        report_lines.append("="*80)
        report_lines.append("RELIABILITY IMPROVEMENT RECOMMENDATIONS AND NOTES")
        report_lines.append("="*80)
        report_lines.append("")
        report_lines.append("  • P-value: Linear from linregress; quadratic and nonlinear from F-test (R², n, p).")
        report_lines.append("    Used in the 'Statistical significance' component (up to 30 points) of the reliability score.")
        report_lines.append("  • Adjusted R²: 1 - (1-R²)(n-1)/(n-p-1); used in reliability when lower than R² to reduce overfitting reward.")
        report_lines.append("    When Adj.R² ≤ 0: 'Adj≤0' in Cat. (COS in this pipeline is Mathematical only; no ML/Hybrid selection.)")
        report_lines.append("  • COS in this pipeline: Mathematical only. Target COS = (1 - total_expenses) * 100 from margin/COGS.")
        report_lines.append("    No ML-Optimized, Multivariate, or Hybrid method selection is performed.")
        eda = analysis_results.get('eda_results', {})
        report_lines.append("  • Seasonality: prepare_historical_data adds month, month_sin, month_cos (Fourier), and")
        report_lines.append("    revenue_deseason/spend_deseason. Deseasonalized series are used when all values > 0.")
        if eda.get('date_range'):
            report_lines.append(f"    Date range: {eda['date_range'][0]} to {eda['date_range'][1]}.")
        report_lines.append("  • Modeling uses the full date range available in the joined data to maximize data; it may be wider than the config when using cached data.")
        report_lines.append("    (P2 #22) Modeling start can be earlier than the current fetch window when using cached joined data (extended by joined/cache pipeline).")
        report_lines.append("  • Time-based holdout: When n≥10 and Date available, 80/20 train/test; Hld.R² and Hld.MAE in table. When n<10: no holdout (Hld.R²/MAE omitted; 'NoHld' in Cat).")
        report_lines.append("  • Multivariate model (informational only): not used for COS in this pipeline; COS is Mathematical only.")
        report_lines.append("  • Overfitting: Validation rejects n<5 & R²>0.95. Penalty of 5 when n<12 and R²>0.90.")
        report_lines.append("    If n<12 and R²>0.90: Mathematical-only (no valid model for ML/Hybrid).")
        overfit_review = [d for d in reliability_data if (d.get('sample_size') or 0) < 12 and isinstance(d.get('r2'), (int, float)) and d['r2'] > 0.85] if reliability_data else []
        if overfit_review:
            report_lines.append("    Brands to review (n<12 and R²>0.85) — Mathematical-only due to small n and very high R²:")
            for d in overfit_review:
                report_lines.append(f"      - {d['brand']} (n={int(d.get('sample_size', 0))}, R²={d['r2']:.2f})")
        report_lines.append("  • Residuals: mean, std, skew, and Shapiro normality (p, reject) reported in RESIDUAL CHECKS table.")
        # P2 #23: Caution for high |Resid_skew| or Norm_reject
        caution_review = [d for d in (reliability_data or []) if d.get('normality_reject') is True or (isinstance(d.get('residual_skew'), (int, float)) and abs(d['residual_skew']) > 2)]
        if caution_review:
            report_lines.append("    Brands to review (residual Caution: Norm_reject or |Resid_skew|>2):")
            for d in caution_review[:15]:
                rsk = d.get('residual_skew')
                rsk_str = f"{rsk:.2f}" if isinstance(rsk, (int, float)) else "—"
                report_lines.append(f"      - {d['brand']} (Resid_skew={rsk_str}, Norm_reject={d.get('normality_reject', False)})")
        report_lines.append("")
        logger.info("  📋 Reliability: p_value (all models), adj_r2, holdout, residuals, seasonality in report.")
    
    # MATHEMATICAL vs ACTUAL (math-only COS; no ML/Multivariate/Hybrid comparison)
    if comparison_df is not None and not comparison_df.empty:
        has_math = 'Mathematical_COS' in comparison_df.columns and 'Actual_COS' in comparison_df.columns
        brand_col = 'Brand' if 'Brand' in comparison_df.columns else ('Entity' if 'Entity' in comparison_df.columns else None)
        if has_math and brand_col:
            ac = pd.to_numeric(comparison_df['Actual_COS'], errors='coerce')
            valid = ac.notna() & (ac > 0)
            n_valid = int(valid.sum())
            n_with_cos = int(ac.notna().sum())
            if n_valid > 0:
                df = comparison_df.loc[valid].copy()
                df['_ac'] = pd.to_numeric(df['Actual_COS'], errors='coerce')
                df['MAE_math'] = (pd.to_numeric(df['Mathematical_COS'], errors='coerce').fillna(0) - df['_ac']).abs()
                m = df['MAE_math']
                report_lines.append("")
                report_lines.append("="*80)
                report_lines.append("MATHEMATICAL COS vs ACTUAL COS (math-only pipeline)")
                report_lines.append("="*80)
                report_lines.append("")
                report_lines.append("  COS in this pipeline is Mathematical only (no ML, Multivariate, or Hybrid).")
                report_lines.append("  This section shows how close the Mathematical target is to Actual_COS (observed spend/revenue).")
                report_lines.append("")
                report_lines.append(f"  Brands with valid Actual_COS: {n_valid} (of {len(comparison_df)})")
                report_lines.append("")
                report_lines.append("  Mathematical (Target COS):")
                report_lines.append(f"     Mean |error| (pp): {m.mean():.2f}")
                report_lines.append(f"     Median |error| (pp): {m.median():.2f}")
                report_lines.append(f"     % within 5 pp of Actual: {(m <= 5).sum() / len(m) * 100:.1f}%")
                report_lines.append(f"     % within 10 pp of Actual: {(m <= 10).sum() / len(m) * 100:.1f}%")
                report_lines.append(f"     % within 20 pp of Actual: {(m <= 20).sum() / len(m) * 100:.1f}%")
                report_lines.append("")
            else:
                report_lines.append("")
                report_lines.append("="*80)
                report_lines.append("MATHEMATICAL COS vs ACTUAL COS (math-only pipeline)")
                report_lines.append("="*80)
                report_lines.append("")
                if n_with_cos > 0:
                    report_lines.append("  Actual_COS was computed for {} brand(s) (e.g. from GA4 Revenue fallback when Google Ads"
                        " Conversion Value is zero). All values are 0% because Google Ads Cost is zero for this account."
                        " Mathematical vs Actual comparison is not computed.".format(n_with_cos))
                else:
                    report_lines.append("  Not computed: no brands with valid Actual_COS (need non-zero spend and revenue).")
                report_lines.append("")
    
    # When no EDA and no models: explain likely cause (empty historical, missing spend/revenue)
    if 'eda_results' not in analysis_results:
        report_lines.append("")
        report_lines.append("="*80)
        report_lines.append("NO EDA OR SPEND–REVENUE MODELS")
        report_lines.append("="*80)
        report_lines.append("")
        report_lines.append("  No exploratory data analysis or spend–revenue models were produced.")
        report_lines.append("  Common causes:")
        report_lines.append("  • Historical data was empty (0 rows with valid Brand+Date). This can happen when")
        report_lines.append("    the joined/aggregated data has no usable brand (e.g. all-null brand from a bad")
        report_lines.append("    or stale joined cache). See Console for \"Prepared 0 rows for modeling\" and")
        report_lines.append("    \"Brand column 'brand' has no non-null values\".")
        report_lines.append("  • Spend or revenue columns could not be identified in the prepared data.")
        report_lines.append("  Re-run after invalidating the joined cache (or ensure a fresh Option 3 join)")
        report_lines.append("  so that GMC brand is carried through. See Pre-Join EDA and Console Log for details.")
        report_lines.append("")
    
    # ROOT CAUSE when Brands with Selected Models = 0: zero spend/revenue in source (Ads)
    if brands_with_models == 0:
        report_lines.append("")
        report_lines.append("="*80)
        report_lines.append("ROOT CAUSE: ZERO SPEND / REVENUE IN SOURCE (leads to empty models)")
        report_lines.append("="*80)
        report_lines.append("")
        report_lines.append("  Brands with Selected Models = 0 and Spend–Revenue Correlation r ≈ 0. The usual cause is")
        report_lines.append("  zero or near-zero Cost (USD) and Conversion Value (USD) in the Google Ads source.")
        report_lines.append("")
        report_lines.append("  • Check the Pre-join EDA (section 2. GOOGLE ADS): if 'Cost (USD)' and 'Conversion Value")
        report_lines.append("    (USD)' show all zeros (mean 0, unique 1), the COS pipeline cannot fit spend–revenue")
        report_lines.append("    models. Option 3 (Date+Brand) uses Ads for spend; if Ads has no spend, you get N/A.")
        report_lines.append("  • For LIMITED_FIELDS accounts, Actual_COS is still computed from GA4 Revenue when")
        report_lines.append("    Google Ads Conversion Value is zero; brands appear in the report with 0% Actual_COS.")
        report_lines.append("  • Next steps: (1) Verify the Google Ads account has Shopping spend in the date range;")
        report_lines.append("    (2) Ensure the API returns cost_micros and conversions_value (see GAQL and Console);")
        report_lines.append("    (3) Use --cache to try cached data that had non-zero Ads, or run with fresh fetch")
        report_lines.append("    (default) after confirming the Ads query and date range. Product Title with 1 unique")
        report_lines.append("    is OK; the blocker for fitting models is zero spend/revenue from Google Ads.")
        report_lines.append("")
    
    # NO VALID MODEL and N/A ACTUAL COS (always in txt report)
    report_lines.append("")
    report_lines.append("="*80)
    report_lines.append("NO VALID MODEL AND N/A ACTUAL COS")
    report_lines.append("="*80)
    report_lines.append("")
    report_lines.append("  • No valid model: Brands with no selected spend–revenue model use Mathematical COS only. They appear")
    report_lines.append("    in the Excel COS Analysis sheet and in this Statistical Methods report.")
    report_lines.append("  • N/A Actual COS: Zero revenue or missing spend/revenue; Actual_COS cannot be computed (NaN). They appear")
    report_lines.append("    in the Excel COS Analysis sheet and in the Console Log; they are excluded from the HTML report main table.")
    report_lines.append("    Note: For LIMITED_FIELDS accounts, Actual_COS is computed from GA4 Revenue (even when Google Ads Cost=0),")
    report_lines.append("    so brands may have Actual_COS = 0% (not N/A) and appear in the HTML report.")
    report_lines.append("  • No brand = rows with missing/empty brand; included in main analysis as 'No brand' (modeled, COS, oversend/underspend).")
    report_lines.append("  • Revenue column: After joining, a unified revenue value is created: it uses Google Ads Conversion Value (USD) when available; if")
    report_lines.append("    that value is missing or zero, revenue is estimated by multiplying the product price from GMC (price.value) by the number")
    report_lines.append("    of conversions from Google Ads. For product/date combinations present in the GA4 dataset, this unified revenue is overridden")
    report_lines.append("    by the GA4 revenue. GA4 is not joined directly, so the dataset size remains unchanged.")
    report_lines.append("")
    # P2 #18–19: Brands with no model summary; brands with n<8
    report_lines.append("  • Mathematical-only (no valid model): brands that use Mathematical because no spend–revenue model was")
    report_lines.append("    selected. Common reasons: R²<0.15, n<8, slope rejected, Adj.R²≤0. See RELIABILITY IMPROVEMENT RECOMMENDATIONS.")
    eda = analysis_results.get('eda_results', {})
    ss = eda.get('sample_sizes', {})
    n_lt_8 = ss.get('brands_with_n_lt_8', 0)
    list_lt_8 = ss.get('brands_with_n_lt_8_list', [])
    detail_lt_8 = ss.get('brands_with_n_lt_8_detail', [])
    if n_lt_8 and n_lt_8 > 0:
        names_part = ', '.join(str(b) for b in list_lt_8[:20]) + ('...' if len(list_lt_8) > 20 else '')
        if detail_lt_8:
            examples = ', '.join(f"{b} (n={n})" for b, n in detail_lt_8[:10])
            report_lines.append(f"  • Brands with n<8 (excluded from model testing): {n_lt_8}. Examples: {examples}{'...' if len(detail_lt_8) > 10 else ''}")
        else:
            report_lines.append(f"  • Brands with n<8 (excluded from model testing): {n_lt_8}. Names: {names_part}")
    report_lines.append("")
    
    # output_file.write_text("\n".join(report_lines), encoding='utf-8')
    # logger.info(f"  ✅ Statistical methods report saved: {output_file.name}")
    return output_file


# ---------------------------------------------------------------------------
# TARGET COS COLUMNS (available in comparison_df / pipeline in general)
# ---------------------------------------------------------------------------
# Mathematical:  Mathematical_COS         – from margin/COGS formula (1 - total_expenses)*100
# ML has three levels:
#   Per-entity (per-product or per-brand): ML_Optimized_COS, ML_Confidence, ML_Method
#       – from brand_models[entity]: one spend-revenue model per product (or per brand when brand-level)
#   Per-brand:  ML_Per_Brand_COS, ML_Per_Brand_Rel – from brand_level_models[brand]
#   Global:     ML_Global_COS, ML_Global_Rel – single model on all data
# Multivariate: Multivariate_Optimized_COS – from global multivariate model (when enabled)
#                Multivariate_Confidence  – multivariate R²
# Hybrid:       Hybrid_COS               – weighted blend of Math + ML or Math + Multivariate
# Chosen:       Ideal_COS                – selected target (Math, ML, or Hybrid)
#                COS_Method_Used          – 'Mathematical' | 'ML (Linear)' | 'Hybrid (Math + ML)' | etc.
#                COS_Confidence_Pct        – reliability of chosen method (0–100)
#                Low_Holdout_Flag         – True when holdout R² is low / overfitting caution
# ---------------------------------------------------------------------------


def compute_comparison_df_with_ideal_cos(
    aggregated_df: pd.DataFrame,
    margin_data: pd.DataFrame,
    business_metrics: Dict[str, Any],
    analysis_results: Dict[str, Any],
    client_label: str = "Unknown",
) -> pd.DataFrame:
    """Merge margin, compute Mathematical/ML/Hybrid/Ideal COS. Prefers ML when more reliable (R²≥0.30). Returns comparison_df."""
    _lab = 'Entity' if 'Entity' in aggregated_df.columns else 'Brand'
    logger.info(f"  📊 Aggregated DataFrame info:")
    logger.info(f"     • Rows: {len(aggregated_df)}")
    logger.info(f"     • Columns: {list(aggregated_df.columns)[:15]}")
    if _lab in aggregated_df.columns:
        logger.info(f"     • Entities: {aggregated_df[_lab].nunique()}")
        logger.info(f"     • Sample: {aggregated_df[_lab].head(3).tolist()}")

    # When margin file is missing, still use business_metrics (e.g. cos_business_metrics.json COGS%) so Target COS and HTML table are non-empty.
    use_business_metrics_fallback = (
        margin_data.empty
        and business_metrics
        and business_metrics.get('cogs_pct') is not None
        and 'Brand' in aggregated_df.columns
    )
    if (not margin_data.empty and 'Brand' in aggregated_df.columns) or use_business_metrics_fallback:
        if margin_data.empty and use_business_metrics_fallback:
            comparison_df = aggregated_df.copy()
            comparison_df['Margin_Pct'] = np.nan
            logger.info(f"  ✅ No margin file; using business_metrics COGS for Target COS (Mathematical_COS)")
        elif 'Margin_Pct' not in margin_data.columns:
            logger.error(f"  ❌ margin_data missing 'Margin_Pct' column")
            comparison_df = aggregated_df.copy()
            comparison_df['Margin_Pct'] = np.nan
            comparison_df['Ideal_COS'] = 0
            comparison_df['Actual_COS'] = 0
            comparison_df['Low_Holdout_Flag'] = False
        else:
            aggregated_df = aggregated_df.copy()
            aggregated_df['Brand_Normalized'] = aggregated_df['Brand'].astype(str).str.strip().str.lower()
            margin_data = margin_data.copy()
            margin_data['Brand_Normalized'] = margin_data['Brand'].astype(str).str.strip().str.lower()
            margin_cols = [c for c in ['Brand_Normalized', 'Margin_Pct'] if c in margin_data.columns]
            comparison_df = aggregated_df.merge(margin_data[margin_cols], on='Brand_Normalized', how='left')
            if 'Brand_Normalized' in comparison_df.columns:
                comparison_df = comparison_df.drop('Brand_Normalized', axis=1)
        if 'Margin_Pct' not in comparison_df.columns:
            comparison_df['Margin_Pct'] = np.nan
        # Margin priority: per-product first, then per-brand (rawdata), then Margin CSV — brand is fallback only
        if 'Margin_Pct_From_Rawdata' in comparison_df.columns:
            comparison_df['Margin_Pct'] = comparison_df['Margin_Pct_From_Rawdata'].fillna(comparison_df['Margin_Pct'])
        if 'Margin_Pct_Product' in comparison_df.columns:
            comparison_df['Margin_Pct'] = comparison_df['Margin_Pct_Product'].fillna(comparison_df['Margin_Pct'])
        n_prod = comparison_df['Margin_Pct_Product'].notna().sum() if 'Margin_Pct_Product' in comparison_df.columns else 0
        n_raw = comparison_df['Margin_Pct_From_Rawdata'].notna().sum() if 'Margin_Pct_From_Rawdata' in comparison_df.columns else 0
        n_any = comparison_df['Margin_Pct'].notna().sum()
        if n_prod > 0:
            logger.info(f"  ✅ Margin: per-product first — {n_prod} rows use product margin; brand fallback for the rest")
        elif n_raw > 0:
            logger.info(f"  ✅ Margin: brand fallback — {n_raw} entities use rawdata revenue-weighted brand margin")
        logger.info(f"  ✅ Merged margin: {n_any} entities have margin")
        brand_models = analysis_results.get('brand_models', {})

        comparison_df['Mathematical_COS'] = comparison_df.apply(
            lambda row: _ideal_cos_for_row(row, business_metrics)
            if (pd.notna(row.get('Margin_Pct')) or (business_metrics.get('cogs_pct') is not None))
            else 0,
            axis=1
        )
        comparison_df['ML_Optimized_COS'] = 0.0
        comparison_df['ML_Confidence'] = 0.0
        comparison_df['ML_Method'] = 'None'
        comparison_df['ML_Per_Brand_COS'] = 0.0
        comparison_df['ML_Per_Brand_Rel'] = 0.0
        comparison_df['ML_Global_COS'] = 0.0
        comparison_df['ML_Global_Rel'] = 0.0
        comparison_df['Multivariate_Optimized_COS'] = 0.0
        comparison_df['Multivariate_Confidence'] = 0.0
        comparison_df['Multi_Per_Product_COS'] = np.nan
        comparison_df['Multi_Per_Product_Rel'] = np.nan
        comparison_df['Multi_Per_Brand_COS'] = 0.0
        comparison_df['Multi_Per_Brand_Rel'] = 0.0
        comparison_df['Hybrid_COS'] = 0.0
        comparison_df['Ideal_COS'] = 0.0
        comparison_df['COS_Method_Used'] = 'Mathematical'
        comparison_df['COS_Confidence_Pct'] = 100.0
        comparison_df['Low_Holdout_Flag'] = False
        comparison_df['Math_Reliability'] = 0.0

        spend_col = next((c for c in comparison_df.columns if c == 'Cost (USD)' or 'Cost (USD)' in str(c)), None) or next((c for c in comparison_df.columns if 'cost' in c.lower() or 'spend' in c.lower()), None)
        rev_col_for_ml = next((c for c in comparison_df.columns if c == 'Revenue (USD)' or 'Revenue (USD)' in str(c)), None) or next((c for c in comparison_df.columns if c == 'Conversion Value (USD)' or 'Conversion Value (USD)' in str(c)), None) or next((c for c in comparison_df.columns if c == 'GA4 Revenue'), None)
        
        # Revenue column selection using unified Revenue (USD) if available.
        # Priority: Revenue (USD) > Conversion Value (USD) > GA4 Revenue > generic fallback.
        revenue_col = None
        revenue_source = None

        # 1. Prefer 'Revenue (USD)' if exists and has non-zero total
        unified_rev_col = next((c for c in comparison_df.columns if c == 'Revenue (USD)' or 'Revenue (USD)' in str(c)), None)
        if unified_rev_col and unified_rev_col in comparison_df.columns:
            total_rev = pd.to_numeric(comparison_df[unified_rev_col], errors='coerce').fillna(0).sum()
            if total_rev > 0:
                revenue_col = unified_rev_col
                revenue_source = 'Unified Revenue (Ads + Price×Conversions + GA4 override)'
                logger.info(f"  ✅ Using unified Revenue (USD) for Actual_COS calculation")
                logger.info(f"     • Total Revenue: ${total_rev:,.2f}")

        # 2. Fallback to Google Ads Conversion Value if unified revenue not found or zero
        if revenue_col is None:
            conv_value_col = next((c for c in comparison_df.columns if c == 'Conversion Value (USD)' or 'Conversion Value (USD)' in str(c)), None)
            if conv_value_col and conv_value_col in comparison_df.columns:
                conv_value_total = pd.to_numeric(comparison_df[conv_value_col], errors='coerce').fillna(0).sum()
                if conv_value_total > 0:
                    revenue_col = conv_value_col
                    revenue_source = 'Google Ads Conversion Value'
                    logger.info(f"  ✅ Using Google Ads Conversion Value (USD) for Actual_COS calculation")
                    logger.info(f"     • Total Conversion Value: ${conv_value_total:,.2f}")
                else:
                    logger.warning(f"  ⚠️  Google Ads Conversion Value (USD) is zero (total: ${conv_value_total:,.2f})")

        # 3. Fallback to GA4 Revenue if conversion value is zero or unavailable
        if revenue_col is None:
            ga4_revenue_col = next((c for c in comparison_df.columns if c == 'GA4 Revenue'), None)
            if ga4_revenue_col and ga4_revenue_col in comparison_df.columns:
                ga4_revenue_total = pd.to_numeric(comparison_df[ga4_revenue_col], errors='coerce').fillna(0).sum()
                if ga4_revenue_total > 0:
                    revenue_col = ga4_revenue_col
                    revenue_source = 'GA4 Revenue'
                    logger.info(f"  ✅ Using GA4 Revenue for Actual_COS calculation")
                    logger.info(f"     • GA4 Revenue total: ${ga4_revenue_total:,.2f}")
                else:
                    logger.warning(f"  ⚠️  GA4 Revenue is zero (total: ${ga4_revenue_total:,.2f}) - cannot calculate Actual_COS")

        # 4. As last resort, use any column containing 'revenue' or 'conversion value'
        if revenue_col is None:
            fallback_col = next((c for c in comparison_df.columns if 'revenue' in c.lower() or 'conversion value' in c.lower()), None)
            if fallback_col:
                revenue_col = fallback_col
                revenue_source = f'Fallback ({fallback_col})'
                total_fallback = pd.to_numeric(comparison_df[fallback_col], errors='coerce').fillna(0).sum()
                logger.info(f"  ✅ Using fallback revenue column: {fallback_col} (total: ${total_fallback:,.2f})")

        if spend_col and revenue_col:
            spend_total = pd.to_numeric(comparison_df[spend_col], errors='coerce').fillna(0).sum()
            revenue_total = pd.to_numeric(comparison_df[revenue_col], errors='coerce').fillna(0).sum()
            
            logger.info(f"  📊 Actual_COS Calculation Details:")
            logger.info(f"     • Spend Column: {spend_col}")
            logger.info(f"     • Revenue Column: {revenue_col} ({revenue_source})")
            logger.info(f"     • Total Spend: ${spend_total:,.2f}")
            logger.info(f"     • Total Revenue: ${revenue_total:,.2f}")
            
            comparison_df['Actual_COS'] = (pd.to_numeric(comparison_df[spend_col], errors='coerce') / pd.to_numeric(comparison_df[revenue_col], errors='coerce').replace(0, np.nan)) * 100
            
            # Log Actual_COS statistics
            valid_cos = comparison_df['Actual_COS'].notna() & (comparison_df['Actual_COS'] != np.inf)
            na_cos = comparison_df['Actual_COS'].isna().sum()
            zero_cos = (comparison_df['Actual_COS'] == 0).sum()
            
            if valid_cos.sum() > 0:
                logger.info(f"  ✅ Calculated Actual_COS for {valid_cos.sum()} brands")
                logger.info(f"     • Valid Actual_COS range: {comparison_df.loc[valid_cos, 'Actual_COS'].min():.2f}% to {comparison_df.loc[valid_cos, 'Actual_COS'].max():.2f}%")
                logger.info(f"     • Mean Actual_COS: {comparison_df.loc[valid_cos, 'Actual_COS'].mean():.2f}%")
            else:
                logger.warning(f"  ⚠️  No valid Actual_COS calculated (all NaN or Inf)")
                logger.warning(f"     • This may be due to zero spend or zero revenue for all brands")
            
            logger.info(f"  📊 Actual_COS Summary:")
            logger.info(f"     • Valid Actual_COS: {valid_cos.sum()} brands")
            logger.info(f"     • N/A Actual_COS (zero revenue/missing): {na_cos} brands")
            logger.info(f"     • Zero Actual_COS: {zero_cos} brands")
            
            if revenue_source and "GA4 Revenue" in revenue_source:
                logger.info(f"  ⚠️  IMPORTANT: Actual_COS calculated using GA4 Revenue instead of Google Ads Conversion Value")
                logger.info(f"     • Revenue Source: {revenue_source}")
                logger.info(f"     • Reason: Google Ads Conversion Value (USD) was zero or unavailable")
                logger.info(f"     • Impact: Actual_COS values may differ from Google Ads attribution")
                logger.info(f"     • Note: GA4 Revenue represents actual purchase revenue, not Google Ads attributed revenue")
        else:
            comparison_df['Actual_COS'] = 0
            if not spend_col:
                logger.warning(f"  ⚠️  Spend column not found - Actual_COS set to 0")
            if not revenue_col:
                logger.warning(f"  ⚠️  Revenue column not found - Actual_COS set to 0")

        # Fill ML_Optimized_COS from brand_models when available (per-entity ML: per-product or per-brand)
        # brand_models is keyed by entity (product name when product-level, brand when brand-level)
        # Use normalized (case-insensitive) lookup so Entity/Product Title vs Normalized_Product_Name casing mismatches still match
        # Profit optimization uses total_expenses; cap by mathematical max
        _rev_ml = revenue_col or rev_col_for_ml
        _brand_models_by_lower = {str(k).strip().lower(): k for k in brand_models} if brand_models else {}
        for idx, row in comparison_df.iterrows():
            entity_key = str(row.get('Entity') or row.get('Brand') or '').strip()
            bm_key = entity_key if (entity_key and entity_key in brand_models) else (_brand_models_by_lower.get(entity_key.lower()) if entity_key and _brand_models_by_lower else None)
            if bm_key is not None and brand_models[bm_key].get('best_model'):
                try:
                    cur_spend = float(pd.to_numeric(row.get(spend_col), errors='coerce') or 0)
                    cur_rev = float(pd.to_numeric(row.get(_rev_ml), errors='coerce') or 0) if _rev_ml else 0
                    margin_pct = float(row.get('Margin_Pct') or 0)
                    te_frac = _compute_total_expenses_frac(row, business_metrics)
                    ml_cos, ml_conf, ml_method = calculate_ml_optimized_cos_target(
                        brand_models[bm_key], cur_spend, cur_rev, margin_pct, total_expenses_frac=te_frac
                    )
                    comparison_df.at[idx, 'ML_Optimized_COS'] = ml_cos
                    comparison_df.at[idx, 'ML_Confidence'] = ml_conf
                    comparison_df.at[idx, 'ML_Method'] = ml_method
                except Exception as e:
                    logger.debug(f"     • ML COS for {entity_key}: {e}")

        # Populate Multivariate from analysis_results if available (multivariate_cos_per_entity maps entity -> (cos, confidence))
        multi_per_entity = analysis_results.get('multivariate_cos_per_entity') or {}
        multi_per_brand = analysis_results.get('multivariate_cos_per_brand') or {}
        multi_per_entity_cos_rel = analysis_results.get('multivariate_per_entity_cos_rel') or {}  # per-product multi (top-K fit)
        multi_per_brand_cos_rel = analysis_results.get('multivariate_per_brand_cos_rel') or {}  # per-brand multi (top-K fit)
        multi_conf_global = analysis_results.get('multivariate_confidence') or 0.0
        brand_level_models = analysis_results.get('brand_level_models') or {}
        ml_global_cos = analysis_results.get('ml_global_cos', 0.0)
        ml_global_rel = analysis_results.get('ml_global_rel', 0.0)
        # Precompute ML per brand (aggregate spend/revenue by Brand, run model per brand)
        # In brand-only mode, brand_level_models may be empty; use brand_models (keyed by brand) as fallback
        # In product-level mode, brand_level_models has per-brand models (different from per-product ML_Confidence)
        ml_per_brand_map = {}
        models_for_brand = brand_level_models if brand_level_models else brand_models
        # Build normalized key index for case-insensitive lookup (handles "Nike" vs "nike")
        _models_by_lower = {str(k).strip().lower(): k for k in models_for_brand} if models_for_brand else {}
        if models_for_brand and spend_col and (revenue_col or rev_col_for_ml):
            _rev = revenue_col or rev_col_for_ml
            brand_agg = comparison_df.groupby('Brand', as_index=False).agg({
                spend_col: 'sum', _rev: 'sum'
            })
            te_frac_default = _compute_total_expenses_frac(None, business_metrics)
            for _, brow in brand_agg.iterrows():
                bname = str(brow['Brand']).strip()
                if not bname:
                    continue
                model_key = bname if bname in models_for_brand else _models_by_lower.get(bname.lower())
                if model_key is None:
                    continue
                b_spend = float(pd.to_numeric(brow[spend_col], errors='coerce') or 0)
                b_rev = float(pd.to_numeric(brow[_rev], errors='coerce') or 0)
                if b_spend <= 0 or b_rev <= 0:
                    continue
                try:
                    ml_cos, ml_rel, _ = calculate_ml_optimized_cos_target(
                        models_for_brand[model_key], b_spend, b_rev, 0.0, total_expenses_frac=te_frac_default
                    )
                    ml_per_brand_map[bname] = (ml_cos, ml_rel)
                except Exception:
                    pass
        _ml_pb_by_lower = {str(k).strip().lower(): k for k in ml_per_brand_map} if ml_per_brand_map else {}
        # Normalized lookup for multi_per_entity (Entity in comparison_df may be Product Title; multi_per_entity keyed by Normalized_Product_Name)
        _multi_pe_by_lower = {str(k).strip().lower(): (k, v) for k, v in multi_per_entity.items()} if multi_per_entity else {}
        _multi_pe_topk_by_lower = {str(k).strip().lower(): (k, v) for k, v in multi_per_entity_cos_rel.items()} if multi_per_entity_cos_rel else {}
        _multi_pb_topk_by_lower = {str(k).strip().lower(): (k, v) for k, v in multi_per_brand_cos_rel.items()} if multi_per_brand_cos_rel else {}
        for idx, row in comparison_df.iterrows():
            entity_key = str(row.get('Entity') or row.get('Brand') or '').strip()
            brand_key = str(row.get('Brand') or '').strip()
            # Per-product multi (top-K fit): fill Multi_Per_Product_COS and Multi_Per_Product_Rel; optionally prefer for Multivariate_Optimized_COS/Confidence
            pe_topk = multi_per_entity_cos_rel.get(entity_key)
            if pe_topk is None and entity_key and _multi_pe_topk_by_lower:
                _m = _multi_pe_topk_by_lower.get(entity_key.lower())
                if _m is not None:
                    pe_topk = _m[1]
            if pe_topk is not None:
                comparison_df.at[idx, 'Multi_Per_Product_COS'] = pe_topk[0]
                comparison_df.at[idx, 'Multi_Per_Product_Rel'] = pe_topk[1] * 100
            # Global-derived multi per entity (fallback for Multivariate_Optimized_COS / Scale Conf. Multi)
            multi_info = multi_per_entity.get(entity_key)
            if multi_info is None and entity_key and _multi_pe_by_lower:
                _match = _multi_pe_by_lower.get(entity_key.lower())
                if _match is not None:
                    multi_info = _match[1]  # (orig_key, (cos, conf)) -> use (cos, conf)
            if multi_info is not None:
                multi_cos, multi_conf = multi_info[0], multi_info[1] if len(multi_info) > 1 else multi_conf_global
                comparison_df.at[idx, 'Multivariate_Optimized_COS'] = multi_cos
                comparison_df.at[idx, 'Multivariate_Confidence'] = multi_conf if isinstance(multi_conf, (int, float)) else multi_conf_global
            elif pe_topk is not None:
                comparison_df.at[idx, 'Multivariate_Optimized_COS'] = pe_topk[0]
                comparison_df.at[idx, 'Multivariate_Confidence'] = pe_topk[1]
            elif multi_conf_global > 0:
                comparison_df.at[idx, 'Multivariate_Confidence'] = multi_conf_global
            # Per-brand multi: prefer top-K per-brand fit when available, else global-derived
            pb_topk = multi_per_brand_cos_rel.get(brand_key)
            if pb_topk is None and brand_key and _multi_pb_topk_by_lower:
                _m = _multi_pb_topk_by_lower.get(brand_key.lower())
                if _m is not None:
                    pb_topk = _m[1]
            if pb_topk is not None:
                comparison_df.at[idx, 'Multi_Per_Brand_COS'] = pb_topk[0]
                comparison_df.at[idx, 'Multi_Per_Brand_Rel'] = pb_topk[1] * 100
                if multi_info is None and not pe_topk and isinstance(pb_topk[1], (int, float)) and pb_topk[1] > 0:
                    comparison_df.at[idx, 'Multivariate_Optimized_COS'] = pb_topk[0]
                    comparison_df.at[idx, 'Multivariate_Confidence'] = pb_topk[1]
            else:
                multi_brand_info = multi_per_brand.get(brand_key)
                if multi_brand_info is not None:
                    mb_cos, mb_conf = multi_brand_info[0], multi_brand_info[1] if len(multi_brand_info) > 1 else multi_conf_global
                    comparison_df.at[idx, 'Multi_Per_Brand_COS'] = mb_cos
                    comparison_df.at[idx, 'Multi_Per_Brand_Rel'] = mb_conf * 100 if isinstance(mb_conf, (int, float)) else multi_conf_global * 100
                    if multi_info is None and pe_topk is None and isinstance(mb_conf, (int, float)) and mb_conf > 0:
                        comparison_df.at[idx, 'Multivariate_Optimized_COS'] = mb_cos
                        comparison_df.at[idx, 'Multivariate_Confidence'] = mb_conf
            _pb_key = brand_key if (brand_key and brand_key in ml_per_brand_map) else (_ml_pb_by_lower.get(brand_key.lower()) if brand_key and _ml_pb_by_lower else None)
            if _pb_key is not None:
                mbl_cos, mbl_rel = ml_per_brand_map[_pb_key]
                comparison_df.at[idx, 'ML_Per_Brand_COS'] = mbl_cos
                comparison_df.at[idx, 'ML_Per_Brand_Rel'] = mbl_rel * 100
            comparison_df.at[idx, 'ML_Global_COS'] = ml_global_cos
            comparison_df.at[idx, 'ML_Global_Rel'] = ml_global_rel * 100

        # TEACHER'S LOGIC (economic-first):
        # Target_COS = economic ceiling (Mathematical_COS) — always, never blended.
        # Expected_COS = model prediction (best ML/Multi) — used for scaling decisions only.
        # Scale_Confidence = reliability of best model.
        # Headroom = Expected_COS - Actual_COS (difference only).
        comparison_df['Target_COS'] = comparison_df['Mathematical_COS']  # Economic ceiling
        comparison_df['Ideal_COS'] = comparison_df['Mathematical_COS']   # For status & money impact
        comparison_df['Expected_COS'] = np.nan
        comparison_df['Scale_Confidence'] = 0.0
        comparison_df['COS_Target_Rel'] = 0.0  # Keep for compatibility
        for idx, row in comparison_df.iterrows():
            has_m = pd.notna(row.get('Margin_Pct'))
            cogs_ov = (not has_m) and (business_metrics.get('cogs_pct') is not None)
            target_cos = float(row.get('Mathematical_COS') or 0)
            comparison_df.at[idx, 'Target_COS'] = target_cos
            comparison_df.at[idx, 'Ideal_COS'] = target_cos
            comparison_df.at[idx, 'Math_Reliability'] = compute_mathematical_reliability(has_m, cogs_ov)
            # Best model output → Expected_COS. When ML Global has highest rel, use second-best non-global to distinguish products with less reliable models.
            candidates = []
            ml_cos = float(row.get('ML_Optimized_COS') or 0)
            ml_rel = float(row.get('ML_Confidence') or 0) * 100
            if ml_cos > 0 and ml_rel > 0:
                candidates.append((ml_cos, ml_rel, 'ml_entity'))
            ml_pb_cos = float(row.get('ML_Per_Brand_COS') or 0)
            ml_pb_rel = float(row.get('ML_Per_Brand_Rel') or 0)
            if ml_pb_cos > 0 and ml_pb_rel > 0:
                candidates.append((ml_pb_cos, ml_pb_rel, 'ml_brand'))
            ml_gl_cos = float(row.get('ML_Global_COS') or 0)
            ml_gl_rel = float(row.get('ML_Global_Rel') or 0)
            if ml_gl_cos > 0 and ml_gl_rel > 0:
                candidates.append((ml_gl_cos, ml_gl_rel, 'ml_global'))
            multi_cos = float(row.get('Multivariate_Optimized_COS') or 0)
            multi_rel = float(row.get('Multivariate_Confidence') or 0) * 100
            if multi_cos > 0 and multi_rel > 0:
                candidates.append((multi_cos, multi_rel, 'multi_global'))
            multi_pb_cos = float(row.get('Multi_Per_Brand_COS') or 0)
            multi_pb_rel = float(row.get('Multi_Per_Brand_Rel') or 0)
            if multi_pb_cos > 0 and multi_pb_rel > 0:
                candidates.append((multi_pb_cos, multi_pb_rel, 'multi_brand'))
            if candidates:
                candidates_sorted = sorted(candidates, key=lambda x: -x[1])
                best = candidates_sorted[0]
                # If best is a global model (ml_global or multi_global), use second-best non-global when available
                if best[2] in ('ml_global', 'multi_global') and len(candidates_sorted) > 1:
                    next_best = next((c for c in candidates_sorted[1:] if c[2] not in ('ml_global', 'multi_global')), None)
                    if next_best is not None:
                        best = next_best
                best_cos, best_rel = best[0], best[1]
                comparison_df.at[idx, 'Expected_COS'] = best_cos
                comparison_df.at[idx, 'Scale_Confidence'] = best_rel
                comparison_df.at[idx, 'COS_Target_Rel'] = best_rel
                comparison_df.at[idx, 'COS_Confidence_Pct'] = best_rel
                comparison_df.at[idx, 'COS_Method_Used'] = 'Economic + Model (Expected_COS)'
            else:
                comparison_df.at[idx, 'COS_Method_Used'] = 'Economic only'
                comparison_df.at[idx, 'COS_Confidence_Pct'] = compute_mathematical_reliability(has_m, cogs_ov)
            comparison_df.at[idx, 'Hybrid_COS'] = comparison_df.at[idx, 'Ideal_COS']
        # Headroom = Expected − Actual (difference only). Positive = Actual below Expected (room/underspend); negative = Actual above Expected (over).
        comparison_df['Headroom'] = np.nan
        for idx, row in comparison_df.iterrows():
            ac = row.get('Actual_COS')
            ec = row.get('Expected_COS')
            ac_val = float(ac) if (pd.notna(ac) and ac is not None) else None
            ec_val = float(ec) if (pd.notna(ec) and ec is not None and float(ec) >= 0) else None
            if ac_val is not None and ec_val is not None:
                comparison_df.at[idx, 'Headroom'] = ec_val - ac_val
        _entity_label = 'products' if 'Product' in comparison_df.columns or 'Entity' in comparison_df.columns else 'brands'
        n_with_expected = (comparison_df['Scale_Confidence'] > 0).sum()
        logger.info(f"  ✅ Target COS (economic): all {len(comparison_df)} entities. Expected COS (model): {n_with_expected} with prediction ({_entity_label})")
    else:
        logger.warning(f"  ⚠️  Margin empty or Brand missing in aggregated_df")
        comparison_df = aggregated_df.copy()
        comparison_df['Ideal_COS'] = 0
        comparison_df['Actual_COS'] = 0
        comparison_df['Low_Holdout_Flag'] = False
        comparison_df['Math_Reliability'] = 0
        comparison_df['Mathematical_COS'] = 0
        comparison_df['Target_COS'] = 0
        comparison_df['Expected_COS'] = np.nan
        comparison_df['Headroom'] = np.nan
        comparison_df['Scale_Confidence'] = 0.0
        comparison_df['Multivariate_Optimized_COS'] = 0
        comparison_df['Multivariate_Confidence'] = 0
        comparison_df['Multi_Per_Product_COS'] = np.nan
        comparison_df['Multi_Per_Product_Rel'] = np.nan
        comparison_df['ML_Per_Brand_COS'] = 0.0
        comparison_df['ML_Per_Brand_Rel'] = 0.0
        comparison_df['ML_Global_COS'] = 0.0
        comparison_df['ML_Global_Rel'] = 0.0
        comparison_df['Multi_Per_Brand_COS'] = 0.0
        comparison_df['Multi_Per_Brand_Rel'] = 0.0
        comparison_df['COS_Target'] = np.nan
        comparison_df['COS_Target_Rel'] = 0.0
        comparison_df['COS_Method_Used'] = 'N/A (both Math & Multi)'

    # Attach n_observations per brand (from EDA, valid spend/revenue counts). Same definition as modeling (n≥8 to attempt model). Used for HTML min-observations filter.
    _obs = analysis_results.get('eda_results', {}) or {}
    _obs_map = _obs.get('observations_per_brand') or {}
    _bc = 'Brand' if 'Brand' in comparison_df.columns else ('Entity' if 'Entity' in comparison_df.columns else None)
    if _bc and _obs_map:
        comparison_df['n_observations'] = comparison_df[_bc].astype(str).str.strip().map(_obs_map)
    else:
        comparison_df['n_observations'] = np.nan
    return comparison_df


def log_data_limitations_for_cos(
    joined_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    client_label: str = "Unknown",
) -> None:
    """
    Log data limitations for COS (live + comparison) per client.
    Cost/Conversions/Conversion Value from live data are often >90% zeros; GA4 revenue
    only fills where product/date match (low overlap common). See DATA_LIMITATIONS_FROM_EDAS.md.
    """
    if joined_df.empty or comparison_df.empty:
        return
    logger.info("  " + "="*80)
    logger.info(f"  📋 DATA LIMITATIONS (COS): {client_label}")
    logger.info("  " + "="*80)
    n_j = len(joined_df)
    cost_col = next((c for c in joined_df.columns if c == 'Cost (USD)' or 'Cost (USD)' in str(c)), None)
    conv_col = next((c for c in joined_df.columns if c == 'Conversion Value (USD)' or 'Conversion Value (USD)' in str(c)), None)
    ga4_col = next((c for c in joined_df.columns if c == 'GA4 Revenue'), None)
    rev_col = next((c for c in joined_df.columns if c == 'Revenue (USD)' or 'Revenue (USD)' in str(c)), None)
    if cost_col:
        cost_num = pd.to_numeric(joined_df[cost_col], errors='coerce').fillna(0)
        zeros = (cost_num == 0).sum()
        pct_zero = 100.0 * zeros / n_j if n_j else 0
        logger.info(f"     • Live Cost (USD): {zeros:,} of {n_j:,} rows zero ({pct_zero:.1f}%)")
    if conv_col:
        conv_num = pd.to_numeric(joined_df[conv_col], errors='coerce').fillna(0)
        zeros = (conv_num == 0).sum()
        pct_zero = 100.0 * zeros / n_j if n_j else 0
        logger.info(f"     • Live Conversion Value (USD): {zeros:,} of {n_j:,} rows zero ({pct_zero:.1f}%)")
    if ga4_col:
        ga4_num = pd.to_numeric(joined_df[ga4_col], errors='coerce').fillna(0)
        with_ga4 = (ga4_num > 0).sum()
        pct_ga4 = 100.0 * with_ga4 / n_j if n_j else 0
        logger.info(f"     • Rows with GA4 Revenue > 0: {with_ga4:,} of {n_j:,} ({pct_ga4:.1f}%) — low overlap means many products get no GA4 revenue")
    n_c = len(comparison_df)
    if 'Margin_Pct' in comparison_df.columns:
        has_margin = comparison_df['Margin_Pct'].notna().sum()
        pct_m = 100.0 * has_margin / n_c if n_c else 0
        logger.info(f"     • Comparison: {has_margin:,} of {n_c:,} entities have margin ({pct_m:.1f}%)")
    if 'Actual_COS' in comparison_df.columns:
        ac = pd.to_numeric(comparison_df['Actual_COS'], errors='coerce')
        valid_ac = ac.notna() & (ac != np.inf) & (ac >= 0)
        logger.info(f"     • Entities with valid Actual_COS: {valid_ac.sum():,} of {n_c:,}")
    logger.info("     • Rawdata limitations (cost missing, invalid margin): see DATA_LIMITATIONS_FROM_EDAS.md")
    logger.info("  " + "="*80)


def build_brand_weekly_for_html(joined_df: pd.DataFrame, final_df: pd.DataFrame, client_label: str = "Unknown") -> Optional[pd.DataFrame]:
    """Build Brand x Week series for HTML time chart. Always aggregates by brand only (grouping from
    product level when applicable). Time series chart remains brand-level even when main table is product-level."""
    brand_col = 'Brand' if 'Brand' in joined_df.columns else ('brand' if 'brand' in joined_df.columns else None)
    # Time series is always brand-level — never product-level
    if not brand_col or 'Date' not in joined_df.columns or 'Cost (USD)' not in joined_df.columns:
        return None
    rev_col = 'Conversion Value (USD)' if 'Conversion Value (USD)' in joined_df.columns else ('GA4 Revenue' if 'GA4 Revenue' in joined_df.columns else None)
    if not rev_col:
        return None
    j = joined_df.copy()
    j['_dt'] = pd.to_datetime(j['Date'], errors='coerce')
    j = j.dropna(subset=['_dt'])
    j['_Week'] = j['_dt'].dt.to_period('W').dt.start_time
    g = j.groupby([brand_col, '_Week'], as_index=False).agg({'Cost (USD)': 'sum', rev_col: 'sum'})
    g['Actual_COS'] = np.where(g[rev_col] > 0, 100.0 * g['Cost (USD)'] / g[rev_col], np.nan)
    g = g.rename(columns={brand_col: 'Entity', '_Week': 'Week'})
    # Time series is by brand; merge Expected_COS (report benchmark) and keep Target for optional use
    if 'Brand' in final_df.columns:
        merge_cols = ['Brand']
        if 'Expected_COS' in final_df.columns:
            merge_cols.append('Expected_COS')
        if 'Ideal_COS' in final_df.columns:
            merge_cols.append('Ideal_COS')
        merge_cols = [c for c in merge_cols if c in final_df.columns]
        if merge_cols:
            g = g.merge(final_df[merge_cols].drop_duplicates('Brand'), left_on='Entity', right_on='Brand', how='left')
    elif 'Entity' in final_df.columns:
        merge_cols = ['Entity']
        if 'Expected_COS' in final_df.columns:
            merge_cols.append('Expected_COS')
        if 'Ideal_COS' in final_df.columns:
            merge_cols.append('Ideal_COS')
        merge_cols = [c for c in merge_cols if c in final_df.columns]
        if merge_cols:
            g = g.merge(final_df[merge_cols].drop_duplicates('Entity'), on='Entity', how='left')
    g['Brand'] = g['Entity']
    g['WeekStr'] = pd.to_datetime(g['Week']).dt.strftime('%Y-%m-%d')
    out = g[['Brand', 'WeekStr', 'Actual_COS', 'Expected_COS']].copy() if 'Expected_COS' in g.columns else g[['Brand', 'WeekStr', 'Actual_COS']].copy()
    if 'Expected_COS' not in out.columns and 'Ideal_COS' in g.columns:
        out['Expected_COS'] = g['Ideal_COS'].values
    return None if out.empty else out


def run_ml_per_cluster_and_build_summary(
    joined_df: pd.DataFrame,
    entity_to_cluster_id: Dict[str, str],
    cluster_id_to_name: Dict[str, str],
    analysis_results: Dict[str, Any],
    business_metrics: Dict[str, Any],
    spend_col: str = "Cost (USD)",
    revenue_col: Optional[str] = None,
    reliable_entities: Optional[set] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """
    Run ML (spend->revenue) per cluster and build cluster summary table.
    Expected COS per cluster = more reliable of ML vs Multi (by confidence).
    If reliable_entities is set (e.g. entities with Scale_Confidence > 65%), only those
    entities are included in cluster stats (same filter as the per-product table above).
    Returns (cluster_summary_df, cluster_ml_models).
    """
    rev_col = revenue_col or next(
        (c for c in ["Revenue (USD)", "Conversion Value (USD)"] if c in joined_df.columns),
        None,
    )
    if "Cluster" not in joined_df.columns or spend_col not in joined_df.columns or not rev_col:
        return pd.DataFrame(), {}
    j = joined_df.dropna(subset=["Cluster"]).copy()
    if reliable_entities is not None and len(reliable_entities) > 0:
        entity_col = next(
            (c for c in ["Product Name", "Normalized_Product_Name", "Product", "Entity", "Brand", "brand"] if c in j.columns),
            None,
        )
        if entity_col is not None:
            j = j[j[entity_col].astype(str).str.strip().isin(reliable_entities)].copy()
            if j.empty:
                return pd.DataFrame(), {}
    j[spend_col] = pd.to_numeric(j[spend_col], errors="coerce").fillna(0)
    j[rev_col] = pd.to_numeric(j[rev_col], errors="coerce").fillna(0)
    g = j.groupby(["Cluster", "Date"], as_index=False).agg({spend_col: "sum", rev_col: "sum"})
    g["Date"] = pd.to_datetime(g["Date"], errors="coerce")
    te_frac = _compute_total_expenses_frac(None, business_metrics or {}) if business_metrics else 0.0
    cluster_ml_models: Dict[str, Dict[str, Any]] = {}
    for cid in g["Cluster"].unique():
        sub = g[g["Cluster"] == cid]
        spend_v = pd.to_numeric(sub[spend_col], errors="coerce").values
        rev_v = pd.to_numeric(sub[rev_col], errors="coerce").values
        valid = (spend_v > 0) & (rev_v > 0) & np.isfinite(spend_v) & np.isfinite(rev_v)
        if valid.sum() < 8:
            continue
        dates_v = sub["Date"].values
        res = test_all_models_for_case(
            spend_v[valid], rev_v[valid], case_name=f"Cluster {cid}", min_n=8,
            dates=dates_v[valid] if dates_v is not None else None,
        )
        if not res.get("best_model"):
            continue
        cur_spend = float(spend_v[valid].sum()) / max(1, valid.sum())
        cur_rev = float(rev_v[valid].sum()) / max(1, valid.sum())
        ml_cos, ml_conf, _ = calculate_ml_optimized_cos_target(
            res, cur_spend, cur_rev, 0.0, total_expenses_frac=te_frac
        )
        cluster_ml_models[cid] = {
            "best_model": res["best_model"],
            "ml_expected_cos": ml_cos,
            "ml_confidence": ml_conf,
            "holdout_r2": res["best_model"].get("holdout_r2"),
        }
    multi_per_cluster = analysis_results.get("multivariate_cos_per_cluster") or {}
    rows = []
    for cid, cname in cluster_id_to_name.items():
        sub = g[g["Cluster"] == cid]
        if sub.empty:
            # Show all bands (e.g. 3 levels); empty band gets n_products=0 and dashes
            rows.append({
                "Cluster": cid,
                "ClusterName": cname,
                "n_products": 0,
                "Actual_COS": np.nan,
                "Expected_COS": np.nan,
                "Headroom": np.nan,
                "Scale_Confidence": 0.0,
                "Total_Spend": 0.0,
                "Total_Revenue": 0.0,
                "Min_Spend": 0.0,
                "Max_Spend": 0.0,
                "Min_Revenue": 0.0,
                "Max_Revenue": 0.0,
            })
            continue
        total_spend = sub[spend_col].sum()
        total_rev = sub[rev_col].sum()
        actual_cos = (100.0 * total_spend / total_rev) if total_rev > 0 else np.nan
        ml_info = cluster_ml_models.get(cid, {})
        multi_info = multi_per_cluster.get(cid, (np.nan, 0.0))
        if isinstance(multi_info, (list, tuple)):
            multi_cos, multi_conf = (multi_info[0], multi_info[1]) if len(multi_info) >= 2 else (multi_info[0], 0.0)
        else:
            multi_cos, multi_conf = np.nan, 0.0
        ml_cos = ml_info.get("ml_expected_cos", np.nan)
        ml_conf = ml_info.get("ml_confidence", 0.0) or 0.0
        if isinstance(ml_conf, (int, float)) and 0 < ml_conf <= 1:
            ml_conf = ml_conf
        else:
            ml_conf = (ml_conf / 100.0) if ml_conf else 0.0
        if multi_conf and isinstance(multi_conf, (int, float)) and 0 < multi_conf <= 1:
            multi_conf_val = multi_conf
        else:
            multi_conf_val = (multi_conf / 100.0) if multi_conf else 0.0
        if not np.isnan(ml_cos) and ml_conf >= 0.30 and (np.isnan(multi_cos) or ml_conf >= multi_conf_val):
            expected_cos = ml_cos
            scale_conf = ml_conf
        elif not np.isnan(multi_cos) and multi_conf_val >= 0.30:
            expected_cos = multi_cos
            scale_conf = multi_conf_val
        elif not np.isnan(ml_cos):
            expected_cos = ml_cos
            scale_conf = ml_conf
        else:
            expected_cos = np.nan
            scale_conf = 0.0
        headroom = (float(expected_cos) - float(actual_cos)) if (pd.notna(expected_cos) and pd.notna(actual_cos)) else np.nan
        n_entities = j[j["Cluster"] == cid].groupby("Date").size().reset_index(name="_n").drop(columns=["Date"])._n.sum() if "Date" in j.columns else 0
        n_products = len(j[j["Cluster"] == cid].drop_duplicates(subset=[c for c in ["Product Name", "Normalized_Product_Name", "Product"] if c in j.columns][:1])) if any(c in j.columns for c in ["Product Name", "Normalized_Product_Name", "Product"]) else int(n_entities)
        # Min/max value ranges within cluster (per-entity totals, then min/max across entities in this cluster)
        entity_col = next((c for c in ["Product Name", "Normalized_Product_Name", "Product", "Entity", "Brand"] if c in j.columns), None)
        j_cid = j[j["Cluster"] == cid]
        if entity_col is not None and not j_cid.empty:
            ent_agg = j_cid.groupby(entity_col, as_index=False).agg({spend_col: "sum", rev_col: "sum"})
            min_spend = float(ent_agg[spend_col].min()) if not ent_agg.empty else 0.0
            max_spend = float(ent_agg[spend_col].max()) if not ent_agg.empty else 0.0
            min_rev = float(ent_agg[rev_col].min()) if not ent_agg.empty else 0.0
            max_rev = float(ent_agg[rev_col].max()) if not ent_agg.empty else 0.0
        else:
            min_spend = float(j_cid[spend_col].min()) if not j_cid.empty else 0.0
            max_spend = float(j_cid[spend_col].max()) if not j_cid.empty else 0.0
            min_rev = float(j_cid[rev_col].min()) if not j_cid.empty else 0.0
            max_rev = float(j_cid[rev_col].max()) if not j_cid.empty else 0.0
        rows.append({
            "Cluster": cid,
            "ClusterName": cname,
            "n_products": int(n_products) if not isinstance(n_products, (np.integer, int)) else n_products,
            "Actual_COS": actual_cos,
            "Expected_COS": expected_cos,
            "Headroom": headroom,
            "Scale_Confidence": scale_conf * 100.0 if scale_conf <= 1 else scale_conf,
            "Total_Spend": total_spend,
            "Total_Revenue": total_rev,
            "Min_Spend": min_spend,
            "Max_Spend": max_spend,
            "Min_Revenue": min_rev,
            "Max_Revenue": max_rev,
        })
    if not rows:
        return pd.DataFrame(), cluster_ml_models
    return pd.DataFrame(rows), cluster_ml_models


def build_group_summary_from_per_product(
    comparison_df: pd.DataFrame,
    joined_df: pd.DataFrame,
    entity_col: str,
    cluster_id_to_name: Dict[str, str],
    reliable_entities: Optional[set] = None,
) -> pd.DataFrame:
    """
    Build group summary from per-product table: only products that pass the 1st HTML table filter.
    No ML/Multi re-run. For each group: Actual_COS, Expected_COS, Scale_Confidence, Headroom = averages
    from comparison_df; Total_Spend, Total_Revenue, Min/Max ranges = from joined_df (same entities).
    """
    if comparison_df.empty or entity_col not in comparison_df.columns:
        return pd.DataFrame()
    if joined_df.empty or "Cluster" not in joined_df.columns:
        return pd.DataFrame()
    spend_col = "Cost (USD)" if "Cost (USD)" in joined_df.columns else None
    rev_col = next((c for c in ["Revenue (USD)", "Conversion Value (USD)"] if c in joined_df.columns), None)
    if not spend_col or not rev_col:
        return pd.DataFrame()
    comp = comparison_df.copy()
    comp["_entity"] = comp[entity_col].astype(str).str.strip()
    if reliable_entities is not None and len(reliable_entities) > 0:
        comp = comp[comp["_entity"].isin(reliable_entities)].copy()
    if comp.empty:
        return pd.DataFrame()
    j = joined_df.copy()
    j["_entity"] = j[entity_col].astype(str).str.strip()
    if reliable_entities is not None and len(reliable_entities) > 0:
        j = j[j["_entity"].isin(reliable_entities)].copy()
    if j.empty:
        return pd.DataFrame()
    j[spend_col] = pd.to_numeric(j[spend_col], errors="coerce").fillna(0)
    j[rev_col] = pd.to_numeric(j[rev_col], errors="coerce").fillna(0)
    # One cluster per entity: use mode when entity has rows in multiple clusters (e.g. brand with products in several price bands)
    entity_cluster = j.groupby("_entity", as_index=False)["Cluster"].agg(
        lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]
    )
    comp_with_cluster = comp.merge(entity_cluster, on="_entity", how="inner", suffixes=("", "_j"))
    if comp_with_cluster.empty:
        return pd.DataFrame()
    comp_with_cluster["Actual_COS_num"] = pd.to_numeric(comp_with_cluster["Actual_COS"], errors="coerce")
    comp_with_cluster["Expected_COS_num"] = pd.to_numeric(comp_with_cluster["Expected_COS"], errors="coerce")
    comp_with_cluster["Scale_Confidence_num"] = pd.to_numeric(comp_with_cluster["Scale_Confidence"], errors="coerce")
    comp_with_cluster["Headroom_num"] = pd.to_numeric(comp_with_cluster["Headroom"], errors="coerce")
    if comp_with_cluster["Scale_Confidence_num"].max() is not None and pd.notna(comp_with_cluster["Scale_Confidence_num"].max()) and 0 < comp_with_cluster["Scale_Confidence_num"].max() <= 1:
        comp_with_cluster["Scale_Confidence_num"] = comp_with_cluster["Scale_Confidence_num"] * 100.0
    grp_metrics = comp_with_cluster.groupby("Cluster", as_index=False).agg(
        Actual_COS=("Actual_COS_num", "mean"),
        Expected_COS=("Expected_COS_num", "mean"),
        Scale_Confidence=("Scale_Confidence_num", "mean"),
        Headroom=("Headroom_num", "mean"),
        n_products=("_entity", "nunique"),
    )
    ent_totals = j.groupby("_entity", as_index=False).agg({spend_col: "sum", rev_col: "sum"})
    ent_totals = ent_totals.merge(entity_cluster, on="_entity", how="inner")
    spend_range = ent_totals.groupby("Cluster", as_index=False).agg(Min_Spend=(spend_col, "min"), Max_Spend=(spend_col, "max"))
    rev_range = ent_totals.groupby("Cluster", as_index=False).agg(Min_Revenue=(rev_col, "min"), Max_Revenue=(rev_col, "max"))
    totals = j.groupby("Cluster", as_index=False).agg(Total_Spend=(spend_col, "sum"), Total_Revenue=(rev_col, "sum"))
    grp_metrics = grp_metrics.merge(totals, on="Cluster", how="left")
    grp_metrics = grp_metrics.merge(spend_range, on="Cluster", how="left")
    grp_metrics = grp_metrics.merge(rev_range, on="Cluster", how="left")
    grp_metrics["ClusterName"] = grp_metrics["Cluster"].astype(str).map(
        lambda c: cluster_id_to_name.get(str(c), str(c))
    )
    for cid, cname in cluster_id_to_name.items():
        if cid not in grp_metrics["Cluster"].astype(str).values:
            grp_metrics = pd.concat([
                grp_metrics,
                pd.DataFrame([{
                    "Cluster": cid, "ClusterName": cname, "n_products": 0,
                    "Actual_COS": np.nan, "Expected_COS": np.nan, "Headroom": np.nan, "Scale_Confidence": 0.0,
                    "Total_Spend": 0.0, "Total_Revenue": 0.0, "Min_Spend": 0.0, "Max_Spend": 0.0, "Min_Revenue": 0.0, "Max_Revenue": 0.0,
                }]),
            ], ignore_index=True)
    return grp_metrics


def build_cluster_weekly_for_html(
    joined_df: pd.DataFrame,
    cluster_summary_df: pd.DataFrame,
    reliable_entities: Optional[set] = None,
) -> Optional[pd.DataFrame]:
    """Build Cluster x Week series for HTML time chart (cluster dropdown). If reliable_entities set, only those entities are included (same as per-product table filter)."""
    if joined_df.empty or "Cluster" not in joined_df.columns or cluster_summary_df.empty:
        return None
    spend_col = "Cost (USD)" if "Cost (USD)" in joined_df.columns else None
    rev_col = next((c for c in ["Revenue (USD)", "Conversion Value (USD)"] if c in joined_df.columns), None)
    if not spend_col or not rev_col or "Date" not in joined_df.columns:
        return None
    j = joined_df.dropna(subset=["Cluster"]).copy()
    if reliable_entities is not None and len(reliable_entities) > 0:
        entity_col = next(
            (c for c in ["Product Name", "Normalized_Product_Name", "Product", "Entity", "Brand", "brand"] if c in j.columns),
            None,
        )
        if entity_col is not None:
            j = j[j[entity_col].astype(str).str.strip().isin(reliable_entities)].copy()
            if j.empty:
                return None
    j["_dt"] = pd.to_datetime(j["Date"], errors="coerce")
    j = j.dropna(subset=["_dt"])
    j["_Week"] = j["_dt"].dt.to_period("W").dt.start_time
    g = j.groupby(["Cluster", "_Week"], as_index=False).agg({spend_col: "sum", rev_col: "sum"})
    g["Actual_COS"] = np.where(g[rev_col] > 0, 100.0 * g[spend_col] / g[rev_col], np.nan)
    cluster_names = cluster_summary_df.set_index("Cluster")["ClusterName"].to_dict()
    g["ClusterName"] = g["Cluster"].map(cluster_names)
    if "Expected_COS" in cluster_summary_df.columns:
        exp_map = cluster_summary_df.set_index("Cluster")["Expected_COS"].to_dict()
        g["Expected_COS"] = g["Cluster"].map(exp_map)
    g["WeekStr"] = pd.to_datetime(g["_Week"]).dt.strftime("%Y-%m-%d")
    out_cols = ["Cluster", "ClusterName", "WeekStr", "Actual_COS"]
    if "Expected_COS" in g.columns:
        out_cols.append("Expected_COS")
    out = g[out_cols].copy()
    return None if out.empty else out


# ============================================================================
# SAVE / LOAD REPORT DATA (for --load-existing option)
# ============================================================================

def save_cos_report_data(
    client_name: str,
    start_date: date,
    end_date: date,
    final_df: pd.DataFrame,
    cluster_summary_df: pd.DataFrame,
    cluster_weekly_df: Optional[pd.DataFrame],
    group_pt1_summary_df: pd.DataFrame,
    group_pt1_weekly_df: Optional[pd.DataFrame],
    business_metrics: Dict[str, Any],
    unmatched_df: Optional[pd.DataFrame],
    brand_weekly_df: Optional[pd.DataFrame],
    joined_df: pd.DataFrame,
) -> Path:
    """Save report data to pickle so HTML can be regenerated without re-running analysis."""
    SAVED_COS_DIR.mkdir(parents=True, exist_ok=True)
    safe = client_name.replace(" ", "_").replace("/", "_").strip()
    path = SAVED_COS_DIR / f"{safe}_cos_results.pkl"
    data = {
        "client_name": client_name,
        "start_date": start_date,
        "end_date": end_date,
        "final_df": final_df,
        "cluster_summary_df": cluster_summary_df,
        "cluster_weekly_df": cluster_weekly_df,
        "group_pt1_summary_df": group_pt1_summary_df,
        "group_pt1_weekly_df": group_pt1_weekly_df,
        "business_metrics": business_metrics,
        "unmatched_df": unmatched_df,
        "brand_weekly_df": brand_weekly_df,
        "joined_df": joined_df,
    }
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_saved_cos_results(client_name: str) -> Optional[Dict[str, Any]]:
    """Load previously saved report data for a client. Returns None if not found or error."""
    safe = client_name.replace(" ", "_").replace("/", "_").strip()
    path = SAVED_COS_DIR / f"{safe}_cos_results.pkl"
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def load_wholistic_saved_results() -> Optional[Dict[str, Any]]:
    """Load previously saved wholistic (all-clients) report data. Returns None if not found or error."""
    if not WHOLISTIC_SAVED_PATH.exists():
        return None
    try:
        with open(WHOLISTIC_SAVED_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def save_wholistic_report_data(
    final_df: pd.DataFrame,
    start_date: date,
    end_date: date,
    business_metrics: Optional[Dict[str, Any]] = None,
    group_pt1_summary_df: Optional[pd.DataFrame] = None,
    group_pt1_weekly_df: Optional[pd.DataFrame] = None,
) -> Path:
    """Save wholistic report data so HTML can be regenerated without re-running."""
    SAVED_COS_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "client_name": "All Clients (Wholistic)",
        "start_date": start_date,
        "end_date": end_date,
        "final_df": final_df,
        "cluster_summary_df": pd.DataFrame(),
        "cluster_weekly_df": None,
        "group_pt1_summary_df": group_pt1_summary_df if group_pt1_summary_df is not None and not group_pt1_summary_df.empty else pd.DataFrame(),
        "group_pt1_weekly_df": group_pt1_weekly_df,
        "business_metrics": business_metrics or {},
        "unmatched_df": None,
        "brand_weekly_df": None,
        "joined_df": None,
    }
    with open(WHOLISTIC_SAVED_PATH, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return WHOLISTIC_SAVED_PATH


def run_wholistic_analysis(load_existing_only: Optional[bool] = None) -> None:
    """
    Run wholistic analysis (all clients, last 1 year) or load existing wholistic report.
    If load_existing_only is True: load saved data and show HTML. If False: re-run all clients and save.
    If None: ask user (when saved data exists) or run when no saved data.
    """
    end_date = date.today()
    start_date = end_date - timedelta(days=WHOLISTIC_LOOKBACK_DAYS)
    client_list_ordered = list(CLIENT_IDS.keys())

    existing = load_wholistic_saved_results()
    if load_existing_only is None:
        # Same style as per-client: always ask Run new vs Load saved
        print("\n  What do you want to do?")
        print("    1. Run new wholistic analysis (all clients, last 1 year)")
        print("    2. Load saved wholistic report (display HTML from last run)")
        while True:
            try:
                wh_choice = input("  Enter 1 or 2 [default 1]: ").strip() or "1"
            except EOFError:
                wh_choice = "1"
            if wh_choice in ("1", "2"):
                load_existing_only = wh_choice == "2"
                break
            print("  Please enter 1 or 2.")
        if load_existing_only and existing is None:
            print("  [CLI] No saved wholistic report found. Run new analysis first (choose 1).")
            load_existing_only = False

    if load_existing_only and existing is not None:
        # Load and display: one HTML, one Excel (wholistic)
        final_df = existing.get("final_df")
        if final_df is None or final_df.empty:
            print("  [CLI] Saved wholistic data has no comparison table. Re-run analysis.")
            return
        print("  [CLI] Loading existing wholistic data; generating HTML and Excel...")
        out_path = generate_html_report(
            comparison_df=final_df,
            client_label="All Clients (Wholistic)",
            show_main_table=True,
            cluster_summary_df=existing.get("cluster_summary_df") or pd.DataFrame(),
            cluster_weekly_df=existing.get("cluster_weekly_df"),
            group_pt1_summary_df=existing.get("group_pt1_summary_df") or pd.DataFrame(),
            group_pt1_weekly_df=existing.get("group_pt1_weekly_df"),
            business_metrics=existing.get("business_metrics"),
        )
        if out_path and out_path.exists():
            import webbrowser
            webbrowser.open(out_path.as_uri())
            print(f"  [CLI] Opened wholistic HTML report: {out_path}")
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        EXCEL_DIR.mkdir(parents=True, exist_ok=True)
        excel_path = EXCEL_DIR / f"All_Clients_Wholistic_COS_Analysis_{ts}.xlsx"
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            final_df.to_excel(writer, sheet_name='COS Analysis', index=False)
        print(f"  [CLI] Wholistic Excel saved: {excel_path}")
        return

    # Re-run: process each client for last 1 year (no per-client HTML/Excel), then combine into one wholistic report
    print(f"  [CLI] Wholistic analysis: running all {len(client_list_ordered)} clients for last {WHOLISTIC_LOOKBACK_DAYS} days (no per-client reports).")
    for client_name in client_list_ordered:
        main(client_name=client_name, start_date=start_date, end_date=end_date, use_cache=True, load_existing=False, skip_reports=True)

    # Load each client's saved results; add PT1-Client for product type charts/tables, then combine
    dfs = []
    pt1_summary_list = []
    pt1_weekly_list = []
    for client_name in client_list_ordered:
        data = load_saved_cos_results(client_name)
        if data is None:
            continue
        fd = data.get("final_df")
        if fd is None or fd.empty:
            continue
        fd = fd.copy()
        joined = data.get("joined_df")
        if joined is not None and not joined.empty and "PT1" in joined.columns:
            ent_col = next((c for c in ["Entity", "Brand", "Product Name", "Product"] if c in fd.columns), None)
            j_ent = next((c for c in ["Entity", "Brand", "Product Name", "Product"] if c in joined.columns), None)
            if ent_col and j_ent:
                entity_to_pt1 = joined.dropna(subset=[j_ent, "PT1"]).groupby(j_ent)["PT1"].first().to_dict()
                fd["PT1"] = fd[ent_col].astype(str).str.strip().map(lambda e: entity_to_pt1.get(e, "Unknown"))
                fd["PT1"] = fd["PT1"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
                fd["PT1"] = fd["PT1"] + "-" + client_name
            else:
                fd["PT1"] = "Unknown-" + client_name
        else:
            fd["PT1"] = "Unknown-" + client_name
        dfs.append(fd)
        # PT1 summary and weekly with client name suffix (e.g. Cameras-BaseballMonkey)
        gpt1 = data.get("group_pt1_summary_df")
        if gpt1 is not None and not gpt1.empty:
            g = gpt1.copy()
            if "ClusterName" in g.columns:
                g["ClusterName"] = g["ClusterName"].astype(str).str.strip() + "-" + client_name
            if "Cluster" in g.columns:
                g["Cluster"] = g["Cluster"].astype(str).str.strip() + "-" + client_name
            pt1_summary_list.append(g)
        gweek = data.get("group_pt1_weekly_df")
        if gweek is not None and not gweek.empty:
            gw = gweek.copy()
            if "ClusterName" in gw.columns:
                gw["ClusterName"] = gw["ClusterName"].astype(str).str.strip() + "-" + client_name
            if "Cluster" in gw.columns:
                gw["Cluster"] = gw["Cluster"].astype(str).str.strip() + "-" + client_name
            pt1_weekly_list.append(gw)
    if not dfs:
        print("  [CLI] No client results to combine. Check per-client runs.")
        return
    combined = pd.concat(dfs, ignore_index=True)
    wholistic_pt1_summary = pd.concat(pt1_summary_list, ignore_index=True) if pt1_summary_list else pd.DataFrame()
    wholistic_pt1_weekly = pd.concat(pt1_weekly_list, ignore_index=True) if pt1_weekly_list else None
    if wholistic_pt1_weekly is not None and wholistic_pt1_weekly.empty:
        wholistic_pt1_weekly = None
    save_wholistic_report_data(
        combined, start_date, end_date,
        group_pt1_summary_df=wholistic_pt1_summary if not wholistic_pt1_summary.empty else None,
        group_pt1_weekly_df=wholistic_pt1_weekly,
    )
    print("  [CLI] Saved wholistic results; generating single HTML and Excel report...")

    # One wholistic HTML report (PT1 tables/charts show ProductType-ClientName e.g. Cameras-BaseballMonkey)
    out_path = generate_html_report(
        comparison_df=combined,
        client_label="All Clients (Wholistic)",
        show_main_table=True,
        cluster_summary_df=pd.DataFrame(),
        cluster_weekly_df=None,
        group_pt1_summary_df=wholistic_pt1_summary if not wholistic_pt1_summary.empty else pd.DataFrame(),
        group_pt1_weekly_df=wholistic_pt1_weekly,
        joined_df=None,  # PT1 bar charts use comparison_df's PT1 column when joined_df is None
    )
    if out_path and out_path.exists():
        import webbrowser
        webbrowser.open(out_path.as_uri())
        print(f"  [CLI] Opened wholistic HTML report: {out_path}")

    # One wholistic Excel: single sheet with full comparison table
    EXCEL_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    excel_path = EXCEL_DIR / f"All_Clients_Wholistic_COS_Analysis_{ts}.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        combined.to_excel(writer, sheet_name='COS Analysis', index=False)
    print(f"  [CLI] Wholistic Excel saved: {excel_path}")


# ============================================================================
# RUN COS PIPELINE FROM PRE-FETCHED DATA (for R-script / EDA_5CLIENTS_STANDALONE_R integration)
# ============================================================================

def run_cos_pipeline_from_data(
    client_name: str,
    gmc_df: pd.DataFrame,
    googleads_df: pd.DataFrame,
    ga4_df: pd.DataFrame,
    start_date: date,
    end_date: date,
    margin_data: pd.DataFrame,
    business_metrics: Dict[str, Any],
    use_cache: bool = True,
    log_file: Optional[Path] = None,
    pre_join_eda_path: Optional[Path] = None,
    ga4_original_df: Optional[pd.DataFrame] = None,
    skip_reports: bool = False,  # When True, skip HTML/Excel/stats; only save pkl (for wholistic run)
) -> None:
    """
    Run the COS analysis pipeline (Steps 3–9) using already-fetched GMC, Google Ads, and GA4 data.
    Used when the caller (e.g. EDA_5CLIENTS_STANDALONE_R) does the fetching with R-style fetchers
    and EDA, then passes DataFrames here for join, aggregation, analysis, and reporting.

    Args:
        client_name: Client name (must be in CLIENT_IDS for paths; used in join and reports)
        gmc_df: GMC products DataFrame (flattened, e.g. from R fetch_gmc)
        googleads_df: Google Ads DataFrame (9+ cols: Campaign Name, Date, Product Title, Cost, etc.)
        ga4_df: GA4 DataFrame (Date, Product Name, GA4 Revenue, GA4 Purchases)
        start_date: Analysis start date
        end_date: Analysis end date
        margin_data: Margin CSV loaded (Brand, Margin_Pct)
        business_metrics: Dict (aov, ltv, cogs_pct, shipping_pct, etc.)
        use_cache: Whether to use cached joined data
        log_file: If set, reconfigure logger to also write to this file
        pre_join_eda_path: If set, logged at end as Pre-Join EDA path; else "from caller (R write_report)"
    """
    global logger
    if log_file is not None:
        logger = setup_logger("COS_OVERSEND", log_file)

    gmc_df = gmc_df if gmc_df is not None else pd.DataFrame()
    googleads_df = googleads_df if googleads_df is not None else pd.DataFrame()
    ga4_df = ga4_df if ga4_df is not None else pd.DataFrame()

    # Rawdata EDA report (per client): describe the client's rawdata file (*_rawdata.txt) — COMMENTED OUT
    # try:
    #     rawdata_eda_path = generate_rawdata_eda_report(client_name, output_dir=REPORTS_DIR)
    #     if rawdata_eda_path is not None:
    #         logger.info(f"  📊 Rawdata EDA Report: {rawdata_eda_path}")
    # except Exception as e:
    #     logger.warning(f"  ⚠️  Failed to generate rawdata EDA report: {e}")

    # Step 3: Join data sources
    logger.info("\n" + "="*80)
    logger.info("STEP 3: JOINING DATA SOURCES")
    logger.info("="*80)
    logger.info("  [Join] Starting join (GMC + Google Ads + GA4)...")

    # Log product name overlap between GA4 and the other two datasets
    ga4_for_overlap = ga4_original_df if (ga4_original_df is not None and isinstance(ga4_original_df, pd.DataFrame) and not ga4_original_df.empty) else ga4_df
    log_product_name_overlap(gmc_df, googleads_df, ga4_for_overlap, client_label=client_name)

    # Join: GMC + Google Ads + GA4 (Option 1 product-level or Option 3 date+brand), plus rawdata margin merge when available.
    # When use_cache=True and joined_data cache exists, join is skipped and cached result is used; otherwise full join is performed.
    joined_df, from_cache = join_gmc_googleads_with_ga4_standalone(
        gmc_products=gmc_df,
        googleads_data=googleads_df,
        ga4_data=ga4_df,
        client_label=client_name,
        use_cache=use_cache
    )

    # Incremental data: if we loaded from cache and requested end_date is after max cached date, append new-date rows.
    if from_cache and not joined_df.empty and end_date is not None and "Date" in joined_df.columns:
        try:
            max_cached = pd.to_datetime(joined_df["Date"], errors="coerce").max()
            if pd.notna(max_cached):
                max_cached_date = max_cached.date() if hasattr(max_cached, "date") else max_cached
                if end_date > max_cached_date:
                    # Filter passed-in Ads/GA4 to dates after cache
                    ads_incr = pd.DataFrame()
                    if not googleads_df.empty and "Date" in googleads_df.columns:
                        ads_dates = pd.to_datetime(googleads_df["Date"], errors="coerce").dt.date
                        ads_incr = googleads_df.loc[ads_dates > max_cached_date].copy()
                    ga4_incr = pd.DataFrame()
                    if not ga4_df.empty and "Date" in ga4_df.columns:
                        ga4_dates = pd.to_datetime(ga4_df["Date"], errors="coerce").dt.date
                        ga4_incr = ga4_df.loc[ga4_dates > max_cached_date].copy()
                    if not ads_incr.empty or not ga4_incr.empty:
                        joined_incr, _ = join_gmc_googleads_with_ga4_standalone(
                            gmc_products=gmc_df,
                            googleads_data=ads_incr if not ads_incr.empty else pd.DataFrame(),
                            ga4_data=ga4_incr if not ga4_incr.empty else pd.DataFrame(),
                            client_label=client_name,
                            use_cache=False,
                            save_to_cache=False,
                        )
                        if not joined_incr.empty:
                            merged = pd.concat([joined_df, joined_incr], ignore_index=True)
                            key_cols = [c for c in ["Date", "Normalized_Product_Name", "Brand", "Product Name"] if c in merged.columns]
                            merged = merged.drop_duplicates(subset=key_cols, keep="last").sort_values("Date").reset_index(drop=True)
                            cache_path = get_cache_path("joined_data", client_name)
                            save_cached_data(merged, cache_path)
                            joined_df = merged
                            logger.info(f"  [Incremental] Appended {len(joined_incr):,} rows for dates after {max_cached_date}; merged {len(merged):,} rows saved to cache.")
                        else:
                            logger.info(f"  [Incremental] Join produced no new rows for dates after {max_cached_date}; joined cache unchanged.")
                    else:
                        logger.info(
                            f"  [Incremental] No Ads/GA4 rows for dates after {max_cached_date} — joined cache not updated. "
                            "Run with a later end_date and ensure Ads/GA4 are fetched for that range (or use --no-cache for Ads/GA4)."
                        )
        except Exception as e:
            logger.warning(f"  ⚠️  Incremental append failed: {e}")

    # write_joined_with_rawdata_structure_report(joined_df, client_name)  # EDA report — commented out

    # Post-join (with rawdata) EDA: dataset after first join + rawdata margin merge — COMMENTED OUT
    # post_join_with_rawdata_eda_path = None
    # try:
    #     post_join_with_rawdata_eda_path = generate_post_join_with_rawdata_eda_report(
    #         joined_df, client_label=client_name, output_dir=REPORTS_DIR
    #     )
    #     if post_join_with_rawdata_eda_path is not None:
    #         logger.info(f"  📊 Post-Join (With Rawdata) EDA Report: {post_join_with_rawdata_eda_path}")
    # except Exception as e:
    #     logger.warning(f"  ⚠️  Failed to generate post-join-with-rawdata EDA report: {e}")

    # After join (whether from cache or fresh): enrich with unified revenue. Default = Ads Conversion Value (USD);
    # for product/date in GA4 we override with GA4 Revenue. No rows dropped; adds 'Revenue (USD)' and 'Revenue Source'.
    if ga4_original_df is not None and isinstance(ga4_original_df, pd.DataFrame):
        try:
            joined_df = enrich_revenue_with_ga4(joined_df, ga4_original_df)
        except Exception as e:
            logger.warning(f"  ⚠️  Revenue enrichment failed: {e}")
    
    if joined_df.empty:
        logger.error("  ❌ Join failed - no data to analyze")
        return

    # Add grouping dimensions (Price_Range, PT1–PT4) for second HTML table
    try:
        joined_df = add_grouping_columns(joined_df.copy())
        logger.info("  [Grouping] Added Price_Range, PT1–PT4 to joined data.")
    except Exception as e:
        logger.warning(f"  ⚠️  Grouping columns failed: {e}")

    # Generate a post‑join EDA report — COMMENTED OUT
    post_join_eda_path = None
    # try:
    #     post_join_eda_path = generate_post_join_eda_report(joined_df, client_label=client_name)
    # except Exception as e:
    #     logger.warning(f"  ⚠️  Failed to generate post‑join EDA report: {e}")
    
    # Step 4: Aggregate by brand
    logger.info("\n" + "="*80)
    logger.info("STEP 4: AGGREGATING BY BRAND")
    logger.info("="*80)
    logger.info("  [Aggregate] Starting aggregation (by product or brand)...")
    aggregated_df, unmatched_df = aggregate_by_brand(joined_df, client_label=client_name)
    
    # Normalize: downstream expects 'Brand'; GMC/join may provide 'brand'
    if "Brand" not in aggregated_df.columns and "brand" in aggregated_df.columns:
        aggregated_df = aggregated_df.rename(columns={"brand": "Brand"})
    
    if aggregated_df.empty:
        logger.error("  ❌ Aggregation failed - no data to analyze")
        return

    # First group table: price bands from K-Means (per-entity mean price)
    entity_to_cluster_id: Dict[str, str] = {}
    cluster_id_to_name: Dict[str, str] = {}
    cluster_entity_df: Optional[pd.DataFrame] = None
    entity_col = next(
        (c for c in ["Product Name", "Normalized_Product_Name", "Product Title", "Product"]
        if c in joined_df.columns and joined_df[c].notna().any()),
        None,
    )
    if entity_col is None:
        entity_col = next((c for c in ["Brand", "brand"] if c in joined_df.columns), None)
    price_col = next(
        (c for c in joined_df.columns if str(c).lower().replace(" ", "") in ("price.value", "pricevalue", "price")),
        None,
    )
    if entity_col and price_col and SKLEARN_AVAILABLE and KMeans is not None:
        try:
            entity_to_cluster_id, cluster_id_to_name, _k, cluster_entity_df = cluster_entities_by_price(
                joined_df, entity_col, price_col, k=3, k_max=6
            )
            if entity_to_cluster_id:
                joined_df = joined_df.copy()
                joined_df["Cluster"] = joined_df[entity_col].astype(str).str.strip().map(entity_to_cluster_id)
                n_with = joined_df["Cluster"].notna().sum()
                logger.info(f"  [Grouping] Price bands (K-Means): {len(cluster_id_to_name)} bands, {n_with:,} rows")
        except Exception as e:
            logger.warning(f"  ⚠️  Price K-Means failed: {e}")
            entity_to_cluster_id = {}
            cluster_id_to_name = {}
    if not cluster_id_to_name or "Cluster" not in joined_df.columns:
        joined_df = joined_df.copy()
        joined_df["Cluster"] = "All"
        cluster_id_to_name = {"All": "All"}
        logger.info("  [Grouping] Price bands unavailable; first table will show single 'All' row.")
    
    # Step 5: Prepare historical data for modeling
    logger.info("\n" + "="*80)
    logger.info("STEP 5: PREPARING HISTORICAL DATA FOR MODELING")
    logger.info("="*80)
    
    # Use joined_df (before aggregation) for time-series modeling, not aggregated_df
    historical_data = prepare_historical_data_for_modeling(joined_df, client_label=client_name)
    
    # Step 6: Statistical analysis
    logger.info("\n" + "="*80)
    logger.info("STEP 6: STATISTICAL ANALYSIS")
    logger.info("="*80)
    
    analysis_results = analyze_historical_data_for_cos_improvement(historical_data, client_label=client_name, business_metrics=business_metrics)

    # ---------------------------------------------------------------------
    # Run multivariate modeling (product-level) to populate Multi Target / Multi Rel in HTML.
    # Uses joined_df (before aggregation); prepares X/y, tests models, computes COS per entity.
    # ---------------------------------------------------------------------
    analysis_results['multivariate_model'] = None
    analysis_results['multivariate_cos_per_entity'] = {}
    analysis_results['multivariate_confidence'] = 0.0
    try:
        prep = prepare_product_level_data_for_modeling(joined_df, margin_data=margin_data, business_metrics=business_metrics)
        if len(prep) >= 5:
            X, y, feature_names, dates_arr, df_meta = prep[0], prep[1], prep[2], prep[3], prep[4]
        else:
            X, y, feature_names, dates_arr, df_meta = None, None, [], None, None
        if X is not None and y is not None and len(y) >= 30 and df_meta is not None:
            multi_res = test_multivariate_models(X, y, feature_names=feature_names, dates=dates_arr)
            if multi_res and multi_res.get('fitted_model') is not None:
                # Use scaled 50-feature matrix for COS (multi-script logic: runtime top-M + scaling)
                sel_idx = multi_res.get('selected_indices') or []
                scaler = multi_res.get('scaler')
                if sel_idx and scaler is not None:
                    X_50 = X[:, sel_idx]
                    X_50_scaled = scaler.transform(X_50)
                else:
                    X_50_scaled = X
                margin_map = None
                if margin_data is not None and not margin_data.empty and 'Brand' in margin_data.columns and 'Margin_Pct' in margin_data.columns:
                    valid = margin_data['Margin_Pct'].notna() & (margin_data['Margin_Pct'] >= 0) & (margin_data['Margin_Pct'] <= 100)
                    if valid.any():
                        _m = margin_data.loc[valid].copy()
                        _m['_k'] = _m['Brand'].astype(str).str.strip().str.lower()
                        margin_map = _m.drop_duplicates('_k').set_index('_k')['Margin_Pct'].to_dict()
                multi_cos_dict, multi_conf, multi_per_brand = compute_multivariate_cos_per_entity(
                    multi_res['fitted_model'], X_50_scaled, df_meta,
                    multi_res.get('holdout_r2', 0.0),
                    multi_res.get('overfitting_flag', False),
                    margin_map=margin_map,
                    business_metrics=business_metrics
                )
                analysis_results['multivariate_model'] = multi_res
                analysis_results['multivariate_cos_per_entity'] = multi_cos_dict
                analysis_results['multivariate_cos_per_brand'] = multi_per_brand
                analysis_results['multivariate_confidence'] = multi_conf
                # Multivariate COS per cluster (when Cluster in df_meta): aggregate predictions by Cluster
                if 'Cluster' in df_meta.columns and multi_res.get('fitted_model') is not None:
                    try:
                        pred = multi_res['fitted_model'].predict(X_50_scaled)
                        df_meta_c = df_meta.copy()
                        df_meta_c['_pred_rev'] = np.maximum(pred, 1e-9)
                        df_meta_c['Cost'] = pd.to_numeric(df_meta_c['Cost'], errors='coerce').fillna(0)
                        agg_cluster = df_meta_c.groupby('Cluster', as_index=False).agg({'Cost': 'sum', '_pred_rev': 'sum'})
                        multi_per_cluster = {}
                        for _, row in agg_cluster.iterrows():
                            cid = str(row['Cluster']).strip()
                            cost = float(row['Cost'])
                            pr = float(row['_pred_rev'])
                            if pr > 0 and cid:
                                cos = min(100.0, max(0.0, (cost / pr) * 100))
                                multi_per_cluster[cid] = (cos, multi_conf)
                        analysis_results['multivariate_cos_per_cluster'] = multi_per_cluster
                        logger.info(f"  ✅ Multivariate per cluster: {len(multi_per_cluster)} clusters")
                    except Exception as ec:
                        logger.debug(f"  [Multivariate] cluster aggregation: {ec}")
                        analysis_results['multivariate_cos_per_cluster'] = {}
                else:
                    analysis_results['multivariate_cos_per_cluster'] = {}
                # Per-product and per-brand multi using top-K features from global model (X_50_scaled, 50 feature names)
                top_k = multi_res.get('top_k_feature_names') or []
                sel_names = multi_res.get('selected_feature_names') or feature_names
                if top_k and len(sel_names) >= len(top_k) and X_50_scaled.shape[1] == len(sel_names):
                    multi_pe_topk = compute_per_entity_multivariate_topk(
                        X_50_scaled, y, df_meta, dates_arr, sel_names, top_k,
                        min_n=30, margin_map=margin_map, business_metrics=business_metrics
                    )
                    multi_pb_topk = compute_per_brand_multivariate_topk(
                        X_50_scaled, y, df_meta, dates_arr, sel_names, top_k,
                        min_n=30, margin_map=margin_map, business_metrics=business_metrics
                    )
                    analysis_results['multivariate_per_entity_cos_rel'] = multi_pe_topk
                    analysis_results['multivariate_per_brand_cos_rel'] = multi_pb_topk
                    logger.info(f"  ✅ Multi per product (top-K): {len(multi_pe_topk)} entities; per brand: {len(multi_pb_topk)} brands")
                else:
                    analysis_results['multivariate_per_entity_cos_rel'] = {}
                    analysis_results['multivariate_per_brand_cos_rel'] = {}
                logger.info(f"  ✅ Multivariate: {len(multi_cos_dict)} entities with Multi Target; holdout R²={multi_conf:.4f}")
            else:
                logger.info("  ⚠️  Multivariate: no fitted model (skipped or failed)")
        else:
            logger.info("  ⚠️  Multivariate: insufficient data (need ≥30 rows with positive revenue, df_meta)")
    except Exception as e:
        logger.warning(f"  ⚠️  Multivariate modeling failed: {e}")

    # Step 7: Calculate ideal COS targets and compare
    logger.info("\n" + "="*80)
    logger.info("STEP 7: CALCULATING COS TARGETS AND COMPARING")
    logger.info("="*80)
    comparison_df = compute_comparison_df_with_ideal_cos(
        aggregated_df, margin_data, business_metrics, analysis_results, client_label=client_name
    )

    # Log data limitations per client (live: Cost/Conversion Value zeros; GA4 overlap; margin coverage)
    try:
        log_data_limitations_for_cos(joined_df, comparison_df, client_label=client_name)
    except Exception as e:
        logger.warning(f"  ⚠️  Failed to log data limitations: {e}")

    # Step 8: Identify overspenders/underspenders
    logger.info("\n" + "="*80)
    logger.info("STEP 8: IDENTIFYING OVERSENDERS & UNDERSPENDERS")
    logger.info("="*80)
    
    brand_models = analysis_results.get('brand_models', {})
    final_df = identify_overspenders_underspenders(
        comparison_df,
        brand_models,
        client_label=client_name
    )
    
    # Keep only products/entities for which we have data to calculate Actual COS and/or Target COS (or both)
    ac = pd.to_numeric(final_df.get('Actual_COS'), errors='coerce')
    ic = pd.to_numeric(final_df.get('Ideal_COS'), errors='coerce')
    has_actual = ac.notna() & np.isfinite(ac)
    has_target = ic.notna()
    keep_mask = has_actual | has_target
    before_count = len(final_df)
    final_df = final_df.loc[keep_mask].copy()
    dropped = before_count - len(final_df)
    if dropped > 0:
        logger.info(f"  ✅ Showing only entities with data for Actual and/or Target COS: {len(final_df):,} rows (excluded {dropped:,} with neither)")
    else:
        logger.info(f"  ✅ All {len(final_df):,} entities have data for Actual and/or Target COS")
    
    # Log final_df columns to verify COS method columns are present
    logger.info(f"  📊 Final DataFrame columns: {list(final_df.columns)}")
    if 'COS_Method_Used' in final_df.columns:
        logger.info(f"  ✅ COS_Method_Used column found in final_df")
        logger.info(f"     Sample values: {final_df['COS_Method_Used'].head(3).tolist()}")
    else:
        logger.warning(f"  ⚠️  COS_Method_Used column NOT found in final_df")
    if 'COS_Confidence_Pct' in final_df.columns:
        logger.info(f"  ✅ COS_Confidence_Pct column found in final_df")
        logger.info(f"     Sample values: {final_df['COS_Confidence_Pct'].head(3).tolist()}")
    else:
        logger.warning(f"  ⚠️  COS_Confidence_Pct column NOT found in final_df")
    
    # Step 9: Generate reports
    logger.info("\n" + "="*80)
    logger.info("STEP 9: GENERATING REPORTS")
    logger.info("="*80)
    
    brand_weekly_df = build_brand_weekly_for_html(joined_df, final_df, client_label=client_name)
    if brand_weekly_df is not None:
        logger.info(f"  ✅ Built weekly COS series: {len(brand_weekly_df):,} rows, {brand_weekly_df['Brand'].nunique()} entities")

    # Group tables: only products that pass the 1st HTML table; no ML/Multi re-run — group and average
    # Ensure joined_df has "Entity" so we can match to final_df (aggregation sets Entity from Product/Brand)
    if "Entity" not in joined_df.columns:
        joined_df = joined_df.copy()
        for c in ["Product", "Product Name", "Normalized_Product_Name", "Brand", "brand"]:
            if c in joined_df.columns:
                joined_df["Entity"] = joined_df[c].astype(str).str.strip()
                break
    display_table = get_html_display_table(final_df)
    entity_col_display = next(
        (c for c in ["Entity", "Brand", "Product Name", "Normalized_Product_Name", "Product"] if c in display_table.columns),
        None,
    )
    # Use entity column that exists in BOTH final_df and joined_df so merge succeeds
    entity_col_for_group = entity_col_display if (entity_col_display and entity_col_display in joined_df.columns) else next(
        (c for c in ["Entity", "Brand", "Product Name", "Normalized_Product_Name", "Product", "brand"] if c in final_df.columns and c in joined_df.columns),
        None,
    )
    reliable_entities = None
    if entity_col_for_group and not display_table.empty:
        reliable_entities = set(display_table[entity_col_for_group].astype(str).str.strip().dropna().unique())
        logger.info(f"  [Group tables] Using {len(reliable_entities):,} entities from 1st table (column: {entity_col_for_group})")
    cluster_summary_df = pd.DataFrame()
    cluster_weekly_df = None
    group_pt1_summary_df = pd.DataFrame()
    group_pt1_weekly_df = None
    if cluster_id_to_name and "Cluster" in joined_df.columns and entity_col_for_group:
        try:
            cluster_summary_df = build_group_summary_from_per_product(
                final_df, joined_df, entity_col_for_group, cluster_id_to_name, reliable_entities=reliable_entities,
            )
            if not cluster_summary_df.empty:
                cluster_weekly_df = build_cluster_weekly_for_html(joined_df, cluster_summary_df, reliable_entities=reliable_entities)
                if cluster_weekly_df is not None:
                    logger.info(f"  ✅ Price bands summary: {len(cluster_summary_df)} groups (averages from 1st table); weekly: {len(cluster_weekly_df):,} rows")
                else:
                    logger.info(f"  ✅ Price bands summary: {len(cluster_summary_df)} groups (averages from 1st table)")
        except Exception as e:
            logger.warning(f"  ⚠️  Price bands summary/weekly failed: {e}")

    # Second group table: by product type (PT1), same passed entities only, averages from 1st table
    if "PT1" in joined_df.columns and entity_col_for_group:
        try:
            j_pt1 = joined_df.copy()
            j_pt1["Cluster"] = j_pt1["PT1"].fillna("Unknown").astype(str).str.strip()
            pt1_names = {v: v for v in j_pt1["Cluster"].dropna().unique()}
            group_pt1_summary_df = build_group_summary_from_per_product(
                final_df, j_pt1, entity_col_for_group, pt1_names, reliable_entities=reliable_entities,
            )
            if not group_pt1_summary_df.empty:
                group_pt1_weekly_df = build_cluster_weekly_for_html(j_pt1, group_pt1_summary_df, reliable_entities=reliable_entities)
                logger.info(f"  ✅ Product type (PT1) summary: {len(group_pt1_summary_df)} groups (averages from 1st table)")
        except Exception as e:
            logger.warning(f"  ⚠️  PT1 summary/weekly failed: {e}")

    if not skip_reports:
        html_file = generate_html_report(
            final_df, client_label=client_name, unmatched_df=unmatched_df, business_metrics=business_metrics,
            brand_weekly_df=brand_weekly_df, joined_df=joined_df,
            cluster_summary_df=cluster_summary_df if not cluster_summary_df.empty else None,
            cluster_weekly_df=cluster_weekly_df,
            group_pt1_summary_df=group_pt1_summary_df if not group_pt1_summary_df.empty else None,
            group_pt1_weekly_df=group_pt1_weekly_df,
        )
        stats_file = generate_statistical_methods_report(analysis_results, client_label=client_name, comparison_df=final_df)
    else:
        html_file = None
        stats_file = None

    # Save Excel: only HTML table 2 (Price Groups) and table 3 (Product Type Groups) — skip when skip_reports (wholistic)
    excel_file = None
    if not skip_reports:
        def _excel_group_sheet(df: pd.DataFrame, name_col: str) -> pd.DataFrame:
            """Build display DataFrame for one group summary sheet (columns aligned with HTML tables 2/3)."""
            display_columns = [
                name_col, "n products", "Actual COS", "Expected COS", "Headroom", "Scale Conf.",
                "Total Spend", "Total Revenue", "Min Spend", "Max Spend", "Min Revenue", "Max Revenue",
            ]
            if df is None or df.empty:
                return pd.DataFrame(columns=display_columns)
            out = df.copy()
            out[name_col] = out["ClusterName"] if "ClusterName" in out.columns else out["Cluster"].astype(str)
            internal = [
                "n_products", "Actual_COS", "Expected_COS", "Headroom", "Scale_Confidence",
                "Total_Spend", "Total_Revenue", "Min_Spend", "Max_Spend", "Min_Revenue", "Max_Revenue",
            ]
            rename = {
                "n_products": "n products", "Actual_COS": "Actual COS", "Expected_COS": "Expected COS",
                "Scale_Confidence": "Scale Conf.", "Total_Spend": "Total Spend", "Total_Revenue": "Total Revenue",
                "Min_Spend": "Min Spend", "Max_Spend": "Max Spend", "Min_Revenue": "Min Revenue", "Max_Revenue": "Max Revenue",
            }
            existing = [name_col] + [c for c in internal if c in out.columns]
            out = out[existing].copy()
            out = out.rename(columns=rename)
            return out

        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        excel_file = EXCEL_DIR / f"{client_name.replace(' ', '_')}_COS_Analysis_{ts}.xlsx"
        price_df = _excel_group_sheet(cluster_summary_df, "Group")
        pt1_df = _excel_group_sheet(group_pt1_summary_df, "Product type")
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
            price_df.to_excel(writer, sheet_name='Price Groups', index=False)
            pt1_df.to_excel(writer, sheet_name='Product Type Groups', index=False)
        logger.info(f"  ✅ Excel report saved: {excel_file.name} (Price Groups + Product Type Groups)")
    # Save report data so user can load existing and regenerate HTML without re-running analysis
    try:
        saved_path = save_cos_report_data(
            client_name=client_name,
            start_date=start_date,
            end_date=end_date,
            final_df=final_df,
            cluster_summary_df=cluster_summary_df,
            cluster_weekly_df=cluster_weekly_df,
            group_pt1_summary_df=group_pt1_summary_df,
            group_pt1_weekly_df=group_pt1_weekly_df,
            business_metrics=business_metrics,
            unmatched_df=unmatched_df,
            brand_weekly_df=brand_weekly_df,
            joined_df=joined_df,
        )
        logger.info(f"  💾 Report data saved for --load-existing: {saved_path.name}")
    except Exception as e:
        logger.warning(f"  ⚠️  Could not save report data for load-existing: {e}")

    logger.info("\n" + "="*80)
    logger.info("ANALYSIS COMPLETE")
    logger.info("="*80)
    if skip_reports:
        logger.info("  💾 Data saved for wholistic report (no per-client HTML/Excel).")
    else:
        logger.info(f"  📄 HTML Report: {html_file}")
        logger.info(f"  📊 Excel Report: {excel_file}")
        logger.info(f"  📈 Statistical Methods Report: {stats_file}")
        logger.info(f"  📝 Console Log: {log_file}")
        if post_join_eda_path is not None:
            logger.info(f"  📊 Post-Join EDA Report: {post_join_eda_path}")
        if pre_join_eda_path is not None:
            logger.info(f"  📊 Pre-Join EDA Report: {pre_join_eda_path}")
        else:
            logger.info("  📊 Pre-Join EDA Report: from caller (R write_report)")


# ============================================================================
# MAIN FUNCTION (fetch + pre-join EDA + run_cos_pipeline_from_data)
# ============================================================================

def main(
    client_name: str,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    use_cache: bool = True,  # Default: use cached data when available; fetch fresh only when cache is missing
    load_existing: bool = False,  # If True, load saved report data and regenerate HTML only (no re-run)
    skip_reports: bool = False,  # When True, run pipeline and save pkl only; no per-client HTML/Excel (for wholistic)
) -> None:
    """
    Main execution function: load margin, fetch GMC/Ads/GA4, generate pre-join EDA,
    then run the COS pipeline (join → aggregate → analysis → reports) via run_cos_pipeline_from_data.
    When load_existing=True, skip fetch and pipeline; load saved results and regenerate HTML only.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # log_file = REPORTS_DIR / f"{client_name.replace(' ', '_')}_Console_Log_{timestamp}.txt"
    log_file = None  # Console log .txt creation commented out
    global logger
    logger = setup_logger("COS_OVERSEND", log_file)

    logger.info("="*80)
    logger.info(f"COS OVERSEND/UNDERSPEND ANALYZER - {client_name}")
    logger.info("="*80)
    print(f"  ========== Processing: {client_name} ==========")
    # logger.info(f"  📝 Log file: {log_file}")

    if client_name not in CLIENT_IDS:
        logger.error(f"  ❌ Client '{client_name}' not found in CLIENT_IDS")
        return

    # Option: load previously saved report data and regenerate HTML only (no API fetch, no re-analysis)
    if load_existing:
        data = load_saved_cos_results(client_name)
        if data is None:
            logger.warning("  No saved report data found. Run full analysis first (without --load-existing).")
            return
        logger.info("  Loading existing report data (--load-existing); regenerating HTML only.")
        _cs = data.get("cluster_summary_df")
        cs = pd.DataFrame() if _cs is None or (isinstance(_cs, pd.DataFrame) and _cs.empty) else _cs
        _pt1 = data.get("group_pt1_summary_df")
        pt1 = pd.DataFrame() if _pt1 is None or (isinstance(_pt1, pd.DataFrame) and _pt1.empty) else _pt1
        _cluster_weekly = data.get("cluster_weekly_df")
        _pt1_weekly = data.get("group_pt1_weekly_df")
        has_cluster = not cs.empty
        has_pt1 = not pt1.empty
        has_cluster_weekly = _cluster_weekly is not None and isinstance(_cluster_weekly, pd.DataFrame) and not _cluster_weekly.empty
        has_pt1_weekly = _pt1_weekly is not None and isinstance(_pt1_weekly, pd.DataFrame) and not _pt1_weekly.empty
        if has_cluster or has_pt1:
            logger.info(f"  Saved group data: price bands table={has_cluster} ({len(cs)} rows), PT1 table={has_pt1} ({len(pt1)} rows), price band chart={has_cluster_weekly}, PT1 chart={has_pt1_weekly}.")
        else:
            logger.info("  No saved group tables (price band / PT1). Run a full analysis once for this client to save them; then load-existing will show the 2 tables and 2 charts.")
        html_file = generate_html_report(
            comparison_df=data["final_df"],
            client_label=data["client_name"],
            unmatched_df=data.get("unmatched_df"),
            business_metrics=data.get("business_metrics"),
            brand_weekly_df=data.get("brand_weekly_df"),
            joined_df=data.get("joined_df"),
            cluster_summary_df=cs if not cs.empty else None,
            cluster_weekly_df=_cluster_weekly if has_cluster_weekly else None,
            group_pt1_summary_df=pt1 if not pt1.empty else None,
            group_pt1_weekly_df=_pt1_weekly if has_pt1_weekly else None,
        )
        logger.info(f"  HTML report regenerated: {html_file}")
        return

    client_ids = CLIENT_IDS[client_name]
    merchant_id = client_ids.get('merchant_id')
    customer_id = client_ids.get('customer_id')
    ga4_id = client_ids.get('ga4_id')

    if end_date is None:
        end_date = date.today()
    if start_date is None:
        if use_cache:
            start_date = determine_oldest_available_date(client_name)
            logger.info(f"  📅 start_date: {start_date} (oldest from cache when available)")
        else:
            # Per-client oldest available date (from oldest_dates_discovery.py); fallback to 1-year lookback
            known_oldest = OLDEST_DATE_BY_CLIENT.get(client_name)
            if known_oldest is not None:
                start_date = known_oldest
                logger.info(f"  📅 start_date: {start_date} (oldest from discovery config)")
            else:
                start_date = end_date - timedelta(days=LOOKBACK_DAYS)
                logger.info(f"  📅 start_date: {start_date} (last {LOOKBACK_DAYS} days / 1 year, no discovery config)")
    if start_date > end_date:
        start_date = end_date

    logger.info(f"  📅 Date Range: {start_date} to {end_date}")
    logger.info(f"  💾 use_cache: {use_cache}")
    if not use_cache:
        logger.info(f"  🔄 FRESH FETCH MODE: EDA-style download (same method as standalone script), no cache")
        logger.info(f"     • Google Ads: single request, full date range from {start_date} to {end_date}")
    else:
        logger.info(f"  💾 CACHE MODE: Using cached data when available (faster but may use stale data)")

    logger.info("\n" + "="*80)
    logger.info("STEP 1: LOADING MARGIN DATA")
    logger.info("="*80)
    margin_data = load_margin_data(client_name)
    business_metrics = load_business_metrics(client_name, margin_data=margin_data)

    logger.info("\n" + "="*80)
    logger.info("STEP 2: FETCHING DATA FROM APIs")
    logger.info("="*80)
    try:
        full_cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
        ads_cfg = full_cfg.get("ads") or {}
    except Exception as e:
        logger.error(f"  [Config] Failed to load {CONFIG_PATH}: {e}")
        raise
    if ads_cfg.get("refresh_token") and ads_cfg.get("client_id") and ads_cfg.get("client_secret"):
        access_token = fetch_access_token(ads_cfg)
    else:
        _oauth = load_oauth_config()
        access_token = fetch_access_token(_oauth)
    if ads_cfg.get("developer_token"):
        config_for_ads = ads_cfg
    else:
        config_for_ads = load_oauth_config()

    gmc_cfg = full_cfg.get("gmc") if full_cfg else None

    gmc_products = None
    if merchant_id:
        gmc_products = fetch_gmc_products_standalone(
            merchant_id=merchant_id, use_cache=use_cache, client_label=client_name, gmc_cfg_from_yaml=gmc_cfg
        )
    googleads_data, ads_diag = None, None
    if customer_id:
        if use_cache:
            googleads_data, ads_diag = fetch_google_ads_shopping_performance_standalone(
                customer_id=customer_id, config=config_for_ads, access_token=access_token,
                start_date=start_date, end_date=end_date, use_cache=True, client_label=client_name
            )
        else:
            googleads_data, ads_diag = fetch_google_ads_eda_style(
                customer_id=customer_id, config=config_for_ads, access_token=access_token,
                start_date=start_date, end_date=end_date, client_label=client_name
            )
    ga4_data = None
    if ga4_id:
        ga4_client = ga4_authenticate_standalone()
        if ga4_client:
            ga4_data = fetch_ga4_product_data_standalone(
                ga4_id=ga4_id, client=ga4_client, start_date=start_date, end_date=end_date,
                use_cache=use_cache, client_label=client_name
            )

    # STEP 2.5: Pre-join EDA report — COMMENTED OUT
    # logger.info("\n" + "="*80)
    # logger.info("STEP 2.5: GENERATING PRE-JOIN EDA REPORT")
    # logger.info("="*80)
    gmc_df = gmc_products if gmc_products is not None else pd.DataFrame()
    googleads_df = googleads_data if googleads_data is not None else pd.DataFrame()
    ga4_df = ga4_data if ga4_data is not None else pd.DataFrame()
    # pre_join_eda_file = generate_pre_join_eda_report(
    #     gmc_df=gmc_df, googleads_df=googleads_df, ga4_df=ga4_df,
    #     client_label=client_name, googleads_diagnostics=ads_diag
    # )

    # When mirroring EDA logic, GA4 data is downloaded but not used in the join.  Pass an empty DataFrame
    # into the COS pipeline to ensure GA4 revenue is not merged into the joined dataset.
    run_cos_pipeline_from_data(
        client_name=client_name,
        gmc_df=gmc_df,
        googleads_df=googleads_df,
        # Pass an empty DataFrame for ga4_df to the join so that GA4 data does not reduce the joined size
        ga4_df=pd.DataFrame(),
        start_date=start_date,
        end_date=end_date,
        margin_data=margin_data,
        business_metrics=business_metrics,
        use_cache=use_cache,
        log_file=log_file,
        pre_join_eda_path=None,  # pre_join_eda_file — EDA report commented out
        # Provide the original GA4 data for revenue enrichment (but not for joining)
        ga4_original_df=ga4_data if ga4_data is not None else None,
        skip_reports=skip_reports,
    )


if __name__ == "__main__":
    import sys

    # Default: use_cache=True — for each client, use cached data (GMC, Ads, GA4, joined) when available;
    # only clients that do NOT have cache will trigger a fresh gather from APIs. No re-gather for cached clients.
    # Use --no-cache or --fresh to force a full fresh fetch (ignore cache) for all clients.
    use_cache = True
    args = list(sys.argv[1:])
    if "--cache" in args or "--use-cache" in args:
        for flag in ("--cache", "--use-cache"):
            if flag in args:
                args.remove(flag)
                use_cache = True
                break
    for flag in ("--no-cache", "--fresh"):
        if flag in args:
            args.remove(flag)
            use_cache = False
            break

    # Parse --clear-cache: delete cache files for the clients about to run (fresh start)
    clear_cache = False
    if "--clear-cache" in args:
        args.remove("--clear-cache")
        clear_cache = True

    # Parse --load-existing: load saved report data and regenerate HTML only (no re-run)
    load_existing = False
    if "--load-existing" in args:
        args.remove("--load-existing")
        load_existing = True

    # Parse --wholistic-load: load saved wholistic results and display HTML (no re-run, no prompt)
    if "--wholistic-load" in args or "--load-wholistic" in args:
        for flag in ("--wholistic-load", "--load-wholistic"):
            if flag in args:
                args.remove(flag)
        run_wholistic_analysis(load_existing_only=True)
        sys.exit(0)

    # Parse --check-cache: report which cache files exist for each client (GMC, Ads, GA4, Joined_Base, Joined), then exit
    if "--check-cache" in args:
        args.remove("--check-cache")
        client_list = list(CLIENT_IDS.keys()) if not args else [c.strip() for c in args if c.strip()]
        df = check_cache_for_all_clients(client_list=client_list)
        print("\n  Cache status (per client, per source):")
        print(df.to_string(index=False))
        print(f"\n  Cache dir: {CACHE_DIR}")
        sys.exit(0)

    # No client args: interactive menu to select one client or All. With args: run those clients once (or "all").
    client_list_ordered = list(CLIENT_IDS.keys())
    if args:
        # Allow "all" or "All" to run every client (either alone or with other args)
        stripped = [c.strip() for c in args if c.strip()]
        if any(s.lower() == "all" for s in stripped):
            clients = list(CLIENT_IDS.keys())
        else:
            clients = stripped
        interactive = False
    else:
        clients = []
        interactive = True

    if clear_cache and clients:
        for c in clients:
            safe = c.replace(" ", "_").replace("/", "_")
            files = list(CACHE_DIR.glob(f"{safe}_*.pkl"))
            for f in files:
                try:
                    f.unlink()
                except FileNotFoundError:
                    pass
            print(f"  [CLI] --clear-cache: removed cache file(s) for {c}.")

    # One-time: skip old cache for GoalieMonkey, HockeyMonkey, HockeyMonkey CA so they run fresh and get new joined_data.
    # After this run they will have new cache and use it normally next time.
    _sentinel = CACHE_DIR / ".cleared_limited_clients_once"
    if not _sentinel.exists():
        for c in SKIP_CACHE_ONCE_CLIENTS:
            safe = c.replace(" ", "_").replace("/", "_")
            files = list(CACHE_DIR.glob(f"{safe}_*.pkl"))
            for f in files:
                try:
                    f.unlink()
                except FileNotFoundError:
                    pass
            if files:
                print(f"  [CLI] One-time: cleared cache for {c} (so this run fetches fresh).")
        try:
            _sentinel.touch()
        except Exception:
            pass

    _re_gather_once_sentinel = CACHE_DIR / ".re_gather_once_micro_simple_grover"
    def run_one_client(client_name: str) -> None:
        # One-time re-gather for RE_GATHER_ONCE_CLIENTS (old/broken cache); after that use cache normally.
        use_cache_this = use_cache
        if client_name in RE_GATHER_ONCE_CLIENTS and use_cache and not _re_gather_once_sentinel.exists():
            use_cache_this = False
            print(f"  [CLI] {client_name}: one-time re-gather from start (replacing old cache), then re-caching.")
        try:
            main(client_name=client_name, use_cache=use_cache_this, load_existing=load_existing)
            if not use_cache_this and client_name in RE_GATHER_ONCE_CLIENTS:
                try:
                    _re_gather_once_sentinel.touch()
                except Exception:
                    pass
        except Exception as e:
            print(f"  [CLI] ❌ Failed for client {client_name!r}: {e}")
            import traceback
            traceback.print_exc()

    if interactive:
        # Interactive mode: loop so user can do wholistic then choose per-client (or run again)
        while True:
            # First ask Wholistic vs Per-client
            print("\n  Choose analysis mode:")
            print("    1. Wholistic analysis (all clients together, last 1 year; one combined HTML report; results saved for later)")
            print("    2. Per-client (run or load one client at a time, current flow)")
            while True:
                try:
                    mode_first = input("  Enter 1 or 2 [default 2]: ").strip().lower() or "2"
                except EOFError:
                    mode_first = "2"
                if mode_first in ("1", "2"):
                    break
                print("  Please enter 1 or 2.")
            if mode_first == "1":
                run_wholistic_analysis(load_existing_only=None)
                print("\n" + "=" * 60)
                try:
                    cont = input("  Do you want to run again / choose mode again? (y/n): ").strip().lower()
                except EOFError:
                    cont = "n"
                if cont not in ("y", "yes"):
                    print("  [CLI] Done.")
                    sys.exit(0)
                continue  # ask 1 vs 2 again
            # Per-client: ask load existing vs run new, then show client menu
            if mode_first == "2":
                print("\n  What do you want to do?")
                print("    1. Run new analysis (full pipeline: fetch data, run ML, generate reports)")
                print("    2. Load historical results (regenerate HTML only from last saved run)")
                while True:
                    try:
                        mode_choice = input("  Enter 1 or 2 [default 1]: ").strip() or "1"
                    except EOFError:
                        mode_choice = "1"
                    if mode_choice in ("1", "2"):
                        load_existing = mode_choice == "2"
                        if load_existing:
                            print("  [CLI] Mode: Load historical results (HTML only).")
                        else:
                            print("  [CLI] Mode: Run new analysis.")
                        break
                    print("  Please enter 1 or 2.")
                if not load_existing:
                    if use_cache:
                        print("  [CLI] Cache-enabled: use cached data when available; only fetch fresh for clients with no cache.")
                    else:
                        print("  [CLI] Fresh fetch (--no-cache): ignoring cache and gathering data from APIs.")
                while True:
                    print("\n" + "=" * 60)
                    print("  SELECT CLIENT TO RUN")
                    print("=" * 60)
                    for i, name in enumerate(client_list_ordered, 1):
                        print(f"    {i}. {name}")
                    print(f"    A. All (run all clients in sequence)")
                    print(f"    B. From N to end (e.g. 6-end or B then enter 6)")
                    print(f"    0. Exit")
                    print("=" * 60)
                    try:
                        choice = input("  Enter number, A, B, or N-end (e.g. 1, A, 6-end): ").strip()
                    except EOFError:
                        print("  [CLI] Exiting (no input).")
                        break
                    if not choice or choice == "0" or choice.lower() in ("q", "quit", "exit"):
                        print("  [CLI] Exiting.")
                        break
                    # From N to end: "6-end", "6-", or "B" then prompt for N
                    from_n_to_end = None
                    if choice.upper() == "B" or choice.lower() == "from":
                        try:
                            start_str = input(f"  From which client number (1 to {len(client_list_ordered)})? ").strip()
                            from_n_to_end = int(start_str)
                        except (ValueError, EOFError):
                            print("  [CLI] Invalid number.")
                            continue
                    elif "-" in choice and choice.strip()[:1].isdigit():
                        parts = choice.split("-", 1)
                        start_part = parts[0].strip()
                        end_part = (parts[1].strip().lower() if len(parts) > 1 else "") or ""
                        if start_part.isdigit() and end_part in ("end", ""):
                            from_n_to_end = int(start_part)
                    if from_n_to_end is not None:
                        if from_n_to_end < 1 or from_n_to_end > len(client_list_ordered):
                            print(f"  [CLI] Enter a number between 1 and {len(client_list_ordered)}.")
                            continue
                        clients_to_run = client_list_ordered[from_n_to_end - 1:]
                        print(f"  [CLI] Running clients {from_n_to_end} to {len(client_list_ordered)}: {', '.join(clients_to_run)}")
                        for client_name in clients_to_run:
                            print(f"\n  [CLI] Processing client: {client_name}\n")
                            run_one_client(client_name)
                        print("\n" + "=" * 60)
                        try:
                            cont = input("  Do you want to run again / select another? (y/n): ").strip().lower()
                        except EOFError:
                            break
                        if cont in ("n", "no", "0"):
                            print("  [CLI] Done.")
                            break
                        continue
                    if choice.upper() == "A" or choice.lower() == "all":
                        # Run all clients once, then ask to continue
                        if use_cache:
                            print("  [CLI] Running all clients; cache used where available, fresh fetch only when cache missing.")
                        for client_name in client_list_ordered:
                            print(f"\n  [CLI] Processing client: {client_name}\n")
                            run_one_client(client_name)
                        print("\n" + "=" * 60)
                        try:
                            cont = input("  Do you want to run again / select another? (y/n): ").strip().lower()
                        except EOFError:
                            break
                        if cont in ("n", "no", "0"):
                            print("  [CLI] Done.")
                            break
                        continue
                    try:
                        idx = int(choice)
                    except ValueError:
                        print("  [CLI] Invalid input. Enter a number (1-{}) or A for all.".format(len(client_list_ordered)))
                        continue
                    if idx < 1 or idx > len(client_list_ordered):
                        print(f"  [CLI] Enter a number between 1 and {len(client_list_ordered)}.")
                        continue
                    client_name = client_list_ordered[idx - 1]
                    print(f"\n  [CLI] Processing client: {client_name}\n")
                    run_one_client(client_name)
                    print("\n" + "=" * 60)
                    try:
                        cont = input("  Do you want to continue? (y/n): ").strip().lower()
                    except EOFError:
                        break
                    if cont in ("n", "no", "0"):
                        print("  [CLI] Done.")
                        break
                    break  # exit outer loop after per-client menu
    else:
        # Non-interactive: run each requested client once (clients with cache use it; only those without cache are fetched fresh)
        if use_cache:
            print("  [CLI] Cache-enabled: for each client, use cached data when available; only gather fresh for those without cache.")
        else:
            print("  [CLI] Fresh fetch (--no-cache): ignoring cache and gathering data from APIs for all clients.")
        for client_name in clients:
            run_one_client(client_name)
