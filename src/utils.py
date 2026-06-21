"""
Utility functions for data loading and preprocessing
"""
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List
import os


def download_crypto_data(symbol: str = "BTC-USD", period: str = "2y") -> pd.DataFrame:
    """
    Download cryptocurrency data using yfinance
    
    Args:
        symbol: Crypto symbol (e.g., "BTC-USD", "ETH-USD")
        period: Time period ("1y", "2y", etc.)
    
    Returns:
        DataFrame with OHLCV data
    """
    print(f"Downloading {symbol} data...")
    ticker = yf.Ticker(symbol)
    data = ticker.history(period=period)
    
    if data.empty:
        print(f"Warning: No data found for {symbol} with period {period}")
        print("Trying alternative: BTC-USD with period 1y...")
        ticker = yf.Ticker("BTC-USD")
        data = ticker.history(period="1y")
        
        if data.empty:
            raise ValueError(f"Failed to download data. Please check your internet connection or try a different symbol.")
    
    data.reset_index(inplace=True)
    print(f"Downloaded {len(data)} data points")
    return data


def preprocess_data(df: pd.DataFrame, lookback: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess crypto data into features and returns
    
    Args:
        df: DataFrame with OHLCV data
        lookback: Number of time steps to look back
    
    Returns:
        features: (n_samples, lookback, n_features) array
        returns: (n_samples,) array of next-period returns
    """
    if df.empty:
        raise ValueError("DataFrame is empty. Cannot preprocess.")
    
    # Calculate technical indicators
    df = df.copy()
    df['returns'] = df['Close'].pct_change()
    df['volume_change'] = df['Volume'].pct_change()
    df['high_low_ratio'] = df['High'] / (df['Low'] + 1e-8)  # Avoid division by zero
    df['close_open_ratio'] = df['Close'] / (df['Open'] + 1e-8)
    
    # Simple moving averages
    for window in [5, 10, 20]:
        df[f'sma_{window}'] = df['Close'].rolling(window=window).mean()
        df[f'sma_{window}_ratio'] = df['Close'] / (df[f'sma_{window}'] + 1e-8)
    
    # Select features
    feature_cols = [
        'returns', 'volume_change', 'high_low_ratio', 'close_open_ratio',
        'sma_5_ratio', 'sma_10_ratio', 'sma_20_ratio',
        'Volume', 'High', 'Low', 'Open', 'Close'
    ]
    
    # Fill NaN values before scaling
    df[feature_cols] = df[feature_cols].fillna(0)
    
    # Check if we have enough data
    if len(df) < lookback + 1:
        raise ValueError(f"Not enough data points. Need at least {lookback + 1}, got {len(df)}")
    
    # Normalize features
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    # Create sequences
    features = []
    targets = []
    
    for i in range(lookback, len(df) - 1):
        features.append(df[feature_cols].iloc[i-lookback:i].values)
        targets.append(df['returns'].iloc[i+1])
    
    return np.array(features), np.array(targets)


def split_data(features: np.ndarray, returns: np.ndarray, 
               train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple:
    """
    Split data into train, validation, and test sets
    
    Args:
        features: Feature array
        returns: Target returns
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
    
    Returns:
        (train_features, train_returns, val_features, val_returns, test_features, test_returns)
    """
    n = len(features)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_features = features[:train_end]
    train_returns = returns[:train_end]
    
    val_features = features[train_end:val_end]
    val_returns = returns[train_end:val_end]
    
    test_features = features[val_end:]
    test_returns = returns[val_end:]
    
    return (train_features, train_returns, val_features, val_returns, 
            test_features, test_returns)


def create_tasks(features: np.ndarray, returns: np.ndarray, 
                 n_tasks: int = 10, task_size: int = 100) -> List[Tuple]:
    """
    Create multiple tasks for meta-learning
    
    Args:
        features: Feature array
        returns: Target returns
        n_tasks: Number of tasks to create
        task_size: Size of each task
    
    Returns:
        List of (task_features, task_returns) tuples
    """
    tasks = []
    n_samples = len(features)
    
    for _ in range(n_tasks):
        start_idx = np.random.randint(0, max(1, n_samples - task_size))
        end_idx = min(start_idx + task_size, n_samples)
        
        task_features = features[start_idx:end_idx]
        task_returns = returns[start_idx:end_idx]
        
        tasks.append((task_features, task_returns))
    
    return tasks

