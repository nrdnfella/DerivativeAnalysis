"""
Data module for the Derivative Analysis library.
Handles market data acquisition, configuration management, and results storage.
"""

import json
import pickle
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Union
from pathlib import Path
import logging
from datetime import datetime
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MarketDataHandler:
    """
    Class for handling market data operations.
    
    Provides methods to load, save, and manage market data for option pricing.
    """
    
    def __init__(self, data_directory: Optional[Union[str, Path]] = None):
        """
        Initialize the market data handler.
        
        Args:
            data_directory: Directory to store/load data files
        """
        if data_directory is None:
            self.data_directory = Path("data")
        else:
            self.data_directory = Path(data_directory)
        
        # Create data directory if it doesn't exist
        self.data_directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"Market data handler initialized with directory: {self.data_directory}")
    
    def load_historical_data(self, 
                           symbol: str, 
                           start_date: Optional[str] = None, 
                           end_date: Optional[str] = None,
                           file_format: str = 'csv') -> pd.DataFrame:
        """
        Load historical market data for a given symbol.
        
        Args:
            symbol: Asset symbol (e.g., 'AAPL', 'SPX')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            file_format: File format ('csv', 'parquet', 'pickle')
            
        Returns:
            DataFrame with historical price data
            
        Note:
            This is a placeholder method. In a production environment,
            this would connect to a financial data API (e.g., Yahoo Finance,
            Alpha Vantage, Bloomberg) to fetch real market data.
        """
        filename = self.data_directory / f"{symbol}_historical.{file_format}"
        
        if not filename.exists():
            logger.warning(f"Data file not found: {filename}")
            logger.info("Creating sample data for demonstration purposes")
            return self._create_sample_data(symbol, start_date, end_date)
        
        try:
            if file_format == 'csv':
                data = pd.read_csv(filename, index_col=0, parse_dates=True)
            elif file_format == 'parquet':
                data = pd.read_parquet(filename)
            elif file_format == 'pickle':
                data = pd.read_pickle(filename)
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
            
            # Filter by date range if specified
            if start_date:
                data = data[data.index >= start_date]
            if end_date:
                data = data[data.index <= end_date]
            
            logger.info(f"Loaded historical data for {symbol}: {len(data)} rows")
            return data
            
        except Exception as e:
            logger.error(f"Error loading historical data: {e}")
            logger.info("Creating sample data for demonstration purposes")
            return self._create_sample_data(symbol, start_date, end_date)
    
    def _create_sample_data(self, 
                          symbol: str, 
                          start_date: Optional[str] = None, 
                          end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Create sample historical data for demonstration purposes.
        
        Args:
            symbol: Asset symbol
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            
        Returns:
            DataFrame with sample price data
        """
        if start_date is None:
            start_date = '2023-01-01'
        if end_date is None:
            end_date = '2024-01-01'
        
        # Create date range
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Generate sample price data using geometric Brownian motion
        np.random.seed(42)  # For reproducibility
        n_days = len(dates)
        dt = 1/252  # Trading days per year
        mu = 0.08  # Annual return
        sigma = 0.2  # Annual volatility
        
        # Starting price based on symbol
        if symbol in ['SPX', 'SP500']:
            S0 = 4000
        elif symbol in ['AAPL', 'MSFT']:
            S0 = 150
        else:
            S0 = 100
        
        # Generate price path
        returns = np.random.normal(mu * dt, sigma * np.sqrt(dt), n_days)
        prices = S0 * np.exp(np.cumsum(returns))
        
        # Create DataFrame
        data = pd.DataFrame({
            'Open': prices * (1 + np.random.normal(0, 0.01, n_days)),
            'High': prices * (1 + np.abs(np.random.normal(0, 0.02, n_days))),
            'Low': prices * (1 - np.abs(np.random.normal(0, 0.02, n_days))),
            'Close': prices,
            'Volume': np.random.gamma(2, 100000, n_days)
        }, index=dates)
        
        # Ensure High >= Close >= Low
        data['High'] = np.maximum(data['High'], data['Close'])
        data['Low'] = np.minimum(data['Low'], data['Close'])
        
        logger.info(f"Created sample data for {symbol}: {len(data)} rows")
        return data
    
    def save_market_data(self, 
                        data: pd.DataFrame, 
                        symbol: str, 
                        file_format: str = 'csv') -> None:
        """
        Save market data to file.
        
        Args:
            data: DataFrame with market data
            symbol: Asset symbol
            file_format: File format ('csv', 'parquet', 'pickle')
        """
        filename = self.data_directory / f"{symbol}_historical.{file_format}"
        
        try:
            if file_format == 'csv':
                data.to_csv(filename)
            elif file_format == 'parquet':
                data.to_parquet(filename)
            elif file_format == 'pickle':
                data.to_pickle(filename)
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
            
            logger.info(f"Saved market data for {symbol} to {filename}")
            
        except Exception as e:
            logger.error(f"Error saving market data: {e}")
            raise
    
    def get_current_quotes(self, symbols: Union[str, list]) -> Dict[str, Dict[str, float]]:
        """
        Get current market quotes for given symbols.
        
        Args:
            symbols: Single symbol or list of symbols
            
        Returns:
            Dictionary with current quotes for each symbol
            
        Note:
            This is a placeholder method. In a production environment,
            this would connect to a real-time market data feed.
        """
        if isinstance(symbols, str):
            symbols = [symbols]
        
        quotes = {}
        np.random.seed(42)  # For reproducibility
        
        for symbol in symbols:
            # Base price depending on symbol
            if symbol in ['SPX', 'SP500']:
                base_price = 4000
            elif symbol in ['AAPL', 'MSFT']:
                base_price = 150
            else:
                base_price = 100
            
            # Add random variation
            current_price = base_price * (1 + np.random.normal(0, 0.02))
            
            quotes[symbol] = {
                'last_price': round(current_price, 2),
                'bid': round(current_price * 0.995, 2),
                'ask': round(current_price * 1.005, 2),
                'volume': int(np.random.exponential(1000000)),
                'timestamp': datetime.now().isoformat()
            }
            
            logger.debug(f"Retrieved quote for {symbol}: ${current_price:.2f}")
        
        logger.info(f"Retrieved quotes for {len(symbols)} symbols")
        return quotes

class ConfigManager:
    """
    Class for managing configuration settings.
    
    Handles loading and saving of configuration files for the option pricing library.
    """
    
    def __init__(self, config_directory: Optional[Union[str, Path]] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_directory: Directory to store/load configuration files
        """
        if config_directory is None:
            self.config_directory = Path("config")
        else:
            self.config_directory = Path(config_directory)
        
        # Create config directory if it doesn't exist
        self.config_directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"Configuration manager initialized with directory: {self.config_directory}")
    
    def load_config(self, config_file: Union[str, Path]) -> Dict[str, Any]:
        """
        Load configuration from file.
        
        Args:
            config_file: Path to configuration file
            
        Returns:
            Dictionary with configuration settings
        """
        config_path = self.config_directory / config_file
        
        if not config_path.exists():
            logger.warning(f"Configuration file not found: {config_path}")
            logger.info("Creating default configuration")
            return self._create_default_config()
        
        try:
            with open(config_path, 'r') as f:
                if config_path.suffix.lower() == '.json':
                    config = json.load(f)
                elif config_path.suffix.lower() in ['.pkl', '.pickle']:
                    config = pickle.load(f)
                else:
                    raise ValueError(f"Unsupported file format: {config_path.suffix}")
            
            logger.info(f"Loaded configuration from {config_path}")
            return config
            
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            logger.info("Creating default configuration")
            return self._create_default_config()
    
    def _create_default_config(self) -> Dict[str, Any]:
        """
        Create default configuration settings.
        
        Returns:
            Dictionary with default configuration
        """
        default_config = {
            'model_parameters': {
                'default_volatility': 0.2,
                'default_risk_free_rate': 0.05,
                'default_dividend_yield': 0.02
            },
            'data_settings': {
                'default_data_source': 'yfinance',
                'update_frequency': 'daily'
            },
            'visualization': {
                'default_style': 'default',
                'dpi': 300,
                'transparent_background': False
            },
            'logging': {
                'level': 'INFO',
                'file': 'derivative_analysis.log'
            }
        }
        
        logger.info("Created default configuration")
        return default_config
    
    def save_config(self, config: Dict[str, Any], config_file: Union[str, Path]) -> None:
        """
        Save configuration to file.
        
        Args:
            config: Dictionary with configuration settings
            config_file: Path to save configuration file
        """
        config_path = self.config_directory / config_file
        
        try:
            with open(config_path, 'w') as f:
                if config_path.suffix.lower() == '.json':
                    json.dump(config, f, indent=2)
                elif config_path.suffix.lower() in ['.pkl', '.pickle']:
                    pickle.dump(config, f)
                else:
                    raise ValueError(f"Unsupported file format: {config_path.suffix}")
            
            logger.info(f"Saved configuration to {config_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
            raise
    
    def get_model_parameters(self, config_file: Union[str, Path] = 'default.json') -> Dict[str, float]:
        """
        Get model parameters from configuration.
        
        Args:
            config_file: Configuration file to load
            
        Returns:
            Dictionary with model parameters
        """
        config = self.load_config(config_file)
        
        # Extract model parameters
        model_params = config.get('model_parameters', {})
        
        # Provide defaults if parameters are missing
        default_params = {
            'default_volatility': 0.2,
            'default_risk_free_rate': 0.05,
            'default_dividend_yield': 0.02
        }
        
        for param, default_value in default_params.items():
            if param not in model_params:
                model_params[param] = default_value
                logger.warning(f"Using default value for {param}: {default_value}")
        
        logger.info("Retrieved model parameters from configuration")
        return model_params

class ResultsStorage:
    """
    Class for storing and retrieving pricing results.
    
    Provides methods to save and load option pricing results for analysis.
    """
    
    def __init__(self, results_directory: Optional[Union[str, Path]] = None):
        """
        Initialize the results storage.
        
        Args:
            results_directory: Directory to store results
        """
        if results_directory is None:
            self.results_directory = Path("results")
        else:
            self.results_directory = Path(results_directory)
        
        # Create results directory if it doesn't exist
        self.results_directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"Results storage initialized with directory: {self.results_directory}")
    
    def save_results(self, 
                    results: Dict[str, Any], 
                    filename: str,
                    include_timestamp: bool = True) -> Path:
        """
        Save pricing results to file.
        
        Args:
            results: Dictionary with pricing results
            filename: Base filename for results
            include_timestamp: Whether to include timestamp in filename
            
        Returns:
            Path to saved file
        """
        # Create filename with timestamp if requested
        if include_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = self.results_directory / f"{filename}_{timestamp}.json"
        else:
            file_path = self.results_directory / f"{filename}.json"
        
        try:
            # Convert numpy types to native Python types for JSON serialization
            serializable_results = self._make_serializable(results)
            
            with open(file_path, 'w') as f:
                json.dump(serializable_results, f, indent=2)
            
            logger.info(f"Saved results to {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")
            raise
    
    def _make_serializable(self, obj: Any) -> Any:
        """
        Convert numpy types and other non-serializable objects to JSON-serializable types.
        
        Args:
            obj: Object to convert
            
        Returns:
            JSON-serializable object
        """
        if isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict('records')
        elif isinstance(obj, pd.Series):
            return obj.to_dict()
        elif hasattr(obj, '__dict__'):
            # Handle objects with __dict__ attribute
            return self._make_serializable(obj.__dict__)
        else:
            return obj
    
    def load_results(self, filename: str) -> Dict[str, Any]:
        """
        Load pricing results from file.
        
        Args:
            filename: Name of results file
            
        Returns:
            Dictionary with pricing results
        """
        file_path = self.results_directory / filename
        
        if not file_path.exists():
            raise FileNotFoundError(f"Results file not found: {file_path}")
        
        try:
            with open(file_path, 'r') as f:
                results = json.load(f)
            
            logger.info(f"Loaded results from {file_path}")
            return results
            
        except Exception as e:
            logger.error(f"Error loading results: {e}")
            raise