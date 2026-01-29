"""
Unit tests for the data module of the Derivative Analysis library.
Tests the MarketDataHandler, ConfigManager, and ResultsStorage classes.
"""

import unittest
import os
import shutil
import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from derivative_analysis.data import MarketDataHandler, ConfigManager, ResultsStorage

class TestMarketDataHandler(unittest.TestCase):
    """Test the MarketDataHandler class and its methods."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # Create a temporary directory for test data
        self.test_dir = Path("test_data")
        self.test_dir.mkdir(exist_ok=True)
        
        # Create MarketDataHandler with test directory
        self.handler = MarketDataHandler(self.test_dir)
    
    def tearDown(self):
        """Clean up after each test method."""
        # Remove the test directory and all its contents
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)
    
    def test_initialization(self):
        """Test initialization of MarketDataHandler."""
        # Test default initialization
        handler = MarketDataHandler()
        self.assertEqual(handler.data_directory, Path("data"))
        
        # Test with custom directory
        custom_dir = Path("custom_data")
        handler = MarketDataHandler(custom_dir)
        self.assertEqual(handler.data_directory, custom_dir)
        
        # Clean up
        if custom_dir.exists():
            shutil.rmtree(custom_dir)
    
    def test_create_data_directory(self):
        """Test that data directory is created if it doesn't exist."""
        # Create a handler with a non-existent directory
        test_dir = Path("new_test_data")
        if test_dir.exists():
            shutil.rmtree(test_dir)
        
        handler = MarketDataHandler(test_dir)
        
        # Check that directory was created
        self.assertTrue(test_dir.exists())
        self.assertTrue(test_dir.is_dir())
        
        # Clean up
        if test_dir.exists():
            shutil.rmtree(test_dir)
    
    def test_load_historical_data_file_not_found(self):
        """Test loading historical data when file doesn't exist."""
        # Try to load data for a symbol that doesn't exist
        data = self.handler.load_historical_data("AAPL")
        
        # Should return sample data
        self.assertIsInstance(data, pd.DataFrame)
        self.assertGreater(len(data), 0)
        self.assertIn('Close', data.columns)
        self.assertIn('Volume', data.columns)
    
    def test_load_historical_data_csv(self):
        """Test loading historical data from CSV file."""
        # Create a test CSV file
        symbol = "AAPL"
        filename = self.test_dir / f"{symbol}_historical.csv"
        
        # Create sample data
        dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
        data = pd.DataFrame({
            'Open': [150, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'High': [151, 153, 152, 154, 156, 155, 157, 159, 158, 160],
            'Low': [149, 151, 150, 152, 154, 153, 155, 157, 156, 158],
            'Close': [151, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'Volume': [1000000, 1100000, 950000, 1200000, 1300000, 1150000, 1400000, 1500000, 1350000, 1600000]
        }, index=dates)
        
        # Save to CSV
        data.to_csv(filename)
        
        # Load the data
        loaded_data = self.handler.load_historical_data(symbol, file_format='csv')
        
        # Check that data is loaded correctly
        pd.testing.assert_frame_equal(data, loaded_data)
    
    def test_load_historical_data_parquet(self):
        """Test loading historical data from Parquet file."""
        # Skip test if pyarrow is not available
        try:
            import pyarrow
        except ImportError:
            self.skipTest("pyarrow not available")
        
        # Create a test Parquet file
        symbol = "AAPL"
        filename = self.test_dir / f"{symbol}_historical.parquet"
        
        # Create sample data
        dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
        data = pd.DataFrame({
            'Open': [150, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'High': [151, 153, 152, 154, 156, 155, 157, 159, 158, 160],
            'Low': [149, 151, 150, 152, 154, 153, 155, 157, 156, 158],
            'Close': [151, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'Volume': [1000000, 1100000, 950000, 1200000, 1300000, 1150000, 1400000, 1500000, 1350000, 1600000]
        }, index=dates)
        
        # Save to Parquet
        data.to_parquet(filename)
        
        # Load the data
        loaded_data = self.handler.load_historical_data(symbol, file_format='parquet')
        
        # Check that data is loaded correctly
        pd.testing.assert_frame_equal(data, loaded_data)
    
    def test_load_historical_data_pickle(self):
        """Test loading historical data from Pickle file."""
        # Create a test Pickle file
        symbol = "AAPL"
        filename = self.test_dir / f"{symbol}_historical.pkl"
        
        # Create sample data
        dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
        data = pd.DataFrame({
            'Open': [150, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'High': [151, 153, 152, 154, 156, 155, 157, 159, 158, 160],
            'Low': [149, 151, 150, 152, 154, 153, 155, 157, 156, 158],
            'Close': [151, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'Volume': [1000000, 1100000, 950000, 1200000, 1300000, 1150000, 1400000, 1500000, 1350000, 1600000]
        }, index=dates)
        
        # Save to Pickle
        data.to_pickle(filename)
        
        # Load the data
        loaded_data = self.handler.load_historical_data(symbol, file_format='pickle')
        
        # Check that data is loaded correctly
        pd.testing.assert_frame_equal(data, loaded_data)
    
    def test_load_historical_data_date_filtering(self):
        """Test date filtering when loading historical data."""
        # Create a test CSV file with more data
        symbol = "AAPL"
        filename = self.test_dir / f"{symbol}_historical.csv"
        
        # Create sample data with more dates
        dates = pd.date_range('2023-01-01', '2023-01-20', freq='D')
        data = pd.DataFrame({
            'Open': np.random.randint(140, 160, len(dates)),
            'High': np.random.randint(145, 165, len(dates)),
            'Low': np.random.randint(135, 155, len(dates)),
            'Close': np.random.randint(140, 160, len(dates)),
            'Volume': np.random.randint(900000, 1500000, len(dates))
        }, index=dates)
        
        # Save to CSV
        data.to_csv(filename)
        
        # Load data with date filtering
        start_date = '2023-01-05'
        end_date = '2023-01-15'
        filtered_data = self.handler.load_historical_data(
            symbol, start_date=start_date, end_date=end_date
        )
        
        # Check that data is filtered correctly
        self.assertGreaterEqual(filtered_data.index.min(), pd.Timestamp(start_date))
        self.assertLessEqual(filtered_data.index.max(), pd.Timestamp(end_date))
        self.assertLess(len(filtered_data), len(data))
    
    def test_save_market_data_csv(self):
        """Test saving market data to CSV file."""
        # Create sample data
        symbol = "AAPL"
        dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
        data = pd.DataFrame({
            'Open': [150, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'High': [151, 153, 152, 154, 156, 155, 157, 159, 158, 160],
            'Low': [149, 151, 150, 152, 154, 153, 155, 157, 156, 158],
            'Close': [151, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'Volume': [1000000, 1100000, 950000, 1200000, 1300000, 1150000, 1400000, 1500000, 1350000, 1600000]
        }, index=dates)
        
        # Save the data
        self.handler.save_market_data(data, symbol, file_format='csv')
        
        # Check that file was created
        filename = self.test_dir / f"{symbol}_historical.csv"
        self.assertTrue(filename.exists())
        
        # Load and verify the data
        loaded_data = pd.read_csv(filename, index_col=0, parse_dates=True)
        pd.testing.assert_frame_equal(data, loaded_data)
    
    def test_save_market_data_parquet(self):
        """Test saving market data to Parquet file."""
        # Skip test if pyarrow is not available
        try:
            import pyarrow
        except ImportError:
            self.skipTest("pyarrow not available")
        
        # Create sample data
        symbol = "AAPL"
        dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
        data = pd.DataFrame({
            'Open': [150, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'High': [151, 153, 152, 154, 156, 155, 157, 159, 158, 160],
            'Low': [149, 151, 150, 152, 154, 153, 155, 157, 156, 158],
            'Close': [151, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'Volume': [1000000, 1100000, 950000, 1200000, 1300000, 1150000, 1400000, 1500000, 1350000, 1600000]
        }, index=dates)
        
        # Save the data
        self.handler.save_market_data(data, symbol, file_format='parquet')
        
        # Check that file was created
        filename = self.test_dir / f"{symbol}_historical.parquet"
        self.assertTrue(filename.exists())
        
        # Load and verify the data
        loaded_data = pd.read_parquet(filename)
        pd.testing.assert_frame_equal(data, loaded_data)
    
    def test_save_market_data_pickle(self):
        """Test saving market data to Pickle file."""
        # Create sample data
        symbol = "AAPL"
        dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
        data = pd.DataFrame({
            'Open': [150, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'High': [151, 153, 152, 154, 156, 155, 157, 159, 158, 160],
            'Low': [149, 151, 150, 152, 154, 153, 155, 157, 156, 158],
            'Close': [151, 152, 151, 153, 155, 154, 156, 158, 157, 159],
            'Volume': [1000000, 1100000, 950000, 1200000, 1300000, 1150000, 1400000, 1500000, 1350000, 1600000]
        }, index=dates)
        
        # Save the data
        self.handler.save_market_data(data, symbol, file_format='pickle')
        
        # Check that file was created
        filename = self.test_dir / f"{symbol}_historical.pkl"
        self.assertTrue(filename.exists())
        
        # Load and verify the data
        loaded_data = pd.read_pickle(filename)
        pd.testing.assert_frame_equal(data, loaded_data)
    
    def test_get_current_quotes_single_symbol(self):
        """Test getting current quotes for a single symbol."""
        # Get quote for a single symbol
        quotes = self.handler.get_current_quotes("AAPL")
        
        # Check structure
        self.assertIsInstance(quotes, dict)
        self.assertIn("AAPL", quotes)
        
        # Check quote fields
        quote = quotes["AAPL"]
        self.assertIsInstance(quote, dict)
        self.assertIn("last_price", quote)
        self.assertIn("bid", quote)
        self.assertIn("ask", quote)
        self.assertIn("volume", quote)
        self.assertIn("timestamp", quote)
        
        # Check value types
        self.assertIsInstance(quote["last_price"], float)
        self.assertIsInstance(quote["bid"], float)
        self.assertIsInstance(quote["ask"], float)
        self.assertIsInstance(quote["volume"], int)
        self.assertIsInstance(quote["timestamp"], str)
        
        # Check that bid <= last_price <= ask
        self.assertLessEqual(quote["bid"], quote["last_price"])
        self.assertLessEqual(quote["last_price"], quote["ask"])

    def test_get_current_quotes_multiple_symbols(self):
        """Test getting current quotes for multiple symbols."""
        # Get quotes for multiple symbols
        symbols = ["AAPL", "MSFT", "GOOGL"]
        quotes = self.handler.get_current_quotes(symbols)
        
        # Check structure
        self.assertIsInstance(quotes, dict)
        for symbol in symbols:
            self.assertIn(symbol, quotes)
            
            # Check quote fields
            quote = quotes[symbol]
            self.assertIsInstance(quote, dict)
            self.assertIn("last_price", quote)
            self.assertIn("bid", quote)
            self.assertIn("ask", quote)
            self.assertIn("volume", quote)
            self.assertIn("timestamp", quote)
            
            # Check value types
            self.assertIsInstance(quote["last_price"], float)
            self.assertIsInstance(quote["bid"], float)
            self.assertIsInstance(quote["ask"], float)
            self.assertIsInstance(quote["volume"], int)
            self.assertIsInstance(quote["timestamp"], str)
            
            # Check that bid <= last_price <= ask
            self.assertLessEqual(quote["bid"], quote["last_price"])
            self.assertLessEqual(quote["last_price"], quote["ask"])

class TestConfigManager(unittest.TestCase):
    """Test the ConfigManager class and its methods."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # Create a temporary directory for test config
        self.test_dir = Path("test_config")
        self.test_dir.mkdir(exist_ok=True)
        
        # Create ConfigManager with test directory
        self.manager = ConfigManager(self.test_dir)
    
    def tearDown(self):
        """Clean up after each test method."""
        # Remove the test directory and all its contents
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)
    
    def test_initialization(self):
        """Test initialization of ConfigManager."""
        # Test default initialization
        manager = ConfigManager()
        self.assertEqual(manager.config_directory, Path("config"))
        
        # Test with custom directory
        custom_dir = Path("custom_config")
        manager = ConfigManager(custom_dir)
        self.assertEqual(manager.config_directory, custom_dir)
        
        # Clean up
        if custom_dir.exists():
            shutil.rmtree(custom_dir)
    
    def test_create_config_directory(self):
        """Test that config directory is created if it doesn't exist."""
        # Create a manager with a non-existent directory
        test_dir = Path("new_test_config")
        if test_dir.exists():
            shutil.rmtree(test_dir)
        
        manager = ConfigManager(test_dir)
        
        # Check that directory was created
        self.assertTrue(test_dir.exists())
        self.assertTrue(test_dir.is_dir())
        
        # Clean up
        if test_dir.exists():
            shutil.rmtree(test_dir)
    
    def test_load_config_file_not_found(self):
        """Test loading config when file doesn't exist."""
        # Try to load a config file that doesn't exist
        config = self.manager.load_config("nonexistent.json")
        
        # Should return default config
        self.assertIsInstance(config, dict)
        self.assertIn("model_parameters", config)
        self.assertIn("data_settings", config)
        self.assertIn("visualization", config)
        self.assertIn("logging", config)
    
    def test_load_config_json(self):
        """Test loading config from JSON file."""
        # Create a test JSON file
        config_file = "test.json"
        filename = self.test_dir / config_file
        
        # Create sample config
        sample_config = {
            "model_parameters": {
                "default_volatility": 0.25,
                "default_risk_free_rate": 0.06,
                "default_dividend_yield": 0.03
            },
            "data_settings": {
                "default_data_source": "alpha_vantage",
                "update_frequency": "hourly"
            }
        }
        
        # Save to JSON
        with open(filename, 'w') as f:
            json.dump(sample_config, f, indent=2)
        
        # Load the config
        loaded_config = self.manager.load_config(config_file)
        
        # Check that config is loaded correctly
        self.assertEqual(loaded_config, sample_config)
    
    def test_load_config_pickle(self):
        """Test loading config from Pickle file."""
        # Create a test Pickle file
        config_file = "test.pkl"
        filename = self.test_dir / config_file
        
        # Create sample config
        sample_config = {
            "model_parameters": {
                "default_volatility": 0.25,
                "default_risk_free_rate": 0.06,
                "default_dividend_yield": 0.03
            },
            "data_settings": {
                "default_data_source": "alpha_vantage",
                "update_frequency": "hourly"
            }
        }
        
        # Save to Pickle
        with open(filename, 'wb') as f:
            pickle.dump(sample_config, f)
        
        # Load the config
        loaded_config = self.manager.load_config(config_file)
        
        # Check that config is loaded correctly
        self.assertEqual(loaded_config, sample_config)
    
    def test_save_config_json(self):
        """Test saving config to JSON file."""
        # Create sample config
        config_file = "test.json"
        sample_config = {
            "model_parameters": {
                "default_volatility": 0.25,
                "default_risk_free_rate": 0.06,
                "default_dividend_yield": 0.03
            },
            "data_settings": {
                "default_data_source": "alpha_vantage",
                "update_frequency": "hourly"
            }
        }
        
        # Save the config
        self.manager.save_config(sample_config, config_file)
        
        # Check that file was created
        filename = self.test_dir / config_file
        self.assertTrue(filename.exists())
        
        # Load and verify the config
        with open(filename, 'r') as f:
            loaded_config = json.load(f)
        
        self.assertEqual(loaded_config, sample_config)
    
    def test_save_config_pickle(self):
        """Test saving config to Pickle file."""
        # Create sample config
        config_file = "test.pkl"
        sample_config = {
            "model_parameters": {
                "default_volatility": 0.25,
                "default_risk_free_rate": 0.06,
                "default_dividend_yield": 0.03
            },
            "data_settings": {
                "default_data_source": "alpha_vantage",
                "update_frequency": "hourly"
            }
        }
        
        # Save the config
        self.manager.save_config(sample_config, config_file)
        
        # Check that file was created
        filename = self.test_dir / config_file
        self.assertTrue(filename.exists())
        
        # Load and verify the config
        with open(filename, 'rb') as f:
            loaded_config = pickle.load(f)
        
        self.assertEqual(loaded_config, sample_config)
    
    def test_get_model_parameters(self):
        """Test getting model parameters from config."""
        # Create a test JSON file
        config_file = "test.json"
        filename = self.test_dir / config_file
        
        # Create sample config
        sample_config = {
            "model_parameters": {
                "default_volatility": 0.25,
                "default_risk_free_rate": 0.06,
                "default_dividend_yield": 0.03
            }
        }
        
        # Save to JSON
        with open(filename, 'w') as f:
            json.dump(sample_config, f, indent=2)
        
        # Get model parameters
        model_params = self.manager.get_model_parameters(config_file)
        
        # Check that parameters are returned correctly
        self.assertIsInstance(model_params, dict)
        self.assertEqual(model_params["default_volatility"], 0.25)
        self.assertEqual(model_params["default_risk_free_rate"], 0.06)
        self.assertEqual(model_params["default_dividend_yield"], 0.03)
    
    def test_get_model_parameters_missing_values(self):
        """Test getting model parameters when some values are missing."""
        # Create a test JSON file with missing values
        config_file = "test.json"
        filename = self.test_dir / config_file
        
        # Create sample config with missing values
        sample_config = {
            "model_parameters": {
                "default_volatility": 0.25
                # missing default_risk_free_rate and default_dividend_yield
            }
        }
        
        # Save to JSON
        with open(filename, 'w') as f:
            json.dump(sample_config, f, indent=2)
        
        # Get model parameters
        model_params = self.manager.get_model_parameters(config_file)
        
        # Check that parameters are returned with defaults for missing values
        self.assertIsInstance(model_params, dict)
        self.assertEqual(model_params["default_volatility"], 0.25)
        self.assertEqual(model_params["default_risk_free_rate"], 0.05)  # default
        self.assertEqual(model_params["default_dividend_yield"], 0.02)  # default

class TestResultsStorage(unittest.TestCase):
    """Test the ResultsStorage class and its methods."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # Create a temporary directory for test results
        self.test_dir = Path("test_results")
        self.test_dir.mkdir(exist_ok=True)
        
        # Create ResultsStorage with test directory
        self.storage = ResultsStorage(self.test_dir)
    
    def tearDown(self):
        """Clean up after each test method."""
        # Remove the test directory and all its contents
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)
    
    def test_initialization(self):
        """Test initialization of ResultsStorage."""
        # Test default initialization
        storage = ResultsStorage()
        self.assertEqual(storage.results_directory, Path("results"))
        
        # Test with custom directory
        custom_dir = Path("custom_results")
        storage = ResultsStorage(custom_dir)
        self.assertEqual(storage.results_directory, custom_dir)
        
        # Clean up
        if custom_dir.exists():
            shutil.rmtree(custom_dir)
    
    def test_create_results_directory(self):
        """Test that results directory is created if it doesn't exist."""
        # Create a storage with a non-existent directory
        test_dir = Path("new_test_results")
        if test_dir.exists():
            shutil.rmtree(test_dir)
        
        storage = ResultsStorage(test_dir)
        
        # Check that directory was created
        self.assertTrue(test_dir.exists())
        self.assertTrue(test_dir.is_dir())
        
        # Clean up
        if test_dir.exists():
            shutil.rmtree(test_dir)
    
    def test_save_results(self):
        """Test saving results to file."""
        # Create sample results
        results = {
            "option_type": "call",
            "parameters": {
                "S": 8000,
                "K": 8000,
                "T": 1.0,
                "r": 0.05,
                "sigma": 0.2
            },
            "price": 680.23,
            "greeks": {
                "delta": 0.623,
                "gamma": 0.0012,
                "theta": -3.45,
                "vega": 25.67,
                "rho": 45.89
            },
            "calculation_time": 0.0012
        }
        
        # Save the results
        file_path = self.storage.save_results(results, "option_pricing")
        
        # Check that file was created
        self.assertTrue(file_path.exists())
        
        # Check that filename includes timestamp
        self.assertIn("option_pricing_", file_path.name)
        self.assertIn(".json", file_path.name)
    
    def test_save_results_no_timestamp(self):
        """Test saving results without timestamp."""
        # Create sample results
        results = {
            "option_type": "call",
            "price": 680.23,
            "greeks": {
                "delta": 0.623,
                "gamma": 0.0012
            }
        }
        
        # Save the results without timestamp
        file_path = self.storage.save_results(results, "option_pricing", include_timestamp=False)
        
        # Check that file was created
        self.assertTrue(file_path.exists())
        
        # Check that filename does not include timestamp
        self.assertEqual(file_path.name, "option_pricing.json")
    
    def test_save_results_numpy_types(self):
        """Test saving results with numpy types."""
        # Create sample results with numpy types
        results = {
            "price": np.float64(680.23),
            "delta": np.float32(0.623),
            "gamma": np.float64(0.0012),
            "array_data": np.array([1, 2, 3, 4, 5]),
            "matrix_data": np.array([[1, 2], [3, 4]])
        }
        
        # Save the results
        file_path = self.storage.save_results(results, "numpy_results")
        
        # Check that file was created
        self.assertTrue(file_path.exists())
        
        # Load and verify the results
        with open(file_path, 'r') as f:
            loaded_results = json.load(f)
        
        # Check that numpy types were converted to native Python types
        self.assertIsInstance(loaded_results["price"], float)
        self.assertIsInstance(loaded_results["delta"], float)
        self.assertIsInstance(loaded_results["gamma"], float)
        self.assertIsInstance(loaded_results["array_data"], list)
        self.assertIsInstance(loaded_results["matrix_data"], list)
        self.assertIsInstance(loaded_results["matrix_data"][0], list)
    
    def test_save_results_pandas_types(self):
        """Test saving results with pandas types."""
        # Create sample results with pandas types
        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': [4, 5, 6]
        })
        
        series = pd.Series([1, 2, 3, 4, 5])
        
        results = {
            "dataframe": df,
            "series": series,
            "regular_data": "test"
        }
        
        # Save the results
        file_path = self.storage.save_results(results, "pandas_results")
        
        # Check that file was created
        self.assertTrue(file_path.exists())
        
        # Load and verify the results
        with open(file_path, 'r') as f:
            loaded_results = json.load(f)
        
        # Check that pandas types were converted to native Python types
        self.assertIsInstance(loaded_results["dataframe"], list)
        self.assertIsInstance(loaded_results["series"], dict)
        self.assertEqual(loaded_results["regular_data"], "test")
    
    def test_load_results(self):
        """Test loading results from file."""
        # Create sample results
        results = {
            "option_type": "call",
            "price": 680.23,
            "greeks": {
                "delta": 0.623,
                "gamma": 0.0012
            }
        }
        
        # Save the results
        file_path = self.storage.save_results(results, "test_load", include_timestamp=False)
        
        # Load the results
        loaded_results = self.storage.load_results("test_load.json")
        
        # Check that results are loaded correctly
        self.assertEqual(loaded_results, results)
    
    def test_load_results_file_not_found(self):
        """Test loading results when file doesn't exist."""
        # Try to load a file that doesn't exist
        with self.assertRaises(FileNotFoundError):
            self.storage.load_results("nonexistent.json")

if __name__ == '__main__':
    unittest.main()