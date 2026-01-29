"""
Unit tests for the visualization module of the Derivative Analysis library.
Tests the OptionVisualizer class and its plotting methods.
"""

import unittest
import numpy as np
import matplotlib.pyplot as plt
from derivative_analysis.visualization import OptionVisualizer

class TestOptionVisualizer(unittest.TestCase):
    """Test the OptionVisualizer class and its methods."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.visualizer = OptionVisualizer()
    
    def tearDown(self):
        """Clean up after each test method."""
        plt.close('all')  # Close all matplotlib figures
    
    def test_initialization(self):
        """Test initialization of OptionVisualizer."""
        # Test default initialization
        visualizer = OptionVisualizer()
        self.assertEqual(visualizer.style, 'default')
        
        # Test with different styles
        visualizer_dark = OptionVisualizer(style='dark')
        self.assertEqual(visualizer_dark.style, 'dark')
        
        visualizer_minimal = OptionVisualizer(style='minimal')
        self.assertEqual(visualizer_minimal.style, 'minimal')
    
    def test_plot_payoff_call(self):
        """Test plotting payoff diagram for a call option."""
        fig, ax = self.visualizer.plot_payoff(
            S_min=7000, 
            S_max=9000, 
            K=8000, 
            option_type='call'
        )
        
        # Check that figure and axes are returned
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)
        
        # Check that there is data in the plot
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
        
        # Check that the payoff line exists
        call_line = None
        for line in lines:
            if 'Call Option Payoff' in str(line.get_label()):
                call_line = line
                break
        self.assertIsNotNone(call_line)
        
        # Check that strike price line exists
        vlines = [child for child in ax.get_children() if isinstance(child, plt.Line2D) and child.get_linestyle() == '--']
        self.assertGreater(len(vlines), 0)
    
    def test_plot_payoff_put(self):
        """Test plotting payoff diagram for a put option."""
        fig, ax = self.visualizer.plot_payoff(
            S_min=7000, 
            S_max=9000, 
            K=8000, 
            option_type='put'
        )
        
        # Check that figure and axes are returned
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)
        
        # Check that there is data in the plot
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
        
        # Check that the payoff line exists
        put_line = None
        for line in lines:
            if 'Put Option Payoff' in str(line.get_label()):
                put_line = line
                break
        self.assertIsNotNone(put_line)
        
        # Check that strike price line exists
        vlines = [child for child in ax.get_children() if isinstance(child, plt.Line2D) and child.get_linestyle() == '--']
        self.assertGreater(len(vlines), 0)
    
    def test_plot_payoff_custom_title(self):
        """Test plotting payoff diagram with custom title."""
        custom_title = "Custom Payoff Diagram"
        fig, ax = self.visualizer.plot_payoff(
            S_min=7000, 
            S_max=9000, 
            K=8000, 
            option_type='call',
            title=custom_title
        )
        
        # Check that custom title is used
        self.assertEqual(ax.get_title(), custom_title)
    
    def test_plot_payoff_with_ax(self):
        """Test plotting payoff diagram on existing axes."""
        # Create a figure and axes
        fig, ax = plt.subplots()
        
        # Plot on existing axes
        fig_returned, ax_returned = self.visualizer.plot_payoff(
            S_min=7000, 
            S_max=9000, 
            K=8000, 
            option_type='call',
            ax=ax
        )
        
        # Check that the same figure and axes are returned
        self.assertEqual(fig, fig_returned)
        self.assertEqual(ax, ax_returned)
        
        # Check that there is data in the plot
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
    
    def test_plot_greeks(self):
        """Test plotting Greeks."""
        # Define option parameters
        params = {
            'S': 8000,
            'K': 8000,
            'T': 1.0,
            'r': 0.05,
            'sigma': 0.2,
            'q': 0.0
        }
        
        fig, ax = self.visualizer.plot_greeks(
            S_min=7000,
            S_max=9000,
            params=params,
            greeks=('delta', 'gamma', 'vega'),
            option_type='call'
        )
        
        # Check that figure and axes are returned
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)
        
        # Check that there is data in the plot
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
        
        # Check that all requested Greeks are plotted
        labels = [line.get_label() for line in lines]
        for greek in ['Delta', 'Gamma', 'Vega']:
            self.assertIn(greek, labels)
    
    def test_plot_greeks_put(self):
        """Test plotting Greeks for put option."""
        # Define option parameters
        params = {
            'S': 8000,
            'K': 8000,
            'T': 1.0,
            'r': 0.05,
            'sigma': 0.2,
            'q': 0.0
        }
        
        fig, ax = self.visualizer.plot_greeks(
            S_min=7000,
            S_max=9000,
            params=params,
            greeks=('delta', 'gamma', 'vega'),
            option_type='put'
        )
        
        # Check that figure and axes are returned
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)
        
        # Check that there is data in the plot
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
        
        # Check that all requested Greeks are plotted
        labels = [line.get_label() for line in lines]
        for greek in ['Delta', 'Gamma', 'Vega']:
            self.assertIn(greek, labels)
    
    def test_plot_greeks_custom_title(self):
        """Test plotting Greeks with custom title."""
        # Define option parameters
        params = {
            'S': 8000,
            'K': 8000,
            'T': 1.0,
            'r': 0.05,
            'sigma': 0.2,
            'q': 0.0
        }
        
        custom_title = "Custom Greeks Plot"
        fig, ax = self.visualizer.plot_greeks(
            S_min=7000,
            S_max=9000,
            params=params,
            greeks=('delta', 'gamma', 'vega'),
            option_type='call',
            title=custom_title
        )
        
        # Check that custom title is used
        self.assertEqual(ax.get_title(), custom_title)
    
    def test_plot_greeks_with_ax(self):
        """Test plotting Greeks on existing axes."""
        # Define option parameters
        params = {
            'S': 8000,
            'K': 8000,
            'T': 1.0,
            'r': 0.05,
            'sigma': 0.2,
            'q': 0.0
        }
        
        # Create a figure and axes
        fig, ax = plt.subplots()
        
        # Plot on existing axes
        fig_returned, ax_returned = self.visualizer.plot_greeks(
            S_min=7000,
            S_max=9000,
            params=params,
            greeks=('delta', 'gamma', 'vega'),
            option_type='call',
            ax=ax
        )
        
        # Check that the same figure and axes are returned
        self.assertEqual(fig, fig_returned)
        self.assertEqual(ax, ax_returned)
        
        # Check that there is data in the plot
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
    
    def test_plot_volatility_smile(self):
        """Test plotting volatility smile."""
        # Define test data
        strikes = np.array([7000, 7500, 8000, 8500, 9000])
        
        # Create sample market prices (these would be real market prices in practice)
        # For testing, we'll create prices that imply a volatility smile
        params = {
            'S': 8000,
            'T': 1.0,
            'r': 0.05,
            'q': 0.0
        }
        
        # Create market prices that imply higher volatility for OTM options
        implied_vols = [0.25, 0.22, 0.20, 0.22, 0.25]  # Smile pattern
        market_prices = []
        
        from derivative_analysis.core import OptionPricer, OptionParameters
        
        for strike, iv in zip(strikes, implied_vols):
            temp_params = params.copy()
            temp_params['K'] = strike
            temp_params['sigma'] = iv
            
            option_params = OptionParameters(**temp_params)
            pricer = OptionPricer(option_params)
            price = pricer.black_scholes_call()
            market_prices.append(price)
        
        market_prices = np.array(market_prices)
        
        fig, ax = self.visualizer.plot_volatility_smile(
            strikes=strikes,
            market_prices=market_prices,
            params=params,
            option_type='call'
        )
        
        # Check that figure and axes are returned
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)
        
        # Check that there is data in the plot
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
        
        # Check that the volatility smile is plotted
        self.assertGreater(len(lines[0].get_xdata()), 0)
        self.assertGreater(len(lines[0].get_ydata()), 0)
    
    def test_plot_volatility_smile_put(self):
        """Test plotting volatility smile for put options."""
        # Define test data
        strikes = np.array([7000, 7500, 8000, 8500, 9000])
        
        # Create sample market prices
        params = {
            'S': 8000,
            'T': 1.0,
            'r': 0.05,
            'q': 0.0
        }
        
        # Create market prices that imply a volatility smile
        implied_vols = [0.25, 0.22, 0.20, 0.22, 0.25]  # Smile pattern
        market_prices = []
        
        from derivative_analysis.core import OptionPricer, OptionParameters
        
        for strike, iv in zip(strikes, implied_vols):
            temp_params = params.copy()
            temp_params['K'] = strike
            temp_params['sigma'] = iv
            
            option_params = OptionParameters(**temp_params)
            pricer = OptionPricer(option_params)
            price = pricer.black_scholes_put()
            market_prices.append(price)
        
        market_prices = np.array(market_prices)
        
        fig, ax = self.visualizer.plot_volatility_smile(
            strikes=strikes,
            market_prices=market_prices,
            params=params,
            option_type='put'
        )
        
        # Check that figure and axes are returned
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)
        
        # Check that there is data in the plot
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
    
    def test_plot_volatility_smile_custom_title(self):
        """Test plotting volatility smile with custom title."""
        # Define test data
        strikes = np.array([7000, 7500, 8000, 8500, 9000])
        
        # Create sample market prices
        params = {
            'S': 8000,
            'T': 1.0,
            'r': 0.05,
            'q': 0.0
        }
        
        # Create market prices that imply a volatility smile
        implied_vols = [0.25, 0.22, 0.20, 0.22, 0.25]
        market_prices = []
        
        from derivative_analysis.core import OptionPricer, OptionParameters
        
        for strike, iv in zip(strikes, implied_vols):
            temp_params = params.copy()
            temp_params['K'] = strike
            temp_params['sigma'] = iv
            
            option_params = OptionParameters(**temp_params)
            pricer = OptionPricer(option_params)
            price = pricer.black_scholes_call()
            market_prices.append(price)
        
        market_prices = np.array(market_prices)
        
        custom_title = "Custom Volatility Smile"
        fig, ax = self.visualizer.plot_volatility_smile(
            strikes=strikes,
            market_prices=market_prices,
            params=params,
            option_type='call',
            title=custom_title
        )
        
        # Check that custom title is used
        self.assertEqual(ax.get_title(), custom_title)
    
    def test_plot_volatility_smile_with_ax(self):
        """Test plotting volatility smile on existing axes."""
        # Define test data
        strikes = np.array([7000, 7500, 8000, 8500, 9000])
        
        # Create sample market prices
        params = {
            'S': 8000,
            'T': 1.0,
            'r': 0.05,
            'q': 0.0
        }
        
        # Create market prices that imply a volatility smile
        implied_vols = [0.25, 0.22, 0.20, 0.22, 0.25]
        market_prices = []
        
        from derivative_analysis.core import OptionPricer, OptionParameters
        
        for strike, iv in zip(strikes, implied_vols):
            temp_params = params.copy()
            temp_params['K'] = strike
            temp_params['sigma'] = iv
            
            option_params = OptionParameters(**temp_params)
            pricer = OptionPricer(option_params)
            price = pricer.black_scholes_call()
            market_prices.append(price)
        
        market_prices = np.array(market_prices)
        
        # Create a figure and axes
        fig, ax = plt.subplots()
        
        # Plot on existing axes
        fig_returned, ax_returned = self.visualizer.plot_volatility_smile(
            strikes=strikes,
            market_prices=market_prices,
            params=params,
            option_type='call',
            ax=ax
        )
        
        # Check that the same figure and axes are returned
        self.assertEqual(fig, fig_returned)
        self.assertEqual(ax, ax_returned)
        
        # Check that there is data in the plot
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
    
    def test_save_plot(self):
        """Test saving a plot to file."""
        # Create a simple plot
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 4, 2])
        
        # Test saving with different parameters
        try:
            self.visualizer.save_plot(fig, "test_plot.png")
            self.visualizer.save_plot(fig, "test_plot_high_dpi.png", dpi=600)
            self.visualizer.save_plot(fig, "test_plot_transparent.png", transparent=True)
            
            # If we get here, the save operations didn't raise exceptions
            self.assertTrue(True)
            
        except Exception as e:
            self.fail(f"save_plot raised an exception: {e}")
        
        finally:
            # Clean up test files
            import os
            for filename in ["test_plot.png", "test_plot_high_dpi.png", "test_plot_transparent.png"]:
                if os.path.exists(filename):
                    os.remove(filename)

if __name__ == '__main__':
    unittest.main()