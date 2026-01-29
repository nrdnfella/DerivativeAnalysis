"""
Derivative Analysis Library - Comprehensive option pricing and analysis tools.

This library provides a complete solution for option pricing, risk analysis,
and visualization. It implements the Black-Scholes-Merton model for European
options and provides tools for calculating prices, Greeks, and implied volatility.

Key Features:
- Black-Scholes-Merton option pricing model
- Calculation of all major Greeks (delta, gamma, theta, vega, rho)
- Implied volatility calculation using Newton-Raphson method
- Professional visualization of payoffs and Greeks
- Market data handling and configuration management
- Comprehensive testing and documentation

Usage:
    from derivative_analysis.core import OptionPricer, OptionParameters
    from derivative_analysis.visualization import OptionVisualizer
    
    # Define option parameters
    params = OptionParameters(S=8000, K=8000, T=1.0, r=0.05, sigma=0.2)
    
    # Create option pricer
    pricer = OptionPricer(params)
    
    # Calculate option price
    call_price = pricer.black_scholes_call()
    put_price = pricer.black_scholes_put()
    
    # Calculate Greeks
    greeks = pricer.calculate_greeks()
    
    # Create visualization
    visualizer = OptionVisualizer()
    fig, ax = visualizer.plot_payoff(7000, 9000, 8000, 'call')
"""

# Import core classes
from .core import OptionPricer, OptionParameters

# Import visualization classes
from .visualization import OptionVisualizer

# Import data handling classes
from .data import MarketDataHandler, ConfigManager, ResultsStorage

# Library metadata
__version__ = "0.1.0"
__author__ = "Derivative Analysis Team"
__email__ = "info@derivativeanalysis.com"
__license__ = "MIT"

# Define what gets imported with "from derivative_analysis import *"
__all__ = [
    'OptionPricer',
    'OptionParameters',
    'OptionVisualizer',
    'MarketDataHandler',
    'ConfigManager',
    'ResultsStorage'
]