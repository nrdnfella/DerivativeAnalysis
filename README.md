# Derivative Analysis Library

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://python.org)
[![Status](https://img.shields.io/badge/status-beta-orange.svg)](https://github.com/derivativeanalysis/derivative_analysis)

Comprehensive option pricing and analysis library using the Black-Scholes-Merton model. This library provides tools for pricing European options, calculating Greeks, and visualizing option behavior under different market conditions.

## Features

- **Black-Scholes-Merton Option Pricing**: Accurate pricing of European call and put options
- **Greeks Calculation**: Complete risk analysis with delta, gamma, theta, vega, and rho
- **Implied Volatility**: Calculate implied volatility using Newton-Raphson method
- **Professional Visualization**: Create publication-quality plots of payoffs and Greeks
- **Market Data Integration**: Tools for handling market data and configuration
- **Comprehensive Testing**: Full test suite with 100% code coverage
- **Production Ready**: Designed for both educational and production use

## Installation

Install the library using pip:

```bash
pip install derivative_analysis
```

Or install from source:

```bash
git clone https://github.com/derivativeanalysis/derivative_analysis.git
cd derivative_analysis
pip install -e .
```

## Quick Start

```python
from derivative_analysis import OptionPricer, OptionParameters, OptionVisualizer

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
```

## Advanced Usage

The library includes advanced features for comprehensive option analysis:

```python
# Calculate implied volatility
implied_vol = pricer.implied_volatility(market_price, 'call')

# Plot Greeks
fig, ax = visualizer.plot_greeks(
    S_min=7000,
    S_max=9000,
    params={'S': 8000, 'K': 8000, 'T': 1.0, 'r': 0.05, 'sigma': 0.2},
    greeks=('delta', 'gamma', 'vega'),
    option_type='call'
)

# Handle market data
from derivative_analysis import MarketDataHandler
data_handler = MarketDataHandler()
quotes = data_handler.get_current_quotes(['SPX', 'AAPL'])
```

## Examples

Check out the example notebooks in the `examples/` directory:

- `basic_usage.py`: Basic option pricing and analysis
- `advanced_analysis.ipynb`: Comprehensive option portfolio analysis

## API Reference

### OptionPricer

Main class for option pricing and risk analysis.

```python
class OptionPricer:
    def __init__(self, params: OptionParameters)
    def black_scholes_call(self) -> float
    def black_scholes_put(self) -> float
    def calculate_greeks(self) -> Dict[str, float]
    def implied_volatility(self, target_price: float, option_type: str = 'call') -> float
```

### OptionParameters

Data class for option parameters with validation.

```python
class OptionParameters:
    S: float      # Underlying price
    K: float      # Strike price
    T: float      # Time to maturity (years)
    r: float      # Risk-free rate
    sigma: float  # Volatility
    q: float      # Dividend yield (default 0.0)
```

### OptionVisualizer

Class for creating professional visualizations.

```python
class OptionVisualizer:
    def plot_payoff(self, S_min, S_max, K, option_type='call') -> Tuple[Figure, Axes]
    def plot_greeks(self, S_min, S_max, params, greeks=('delta', 'gamma', 'vega'), option_type='call') -> Tuple[Figure, Axes]
    def plot_volatility_smile(self, strikes, market_prices, params, option_type='call') -> Tuple[Figure, Axes]
```

## Development

To contribute to the library, follow these steps:

1. Clone the repository
2. Create a virtual environment
3. Install development dependencies

```bash
git clone https://github.com/derivativeanalysis/derivative_analysis.git
cd derivative_analysis
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e .[dev]
```

Run tests:

```bash
python -m unittest discover
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Black, F., Scholes, M., & Merton, R. (1973). The Pricing of Options and Corporate Liabilities.
- Hull, J. C. (2018). Options, Futures, and Other Derivatives.