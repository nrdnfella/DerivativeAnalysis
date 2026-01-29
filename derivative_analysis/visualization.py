"""
Visualization module for the Derivative Analysis library.
Provides tools for creating professional-quality plots of option payoffs and Greeks.
"""

import numpy as np
import matplotlib as mp
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Dict, Any
import warnings

# Configure matplotlib
mp.rcParams['font.family'] = 'serif'
mp.rcParams['figure.figsize'] = (10, 6)
mp.rcParams['axes.grid'] = True
mp.rcParams['grid.alpha'] = 0.3
mp.rcParams['lines.linewidth'] = 2.5
mp.rcParams['axes.labelsize'] = 11
mp.rcParams['axes.titlesize'] = 12
mp.rcParams['axes.titleweight'] = 'bold'
mp.rcParams['legend.fontsize'] = 10

class OptionVisualizer:
    """
    Class for creating visualizations of option payoffs and Greeks.
    
    This module provides methods to create professional-quality plots
    for analyzing option behavior under different market conditions.
    """
    
    def __init__(self, style: str = 'default'):
        """
        Initialize the visualizer with a specific style.
        
        Args:
            style: Plot style ('default', 'dark', 'minimal')
        """
        self.style = style
        self._set_style(style)
    
    def _set_style(self, style: str):
        """Set the plotting style based on the specified style."""
        if style == 'dark':
            plt.style.use('dark_background')
            mp.rcParams['axes.facecolor'] = '#1e1e1e'
            mp.rcParams['figure.facecolor'] = '#1e1e1e'
            mp.rcParams['text.color'] = 'white'
            mp.rcParams['axes.labelcolor'] = 'white'
            mp.rcParams['xtick.color'] = 'white'
            mp.rcParams['ytick.color'] = 'white'
        elif style == 'minimal':
            mp.rcParams['axes.grid'] = False
            mp.rcParams['axes.spines.top'] = False
            mp.rcParams['axes.spines.right'] = False
        else:  # default
            plt.style.use('default')
            mp.rcParams['axes.facecolor'] = 'white'
            mp.rcParams['figure.facecolor'] = 'white'
            mp.rcParams['text.color'] = 'black'
            mp.rcParams['axes.labelcolor'] = 'black'
            mp.rcParams['xtick.color'] = 'black'
            mp.rcParams['ytick.color'] = 'black'
    
    def plot_payoff(self, 
                   S_min: float, 
                   S_max: float, 
                   K: float, 
                   option_type: str = 'call',
                   n_points: int = 100,
                   show_strike: bool = True,
                   title: Optional[str] = None,
                   ax: Optional[plt.Axes] = None) -> Tuple[plt.Figure, plt.Axes]:
        """
        Plot the payoff diagram for a European option at maturity.
        
        Args:
            S_min: Minimum spot price for the plot
            S_max: Maximum spot price for the plot
            K: Strike price
            option_type: 'call' or 'put'
            n_points: Number of points to plot
            show_strike: Whether to show the strike price line
            title: Custom title for the plot
            ax: Optional matplotlib axes to plot on
            
        Returns:
            Tuple of (figure, axes)
        """
        if S_min >= S_max:
            raise ValueError(f"S_min must be less than S_max, got {S_min} and {S_max}")
        if K < S_min or K > S_max:
            warnings.warn(f"Strike price {K} is outside the plot range [{S_min}, {S_max}]")
        
        # Generate spot prices
        S = np.linspace(S_min, S_max, n_points)
        
        # Calculate payoff
        if option_type.lower() == 'call':
            payoff = np.maximum(S - K, 0)
            label = 'Call Option Payoff'
            color = 'steelblue'
        elif option_type.lower() == 'put':
            payoff = np.maximum(K - S, 0)
            label = 'Put Option Payoff'
            color = 'darkorange'
        else:
            raise ValueError(f"option_type must be 'call' or 'put', got {option_type}")
        
        # Create plot
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()
        
        # Plot payoff curve
        ax.plot(S, payoff, label=label, color=color)
        
        # Add reference lines
        if show_strike:
            ax.axvline(K, color='red', linestyle='--', linewidth=1.5, alpha=0.7, 
                      label=f'Strike Price K = ${K:,.0f}')
        
        ax.axhline(0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        
        # Labels and formatting
        ax.set_xlabel(r'Spot Price at Maturity $S_T$ (\$)')
        ax.set_ylabel(r'Intrinsic Value (Payoff) (\$)')
        
        if title is None:
            title = f'European {option_type.capitalize()} Option - Intrinsic Value at Maturity'
        ax.set_title(title)
        
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return fig, ax
    
    def plot_greeks(self,
                   S_min: float,
                   S_max: float,
                   params: Dict[str, float],
                   greeks: Optional[Tuple[str, ...]] = None,
                   n_points: int = 100,
                   option_type: str = 'call',
                   title: Optional[str] = None,
                   ax: Optional[plt.Axes] = None) -> Tuple[plt.Figure, plt.Axes]:
        """
        Plot the Greeks as a function of the underlying asset price.
        
        Args:
            S_min: Minimum spot price for the plot
            S_max: Maximum spot price for the plot
            params: Dictionary containing option parameters (S, K, T, r, sigma, q)
            greeks: Tuple of Greeks to plot ('delta', 'gamma', 'theta', 'vega', 'rho')
            n_points: Number of points to plot
            option_type: 'call' or 'put'
            title: Custom title for the plot
            ax: Optional matplotlib axes to plot on
            
        Returns:
            Tuple of (figure, axes)
        """
        from .core import OptionPricer, OptionParameters
        
        if S_min >= S_max:
            raise ValueError(f"S_min must be less than S_max, got {S_min} and {S_max}")
        
        # Validate required parameters
        required_params = ['K', 'T', 'r', 'sigma']
        for param in required_params:
            if param not in params:
                raise ValueError(f"Missing required parameter: {param}")
        
        # Set default Greeks to plot
        if greeks is None:
            greeks = ('delta', 'gamma', 'vega')
        
        # Generate spot prices
        S_range = np.linspace(S_min, S_max, n_points)
        
        # Initialize arrays to store Greek values
        greek_values = {greek: np.zeros(n_points) for greek in greeks}
        
        # Calculate Greeks for each spot price
        for i, S in enumerate(S_range):
            # Create temporary parameters with current spot price
            temp_params = params.copy()
            temp_params['S'] = S
            
            # Create option pricer
            option_params = OptionParameters(**temp_params)
            pricer = OptionPricer(option_params)
            
            # Calculate Greeks
            calculated_greeks = pricer.calculate_greeks()
            
            # Extract requested Greeks
            for greek in greeks:
                if greek == 'delta':
                    greek_key = f'delta_{option_type}'
                elif greek == 'theta':
                    greek_key = f'theta_{option_type}'
                elif greek == 'rho':
                    greek_key = f'rho_{option_type}'
                else:
                    greek_key = greek
                    
                if greek_key in calculated_greeks:
                    greek_values[greek][i] = calculated_greeks[greek_key]
                else:
                    warnings.warn(f"Could not calculate {greek} for option type {option_type}")
                    greek_values[greek][i] = np.nan
        
        # Create plot
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()
        
        # Define colors for different Greeks
        colors = {
            'delta': 'steelblue',
            'gamma': 'darkgreen',
            'theta': 'darkred',
            'vega': 'purple',
            'rho': 'orange'
        }
        
        # Plot each Greek
        for greek in greeks:
            if greek in colors:
                ax.plot(S_range, greek_values[greek], 
                       label=greek.capitalize(), color=colors[greek])
        
        # Labels and formatting
        ax.set_xlabel(r'Underlying Asset Price $S$ (\$)')
        ax.set_ylabel('Greek Value')
        
        if title is None:
            greeks_str = ', '.join([g.capitalize() for g in greeks])
            title = f'Option Greeks vs. Underlying Price\n({option_type.capitalize()} Option)'
        ax.set_title(title)
        
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return fig, ax
    
    def plot_volatility_smile(self,
                            strikes: np.ndarray,
                            market_prices: np.ndarray,
                            params: Dict[str, float],
                            option_type: str = 'call',
                            risk_free_rate: Optional[float] = None,
                            n_points: int = 100,
                            title: Optional[str] = None,
                            ax: Optional[plt.Axes] = None) -> Tuple[plt.Figure, plt.Axes]:
        """
        Plot the volatility smile/skew from market option prices.
        
        Args:
            strikes: Array of strike prices
            market_prices: Array of market option prices
            params: Dictionary containing common option parameters (S, T, r, q)
            option_type: 'call' or 'put'
            risk_free_rate: Risk-free rate (if different from params['r'])
            n_points: Number of points for smooth curve
            title: Custom title for the plot
            ax: Optional matplotlib axes to plot on
            
        Returns:
            Tuple of (figure, axes)
        """
        from .core import OptionPricer, OptionParameters
        
        # Validate inputs
        if len(strikes) != len(market_prices):
            raise ValueError("strikes and market_prices must have the same length")
        
        # Extract common parameters
        required_params = ['S', 'T', 'q']
        for param in required_params:
            if param not in params:
                raise ValueError(f"Missing required parameter: {param}")
        
        r = risk_free_rate if risk_free_rate is not None else params.get('r', 0.0)
        
        # Calculate implied volatilities
        implied_vols = []
        
        for strike, market_price in zip(strikes, market_prices):
            try:
                # Create parameters for this strike
                strike_params = params.copy()
                strike_params['K'] = strike
                strike_params['r'] = r
                
                # Create option parameters
                option_params = OptionParameters(**strike_params)
                
                # Create pricer and calculate implied volatility
                pricer = OptionPricer(option_params)
                iv = pricer.implied_volatility(market_price, option_type)
                implied_vols.append(iv)
                
            except Exception as e:
                warnings.warn(f"Could not calculate implied volatility for strike {strike}: {e}")
                implied_vols.append(np.nan)
        
        # Convert to numpy array
        implied_vols = np.array(implied_vols)
        
        # Create plot
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()
        
        # Plot volatility smile
        ax.plot(strikes, implied_vols, 'o-', color='steelblue', markersize=4)
        
        # Labels and formatting
        ax.set_xlabel(r'Strike Price $K$ (\$)')
        ax.set_ylabel('Implied Volatility')
        
        if title is None:
            title = f'Volatility Smile/Skew\n{option_type.capitalize()} Options, T={params["T"]:.2f} years'
        ax.set_title(title)
        
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return fig, ax
    
    def save_plot(self, fig: plt.Figure, filepath: str, dpi: int = 300, 
                  transparent: bool = False):
        """
        Save the plot to a file with high quality.
        
        Args:
            fig: Matplotlib figure to save
            filepath: Path to save the file
            dpi: Resolution in dots per inch
            transparent: Whether to use transparent background
        """
        fig.savefig(filepath, dpi=dpi, bbox_inches='tight', transparent=transparent)
        plt.close(fig)