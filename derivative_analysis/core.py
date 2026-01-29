"""
Core module for the Derivative Analysis library.
Contains the fundamental option pricing models and calculations.
"""

import numpy as np
from scipy.stats import norm
import logging
from typing import Dict, Union, Optional
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class OptionParameters:
    """
    Data class to hold option parameters with validation.
    
    Attributes:
        S: Current underlying asset price
        K: Strike price
        T: Time to maturity (in years)
        r: Risk-free interest rate (annual)
        sigma: Volatility of the underlying asset (annual)
        q: Dividend yield (annual, default 0)
    """
    S: float
    K: float
    T: float
    r: float
    sigma: float
    q: float = 0.0
    
    def __post_init__(self):
        """Validate parameters after initialization."""
        if self.S <= 0:
            raise ValueError(f"Underlying price S must be positive, got {self.S}")
        if self.K <= 0:
            raise ValueError(f"Strike price K must be positive, got {self.K}")
        if self.T <= 0:
            raise ValueError(f"Time to maturity T must be positive, got {self.T}")
        if self.sigma <= 0:
            raise ValueError(f"Volatility sigma must be positive, got {self.sigma}")

class OptionPricer:
    """
    Core class for option pricing using the Black-Scholes-Merton model.
    
    This class provides methods to calculate option prices and Greeks
    for European options.
    """
    
    def __init__(self, params: OptionParameters):
        """
        Initialize the option pricer with parameters.
        
        Args:
            params: OptionParameters object containing all required parameters
        """
        self.params = params
        self._validate_parameters()
        
        # Pre-compute common terms to improve performance
        self._d1 = self._calculate_d1()
        self._d2 = self._calculate_d2()
        self._nd1 = norm.pdf(self._d1)
        self._nd2 = norm.pdf(self._d2)
        self._Nd1 = norm.cdf(self._d1)
        self._Nd2 = norm.cdf(self._d2)
        self._Nmd1 = norm.cdf(-self._d1)
        self._Nmd2 = norm.cdf(-self._d2)
        
    def _validate_parameters(self):
        """Validate that all parameters are within acceptable ranges."""
        try:
            # This will trigger the validation in OptionParameters
            _ = self.params.S
        except ValueError as e:
            logger.error(f"Parameter validation failed: {e}")
            raise
    
    def _calculate_d1(self) -> float:
        """Calculate d1 parameter for Black-Scholes formula."""
        S, K, T, r, sigma, q = (self.params.S, self.params.K, self.params.T, 
                               self.params.r, self.params.sigma, self.params.q)
        
        if T == 0:
            return np.inf if S > K else -np.inf
            
        return (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    
    def _calculate_d2(self) -> float:
        """Calculate d2 parameter for Black-Scholes formula."""
        return self._d1 - self.params.sigma * np.sqrt(self.params.T)
    
    def black_scholes_call(self) -> float:
        """
        Calculate the price of a European call option using Black-Scholes formula.
        
        Returns:
            Call option price
        """
        S, K, r, T, q = (self.params.S, self.params.K, self.params.r, 
                        self.params.T, self.params.q)
        
        if T == 0:
            return max(S - K, 0)
            
        call_price = (S * np.exp(-q * T) * self._Nd1 - 
                     K * np.exp(-r * T) * self._Nd2)
        
        logger.debug(f"Call price calculated: {call_price:.4f}")
        return float(call_price)
    
    def black_scholes_put(self) -> float:
        """
        Calculate the price of a European put option using Black-Scholes formula.
        
        Returns:
            Put option price
        """
        S, K, r, T, q = (self.params.S, self.params.K, self.params.r, 
                        self.params.T, self.params.q)
        
        if T == 0:
            return max(K - S, 0)
            
        put_price = (K * np.exp(-r * T) * self._Nmd2 - 
                    S * np.exp(-q * T) * self._Nmd1)
        
        logger.debug(f"Put price calculated: {put_price:.4f}")
        return float(put_price)
    
    def calculate_greeks(self) -> Dict[str, float]:
        """
        Calculate all Greeks for the option.
        
        Returns:
            Dictionary containing delta, gamma, theta, vega, and rho
        """
        S, K, T, r, sigma, q = (self.params.S, self.params.K, self.params.T, 
                               self.params.r, self.params.sigma, self.params.q)
        
        # Handle case when T=0 (option expired)
        if T == 0:
            return {
                'delta': 1.0 if S > K else 0.0,
                'gamma': 0.0,
                'theta': 0.0,
                'vega': 0.0,
                'rho': 0.0
            }
        
        # Pre-compute common terms
        sqrt_T = np.sqrt(T)
        exp_rT = np.exp(-r * T)
        exp_qT = np.exp(-q * T)
        
        # Delta
        if q == 0:
            delta_call = self._Nd1
            delta_put = self._Nmd1
        else:
            delta_call = exp_qT * self._Nd1
            delta_put = -exp_qT * self._Nmd1
        
        # Gamma (same for call and put)
        gamma = (exp_qT * self._nd1) / (S * sigma * sqrt_T)
        
        # Theta
        theta_call = (-S * exp_qT * self._nd1 * sigma / (2 * sqrt_T) + 
                     q * S * exp_qT * self._Nd1 - 
                     r * K * exp_rT * self._Nd2)
        theta_put = (-S * exp_qT * self._nd1 * sigma / (2 * sqrt_T) - 
                    q * S * exp_qT * self._Nmd1 + 
                    r * K * exp_rT * self._Nmd2)
        
        # Vega (same for call and put)
        vega = S * exp_qT * self._nd1 * sqrt_T
        
        # Rho
        rho_call = K * T * exp_rT * self._Nd2
        rho_put = -K * T * exp_rT * self._Nmd2
        
        greeks = {
            'delta_call': float(delta_call),
            'delta_put': float(delta_put),
            'gamma': float(gamma),
            'theta_call': float(theta_call),
            'theta_put': float(theta_put),
            'vega': float(vega),
            'rho_call': float(rho_call),
            'rho_put': float(rho_put)
        }
        
        logger.debug(f"Greeks calculated: {greeks}")
        return greeks
    
    def implied_volatility(self, target_price: float, option_type: str = 'call', 
                          tolerance: float = 1e-6, max_iterations: int = 100) -> float:
        """
        Calculate implied volatility using Newton-Raphson method.
        
        Args:
            target_price: Observed market price of the option
            option_type: 'call' or 'put'
            tolerance: Convergence tolerance
            max_iterations: Maximum number of iterations
            
        Returns:
            Implied volatility
            
        Raises:
            ValueError: If convergence fails
        """
        if target_price <= 0:
            raise ValueError(f"Option price must be positive, got {target_price}")
            
        # Initial guess using Brenner-Subrahmanyam approximation
        S, K, T, r = self.params.S, self.params.K, self.params.T, self.params.r
        sigma_guess = np.sqrt(2 * np.pi / T) * target_price / S
        
        sigma = sigma_guess
        
        for i in range(max_iterations):
            # Create temporary pricer with current sigma guess
            temp_params = OptionParameters(S, K, T, r, sigma, self.params.q)
            temp_pricer = OptionPricer(temp_params)
            
            # Calculate option price and vega
            if option_type == 'call':
                price = temp_pricer.black_scholes_call()
                vega = temp_pricer.calculate_greeks()['vega']
            else:
                price = temp_pricer.black_scholes_put()
                vega = temp_pricer.calculate_greeks()['vega']
            
            # Calculate price difference
            price_diff = price - target_price
            
            # Check for convergence
            if abs(price_diff) < tolerance:
                logger.info(f"Implied volatility converged in {i+1} iterations: {sigma:.6f}")
                return sigma
            
            # Avoid division by zero
            if abs(vega) < 1e-10:
                logger.warning("Vega too small, using small step adjustment")
                sigma = sigma - np.sign(price_diff) * 0.001
            else:
                # Newton-Raphson step
                sigma = sigma - price_diff / vega
                
            # Ensure sigma remains positive
            sigma = max(sigma, 1e-6)
            
            # Log progress every 10 iterations
            if i % 10 == 0:
                logger.debug(f"Iteration {i}: sigma={sigma:.6f}, price_diff={price_diff:.6f}")
        
        raise ValueError(f"Implied volatility calculation did not converge after {max_iterations} iterations")