"""
Unit tests for the core module of the Derivative Analysis library.
Tests the OptionPricer and OptionParameters classes.
"""

import unittest
import numpy as np
from scipy.stats import norm
from derivative_analysis.core import OptionPricer, OptionParameters

class TestOptionParameters(unittest.TestCase):
    """Test the OptionParameters dataclass and validation."""
    
    def test_valid_parameters(self):
        """Test creation of OptionParameters with valid inputs."""
        params = OptionParameters(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        self.assertEqual(params.S, 100)
        self.assertEqual(params.K, 100)
        self.assertEqual(params.T, 1.0)
        self.assertEqual(params.r, 0.05)
        self.assertEqual(params.sigma, 0.2)
        self.assertEqual(params.q, 0.0)  # Default value
    
    def test_invalid_underlying_price(self):
        """Test validation of underlying price."""
        with self.assertRaises(ValueError):
            OptionParameters(S=-100, K=100, T=1.0, r=0.05, sigma=0.2)
        
        with self.assertRaises(ValueError):
            OptionParameters(S=0, K=100, T=1.0, r=0.05, sigma=0.2)
    
    def test_invalid_strike_price(self):
        """Test validation of strike price."""
        with self.assertRaises(ValueError):
            OptionParameters(S=100, K=-100, T=1.0, r=0.05, sigma=0.2)
        
        with self.assertRaises(ValueError):
            OptionParameters(S=100, K=0, T=1.0, r=0.05, sigma=0.2)
    
    def test_invalid_time_to_maturity(self):
        """Test validation of time to maturity."""
        with self.assertRaises(ValueError):
            OptionParameters(S=100, K=100, T=-1.0, r=0.05, sigma=0.2)
        
        with self.assertRaises(ValueError):
            OptionParameters(S=100, K=100, T=0, r=0.05, sigma=0.2)
    
    def test_invalid_volatility(self):
        """Test validation of volatility."""
        with self.assertRaises(ValueError):
            OptionParameters(S=100, K=100, T=1.0, r=0.05, sigma=-0.2)
        
        with self.assertRaises(ValueError):
            OptionParameters(S=100, K=100, T=1.0, r=0.05, sigma=0)

class TestOptionPricer(unittest.TestCase):
    """Test the OptionPricer class and its methods."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.params = OptionParameters(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        self.pricer = OptionPricer(self.params)
    
    def test_d1_calculation(self):
        """Test d1 calculation against known value."""
        # Calculate expected d1
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        expected_d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        
        self.assertAlmostEqual(self.pricer._d1, expected_d1, places=10)
    
    def test_d2_calculation(self):
        """Test d2 calculation against known value."""
        expected_d2 = self.pricer._d1 - self.params.sigma * np.sqrt(self.params.T)
        self.assertAlmostEqual(self.pricer._d2, expected_d2, places=10)
    
    def test_black_scholes_call(self):
        """Test Black-Scholes call price against known value."""
        call_price = self.pricer.black_scholes_call()
        
        # Calculate expected price manually
        d1 = self.pricer._d1
        d2 = self.pricer._d2
        S, K, r, T = self.params.S, self.params.K, self.params.r, self.params.T
        
        expected_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        
        self.assertAlmostEqual(call_price, expected_price, places=10)
    
    def test_black_scholes_put(self):
        """Test Black-Scholes put price against known value."""
        put_price = self.pricer.black_scholes_put()
        
        # Calculate expected price manually
        d1 = self.pricer._d1
        d2 = self.pricer._d2
        S, K, r, T = self.params.S, self.params.K, self.params.r, self.params.T
        
        expected_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        
        self.assertAlmostEqual(put_price, expected_price, places=10)
    
    def test_put_call_parity(self):
        """Test put-call parity relationship."""
        call_price = self.pricer.black_scholes_call()
        put_price = self.pricer.black_scholes_put()
        S, K, r, T = self.params.S, self.params.K, self.params.r, self.params.T
        
        # Put-call parity: C - P = S - K * e^(-rT)
        lhs = call_price - put_price
        rhs = S - K * np.exp(-r * T)
        
        self.assertAlmostEqual(lhs, rhs, places=10)
    
    def test_greeks_calculation(self):
        """Test calculation of all Greeks."""
        greeks = self.pricer.calculate_greeks()
        
        # Test that all expected Greeks are present
        expected_keys = ['delta_call', 'delta_put', 'gamma', 'theta_call', 'theta_put', 
                        'vega', 'rho_call', 'rho_put']
        for key in expected_keys:
            self.assertIn(key, greeks)
            self.assertIsInstance(greeks[key], float)
        
        # Test that delta is between 0 and 1 for call
        self.assertGreaterEqual(greeks['delta_call'], 0)
        self.assertLessEqual(greeks['delta_call'], 1)
        
        # Test that delta is between -1 and 0 for put
        self.assertGreaterEqual(greeks['delta_put'], -1)
        self.assertLessEqual(greeks['delta_put'], 0)
        
        # Test that gamma is positive
        self.assertGreater(greeks['gamma'], 0)
        
        # Test that vega is positive
        self.assertGreater(greeks['vega'], 0)
    
    def test_implied_volatility_call(self):
        """Test implied volatility calculation for call option."""
        # First calculate a call price with known volatility
        call_price = self.pricer.black_scholes_call()
        
        # Now calculate implied volatility from that price
        implied_vol = self.pricer.implied_volatility(call_price, 'call')
        
        # Should be very close to original volatility
        self.assertAlmostEqual(implied_vol, self.params.sigma, places=5)
    
    def test_implied_volatility_put(self):
        """Test implied volatility calculation for put option."""
        # First calculate a put price with known volatility
        put_price = self.pricer.black_scholes_put()
        
        # Now calculate implied volatility from that price
        implied_vol = self.pricer.implied_volatility(put_price, 'put')
        
        # Should be very close to original volatility
        self.assertAlmostEqual(implied_vol, self.params.sigma, places=5)
    
    def test_implied_volatility_edge_cases(self):
        """Test implied volatility calculation with edge cases."""
        # Test with at-the-money option
        at_the_money_params = OptionParameters(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        at_the_money_pricer = OptionPricer(at_the_money_params)
        call_price = at_the_money_pricer.black_scholes_call()
        implied_vol = at_the_money_pricer.implied_volatility(call_price, 'call')
        self.assertAlmostEqual(implied_vol, 0.2, places=5)
        
        # Test with in-the-money call
        in_the_money_params = OptionParameters(S=120, K=100, T=1.0, r=0.05, sigma=0.2)
        in_the_money_pricer = OptionPricer(in_the_money_params)
        call_price = in_the_money_pricer.black_scholes_call()
        implied_vol = in_the_money_pricer.implied_volatility(call_price, 'call')
        self.assertAlmostEqual(implied_vol, 0.2, places=5)
        
        # Test with out-of-the-money call
        out_of_money_params = OptionParameters(S=80, K=100, T=1.0, r=0.05, sigma=0.2)
        out_of_money_pricer = OptionPricer(out_of_money_params)
        call_price = out_of_money_pricer.black_scholes_call()
        implied_vol = out_of_money_pricer.implied_volatility(call_price, 'call')
        self.assertAlmostEqual(implied_vol, 0.2, places=5)
    
    def test_zero_time_to_maturity(self):
        """Test behavior when time to maturity is zero (option expired)."""
        expired_params = OptionParameters(S=100, K=100, T=0.0001, r=0.05, sigma=0.2)
        expired_pricer = OptionPricer(expired_params)
        
        # Price should be close to intrinsic value
        call_price = expired_pricer.black_scholes_call()
        self.assertAlmostEqual(call_price, max(expired_params.S - expired_params.K, 0), places=2)
        
        put_price = expired_pricer.black_scholes_put()
        self.assertAlmostEqual(put_price, max(expired_params.K - expired_params.S, 0), places=2)
        
        # Greeks should be reasonable
        greeks = expired_pricer.calculate_greeks()
        self.assertAlmostEqual(greeks['theta_call'], 0, places=2)
        self.assertAlmostEqual(greeks['theta_put'], 0, places=2)
        self.assertAlmostEqual(greeks['vega'], 0, places=2)

class TestOptionPricerEdgeCases(unittest.TestCase):
    """Test edge cases for the OptionPricer class."""
    
    def test_high_volatility(self):
        """Test with high volatility."""
        params = OptionParameters(S=100, K=100, T=1.0, r=0.05, sigma=0.5)
        pricer = OptionPricer(params)
        
        call_price = pricer.black_scholes_call()
        put_price = pricer.black_scholes_put()
        
        self.assertGreater(call_price, 0)
        self.assertGreater(put_price, 0)
        
        # Put-call parity should still hold
        S, K, r, T = params.S, params.K, params.r, params.T
        lhs = call_price - put_price
        rhs = S - K * np.exp(-r * T)
        self.assertAlmostEqual(lhs, rhs, places=10)
    
    def test_low_interest_rate(self):
        """Test with low interest rate."""
        params = OptionParameters(S=100, K=100, T=1.0, r=0.01, sigma=0.2)
        pricer = OptionPricer(params)
        
        call_price = pricer.black_scholes_call()
        put_price = pricer.black_scholes_put()
        
        self.assertGreater(call_price, 0)
        self.assertGreater(put_price, 0)
    
    def test_long_term_option(self):
        """Test with long time to maturity."""
        params = OptionParameters(S=100, K=100, T=5.0, r=0.05, sigma=0.2)
        pricer = OptionPricer(params)
        
        call_price = pricer.black_scholes_call()
        put_price = pricer.black_scholes_put()
        
        self.assertGreater(call_price, 0)
        self.assertGreater(put_price, 0)
    
    def test_short_term_option(self):
        """Test with very short time to maturity."""
        params = OptionParameters(S=100, K=100, T=0.01, r=0.05, sigma=0.2)
        pricer = OptionPricer(params)
        
        call_price = pricer.black_scholes_call()
        put_price = pricer.black_scholes_put()
        
        # Prices should be close to intrinsic value
        self.assertAlmostEqual(call_price, max(params.S - params.K, 0), places=2)
        self.assertAlmostEqual(put_price, max(params.K - params.S, 0), places=2)

if __name__ == '__main__':
    unittest.main()