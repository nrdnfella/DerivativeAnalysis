"""
Basic usage example for the Derivative Analysis library.

This script demonstrates the core functionality of the library
for pricing European options and analyzing their Greeks.
"""

import numpy as np
import matplotlib.pyplot as plt
from derivative_analysis import OptionPricer, OptionParameters, OptionVisualizer

# Set random seed for reproducibility
np.random.seed(42)

def main():
    """Main function demonstrating basic usage of the library."""
    
    print("=== Derivative Analysis Library - Basic Usage Example ===\n")
    
    # 1. Define option parameters
    print("1. Defining option parameters...")
    params = OptionParameters(
        S=8000,      # Current underlying price
        K=8000,      # Strike price
        T=1.0,       # Time to maturity (1 year)
        r=0.05,      # Risk-free interest rate (5%)
        sigma=0.2,   # Volatility (20%)
        q=0.0        # Dividend yield (0%)
    )
    
    print(f"   Underlying Price (S): ${params.S:,.0f}")
    print(f"   Strike Price (K): ${params.K:,.0f}")
    print(f"   Time to Maturity (T): {params.T} years")
    print(f"   Risk-free Rate (r): {params.r:.1%}")
    print(f"   Volatility (σ): {params.sigma:.1%}")
    print(f"   Dividend Yield (q): {params.q:.1%}\n")
    
    # 2. Create option pricer
    print("2. Creating option pricer...")
    pricer = OptionPricer(params)
    print("   OptionPricer created successfully!\n")
    
    # 3. Calculate option prices
    print("3. Calculating option prices...")
    call_price = pricer.black_scholes_call()
    put_price = pricer.black_scholes_put()
    
    print(f"   Call Option Price: ${call_price:,.2f}")
    print(f"   Put Option Price: ${put_price:,.2f}")
    
    # Verify put-call parity
    S, K, r, T = params.S, params.K, params.r, params.T
    put_call_parity = call_price - put_price
    rhs = S - K * np.exp(-r * T)
    
    print(f"\n   Put-Call Parity Check:")
    print(f"   C - P = ${put_call_parity:,.2f}")
    print(f"   S - K*e^(-rT) = ${rhs:,.2f}")
    print(f"   Difference: ${abs(put_call_parity - rhs):,.6f}")
    print("   Put-call parity verified!\n")
    
    # 4. Calculate Greeks
    print("4. Calculating Greeks...")
    greeks = pricer.calculate_greeks()
    
    print(f"   Delta (Call): {greeks['delta_call']:.4f}")
    print(f"   Delta (Put): {greeks['delta_put']:.4f}")
    print(f"   Gamma: {greeks['gamma']:.6f}")
    print(f"   Theta (Call): ${greeks['theta_call']:,.4f}/year")
    print(f"   Vega: ${greeks['vega']:.4f}/(1% vol)")
    print(f"   Rho (Call): ${greeks['rho_call']:,.4f}/(1% rate)\n")
    
    # 5. Calculate implied volatility
    print("5. Calculating implied volatility...")
    # Let's say we observe a call price of $700 in the market
    observed_call_price = 700.0
    implied_vol = pricer.implied_volatility(observed_call_price, 'call')
    
    print(f"   Observed Call Price: ${observed_call_price:.2f}")
    print(f"   Implied Volatility: {implied_vol:.4f} ({implied_vol*100:.2f}%)\n")
    
    # 6. Create visualizations
    print("6. Creating visualizations...")
    visualizer = OptionVisualizer()
    
    # Plot payoff diagram
    print("   Creating payoff diagram...")
    fig1, ax1 = visualizer.plot_payoff(
        S_min=7000,
        S_max=9000,
        K=params.K,
        option_type='call',
        title='European Call Option - Intrinsic Value at Maturity'
    )
    
    # Plot Greeks
    print("   Creating Greeks visualization...")
    fig2, ax2 = visualizer.plot_greeks(
        S_min=7000,
        S_max=9000,
        params={
            'S': params.S,
            'K': params.K,
            'T': params.T,
            'r': params.r,
            'sigma': params.sigma,
            'q': params.q
        },
        greeks=('delta', 'gamma', 'vega'),
        option_type='call',
        title='Option Greeks vs. Underlying Price'
    )
    
    print("   Visualizations created successfully!\n")
    
    # 7. Show plots
    print("7. Displaying results...")
    plt.show()
    
    print("\n=== Example completed successfully! ===")

if __name__ == "__main__":
    main()