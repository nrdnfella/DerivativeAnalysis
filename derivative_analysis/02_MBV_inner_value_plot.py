"""
European Call Option - Intrinsic Value Visualization
Demonstrates the payoff function of a European call option at maturity.
"""

import numpy as np
import matplotlib as mp
import matplotlib.pyplot as plt

# Configure plotting style
mp.rcParams['font.family'] = 'serif'
mp.rcParams['figure.figsize'] = (10, 6)

# ===== Option Parameters =====
K = 8000  # Strike price (exercise price)

# ===== Generate Data =====
S = np.linspace(7000, 9000, 100)  # Spot price at maturity
payoff = np.maximum(S - K, 0)     # Intrinsic value (payoff) of call option

# ===== Create Visualization =====
fig, ax = plt.subplots()

# Plot payoff curve
ax.plot(S, payoff, lw=2.5, label='Call Option Payoff', color='steelblue')

# Add reference lines
ax.axvline(K, color='red', linestyle='--', linewidth=1.5, alpha=0.7, 
           label=f'Strike Price K = ${K:,.0f}')
ax.axhline(0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)

# ===== Labels and Formatting =====
ax.set_xlabel(r'Spot Price at Maturity $S_T$ (\$)', fontsize=11)
ax.set_ylabel(r'Intrinsic Value (Payoff) (\$)', fontsize=11)
ax.set_title('European Call Option - Intrinsic Value at Maturity', 
             fontsize=12, fontweight='bold')

ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()