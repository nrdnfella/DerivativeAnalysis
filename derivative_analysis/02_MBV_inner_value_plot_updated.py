"""
European Call Option - Intrinsic Value Visualization
Demonstrates the payoff function of a European call option at maturity.
"""

# Import the Derivative Analysis library
from derivative_analysis.visualization import OptionVisualizer

# Create an option visualizer
visualizer = OptionVisualizer()

# Define option parameters
K = 8000  # Strike price (exercise price)

# Create and display the payoff diagram
fig, ax = visualizer.plot_payoff(
    S_min=7000,
    S_max=9000,
    K=K,
    option_type='call',
    title='European Call Option - Intrinsic Value at Maturity'
)

# Display the plot
fig.show()