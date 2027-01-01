"""
Check configured token-cost calculations with a small fixed usage example.

These checks do not make provider calls or verify current provider pricing.
"""

from config.config import load_config
from app.cost import compute_cost, compute_cost_for_model, compute_savings_percent

config = load_config()

# Example token usage
tokens_in, tokens_out = 19, 2

cost_small = compute_cost_for_model(tokens_in, tokens_out, "small", config)
cost_large = compute_cost_for_model(tokens_in, tokens_out, "large", config)
savings = compute_savings_percent(cost_small, cost_large)

print(f"Small model cost: ${cost_small:.10f}")
print(f"Large model cost: ${cost_large:.10f}")
print(f"Savings:          {savings * 100:.1f}%" if savings is not None else "Savings unavailable (zero baseline)")

# Sanity: small should be cheaper than large
assert cost_small < cost_large, "Small model should be cheaper!"
# Sanity: savings should be positive
assert savings is not None and savings > 0, "Using the small model should save money!"
# Sanity: costs should be positive and tiny
assert 0 < cost_small < 0.01
assert 0 < cost_large < 0.01
print("\nAll sanity checks PASSED.")
