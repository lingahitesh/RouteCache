"""
Validate router model on a fixed probe set.

This script tests the router on diverse queries to ensure it produces
varied scores. If all scores are similar (std dev < 0.10), the router
is likely broken.

Usage:
    python scripts/validate_router.py
"""

import numpy as np
from app.router import create_router
from app.router.features import extract_router_features
from app.risk.risk import extract as extract_risk

# Fixed probe queries (easy to hard)
PROBE_QUERIES = [
    "hi",
    "What is 2+2?",
    "What is the capital of France?",
    "How do I reverse a list in Python?",
    "Explain the difference between TCP and UDP.",
    "What is a binary search tree?",
    "How does garbage collection work in Python?",
    "Explain the transformer architecture in detail.",
    "Design a distributed caching system with consistency guarantees.",
    "Implement a lock-free concurrent hash table in C++.",
]

def validate():
    """Run validation checks on the router model."""
    router = create_router()
    router.load()
    
    print("Router Validation")
    print("=" * 60)
    print(f"Testing on {len(PROBE_QUERIES)} probe queries:\n")
    
    scores = []
    for query in PROBE_QUERIES:
        risk = extract_risk(query)
        features = extract_router_features(query, risk)
        score = router.predict(features)
        scores.append(score)
        print(f"  {score:.3f}  |  {query[:50]}")
    
    scores = np.array(scores)
    
    print(f"\n" + "=" * 60)
    print(f"Statistics:")
    print(f"  Min:     {scores.min():.3f}")
    print(f"  Max:     {scores.max():.3f}")
    print(f"  Mean:    {scores.mean():.3f}")
    print(f"  Std dev: {scores.std():.3f}")
    print(f"  Range:   {scores.max() - scores.min():.3f}")
    
    # Guard test (Fix 1.3)
    if scores.std() < 0.10:
        print(f"\n✗ FAIL: Score variance too low ({scores.std():.3f} < 0.10)")
        print(f"  Router is not differentiating between queries.")
        print(f"  Retrain with more diverse labels.")
        return False
    else:
        print(f"\n✓ PASS: Score variance is adequate ({scores.std():.3f} >= 0.10)")
        return True

if __name__ == "__main__":
    import sys
    success = validate()
    sys.exit(0 if success else 1)