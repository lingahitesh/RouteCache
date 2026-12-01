"""
Generate routing labels by running both small and large models on a
query set and comparing quality with the judge.

This is the most expensive script in the project (API calls to 3 models
per query). Run it ONCE, cache everything (NFR-8), replay for free.

Label logic (Detailed Design Doc Section 4.5, Lesson 7, Section 7):
  - Run small model on query -> answer_small
  - Run large model on query -> answer_large
  - Judge compares both (pairwise, both orderings)
  - If small is "good enough" (tie or win): label = 0 (route to small)
  - If large wins clearly: label = 1 (route to large)

Build Plan: Step 10
Fix 1.3: Proper train/test split, held-out metrics, score variance guard
"""

import json
import time
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix
from config.config import load_config
from app.adapters.adapters import GroqAdapter, GeminiAdapter, RetryingAdapter
from app.router.features import extract_router_features
from app.risk.risk import extract as extract_risk
from app.router.logistic import LogisticRouter
from app.utils.paths import get_data_dir
from app.adapters.adapters import ResponseDiskCache

config = load_config()
disk_cache = ResponseDiskCache()

small_adapter = RetryingAdapter(GroqAdapter(config.models["small"], disk_cache))
large_adapter = RetryingAdapter(GroqAdapter(config.models["large"], disk_cache))
judge1_adapter = RetryingAdapter(GeminiAdapter(config.models["judge1"], disk_cache))
judge2_adapter = RetryingAdapter(GeminiAdapter(config.models["judge2"], disk_cache))

# Load training queries (you need to prepare this file)
queries_path = get_data_dir() / "router_training_queries.json"
if not queries_path.exists():
    print("ERROR: Create data/router_training_queries.json first.")
    print("It should be a JSON list of query strings.")
    print('\''Example: ["How do I reverse a list?", "Explain quantum computing.", ...]'\'')
    exit(1)

with open(queries_path) as f:
    queries = json.load(f)

print(f"Generating labels for {len(queries)} queries...")
print(f"This calls 3 models per query. Total API calls: ~{len(queries) * 3}")
print(f"Estimated time with rate limiting: ~{len(queries) * 2 / 60:.1f} minutes")

# Judge prompt (SRS Appendix C)
JUDGE_PROMPT = """You are comparing two answers to the same question.

QUESTION: {question}
ANSWER A: {answer_a}
ANSWER B: {answer_b}

Which answer is more correct and helpful? Respond with exactly one of:
A, B, TIE.
Do not favour longer answers."""

features_list = []
labels = []
results = []

for i, query in enumerate(queries):
    print(f"[{i + 1}/{len(queries)}] {query[:50]}...")

    # Get both answers
    messages = [{"role": "user", "content": query}]
    r_small = small_adapter.call(messages)
    r_large = large_adapter.call(messages)
    
    # Judge: order A=small, B=large (use judge1)
    judge_msg_1 = [{"role": "user", "content": JUDGE_PROMPT.format(
        question=query, answer_a=r_small.text, answer_b=r_large.text
    )}]
    j1 = judge1_adapter.call(judge_msg_1, temperature=0.0)
    time.sleep(1)
    
    # Judge: order A=large, B=small (use judge2 for second opinion)
    judge_msg_2 = [{"role": "user", "content": JUDGE_PROMPT.format(
        question=query, answer_a=r_large.text, answer_b=r_small.text
    )}]
    j2 = judge2_adapter.call(judge_msg_2, temperature=0.0)
    time.sleep(1)
    
    # Parse verdicts
    v1 = j1.text.strip().upper()
    v2 = j2.text.strip().upper()

    # Determine label
    # v1: A=small, B=large. v2: A=large, B=small
    small_wins = (v1 == "A" and v2 == "B")  # small won in both orderings
    tie = (v1 == "TIE" and v2 == "TIE")
    large_wins = (v1 == "B" and v2 == "A")  # large won in both orderings

    if small_wins or tie:
        label = 0  # small is good enough
    elif large_wins:
        label = 1  # large needed
    else:
        label = 1  # disagreement — default to large (conservative)

    # Extract features
    risk = extract_risk(query)
    rf = extract_router_features(query, risk)
    features_list.append(rf.to_vector())
    labels.append(label)

    results.append({
        "query": query, "label": label,
        "judge_v1": v1, "judge_v2": v2,
        "small_answer": r_small.text[:100], "large_answer": r_large.text[:100],
    })
    print(f"       label={label} ('\''large needed'\'' if label else '\''small ok'\'')")

    # Rate limit mitigation
    if i < len(queries) - 1:
        time.sleep(2)

# Save raw results (append to existing)
output_path = get_data_dir() / "router_labels.json"
existing_results = []

if output_path.exists():
    with open(output_path, "r") as f:
        existing_results = json.load(f)
    print(f"\nLoaded {len(existing_results)} existing labels")

existing_results.extend(results)

with open(output_path, "w") as f:
    json.dump(existing_results, f, indent=2)

print(f"Labels saved to {output_path} ({len(existing_results)} total)")

# Fix 1.3: Extract features from ALL labels (existing + new)
print(f"\nExtracting features from all {len(existing_results)} labels...")
all_features = []
all_labels = []

for result in existing_results:
    risk = extract_risk(result["query"])
    rf = extract_router_features(result["query"], risk)
    all_features.append(rf.to_vector())
    all_labels.append(result["label"])

X = np.array(all_features)
y = np.array(all_labels)

# Class balance check
n_small = np.sum(y == 0)
n_large = np.sum(y == 1)
print(f"\nClass balance:")
print(f"  Small OK: {n_small} ({n_small/len(y):.1%})")
print(f"  Large needed: {n_large} ({n_large/len(y):.1%})")

if len(y) < 30:
    print(f"\n⚠ WARNING: Only {len(y)} samples. Need >=30 for meaningful train/test split.")
    print("Training on all data (no held-out evaluation).")
    X_train, X_test, y_train, y_test = X, None, y, None
else:
    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain/test split: {len(y_train)} train, {len(y_test)} test")

# Train the router
router = LogisticRouter()
metrics = router.train(X_train, y_train)
router.save()

print(f"\n✓ Router trained:")
print(f"  Training accuracy: {metrics['\''accuracy'\'']:.2%}")
print(f"  Samples: {metrics['\''n_samples'\'']}")
print(f"  Features: {metrics['\''n_features'\'']}")

# Held-out evaluation
if X_test is not None:
    # Predict on test set
    test_probs = []
    test_preds = []
    for i in range(len(X_test)):
        # Temporarily rebuild RouterFeatures from vector (hacky but works)
        class TempFeatures:
            def to_vector(self):
                return X_test[i]
        prob = router.predict(TempFeatures())
        test_probs.append(prob)
        test_preds.append(1 if prob >= config.router.threshold else 0)
    
    test_probs = np.array(test_probs)
    test_preds = np.array(test_preds)
    
    # Metrics
    test_acc = np.mean(test_preds == y_test)
    auc = roc_auc_score(y_test, test_probs)
    brier = brier_score_loss(y_test, test_probs)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
    
    print(f"\n✓ Held-out test metrics:")
    print(f"  Accuracy: {test_acc:.2%}")
    print(f"  AUROC: {auc:.3f}")
    print(f"  Brier score: {brier:.3f}")
    print(f"  Confusion matrix:")
    print(f"    TN={tn}, FP={fp}")
    print(f"    FN={fn}, TP={tp}")
    
    # Score variance guard (Fix 1.3)
    score_std = np.std(test_probs)
    print(f"\n  Score std dev: {score_std:.3f}")
    if score_std < 0.10:
        print(f"  ⚠ WARNING: Low score variance ({score_std:.3f} < 0.10)")
        print(f"  Router may not differentiate between queries!")

print(f"\n✓ Model saved to: {config.router.model_path}")