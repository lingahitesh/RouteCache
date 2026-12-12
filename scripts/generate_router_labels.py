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
import sys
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
from app.router.labels import unresolved_reason, trainable, ANSWER_STYLE_PROMPT, JUDGE_PROMPT, LABEL_VERSION, merge_results, parse_verdict, resolve_label
from app.errors import ProviderError
from app.utils.paths import get_data_dir
from app.adapters.adapters import ResponseDiskCache

config = load_config()
disk_cache = ResponseDiskCache()

small_adapter = RetryingAdapter(GroqAdapter(config.models["small"], disk_cache))
large_adapter = RetryingAdapter(GroqAdapter(config.models["large"], disk_cache))
# Use the same judge for both orderings so disagreement measures order bias,
# not differences between judge models.
judge_adapter = RetryingAdapter(GeminiAdapter(config.models["judge1"], disk_cache))

# Load training queries (you need to prepare this file)
queries_path = get_data_dir() / "router_training_queries.json"
if not queries_path.exists():
    print("ERROR: Create data/router_training_queries.json first.")
    print("It should be a JSON list of query strings.")
    print('Example: ["How do I reverse a list?", "Explain quantum computing.", ...]')
    exit(1)

with open(queries_path, encoding="utf-8-sig") as f:
    queries = list(dict.fromkeys(q.strip() for q in json.load(f) if q.strip()))      # drop duplicates, keep order

# Labels accumulate across runs: queries already labelled with THIS judge prompt / label rule are not asked again, so you can
# label 100 queries at a time. Rows from an older prompt or rule are dropped (they are not comparable).
output_path = get_data_dir() / "router_labels_v2.json"
previous = []
if output_path.exists():
    with open(output_path, encoding="utf-8") as f:
        previous = merge_results(json.load(f), [])
done = {r["query"] for r in previous}
todo = [q for q in queries if q not in done]
print(f"{len(previous)} labels from earlier runs kept; {len(todo)} of {len(queries)} queries still to label.")
print(f"This calls 4 models per query. Total API calls: ~{len(todo) * 4}")
print(f"Estimated time with rate limiting: ~{len(todo) * 2 / 60:.1f} minutes")



# The judge prompt and the label rule live in app/router/labels.py (JUDGE_PROMPT, resolve_label) so they are tested and versioned.

features_list = []
labels = []
results = []
incomplete = []
unresolved_rows = []      # judged but no usable label: saved to data/router_labels_unresolved.json so you can read and adjudicate them
unresolved_path = get_data_dir() / "router_labels_unresolved.json"

for i, query in enumerate(todo):
    print(f"[{i + 1}/{len(todo)}] {query[:50]}...")

    # Get both answers. A cut-off or empty answer (IncompleteResponseError) must not become a label.
    messages = [{"role": "system", "content": ANSWER_STYLE_PROMPT}, {"role": "user", "content": query}]
    try:
        r_small = small_adapter.call(messages)
        r_large = large_adapter.call(messages)
    except ProviderError as exc:
        print(f"       skipped: {exc}")
        incomplete.append({"query": query, "reason": str(exc)})
        time.sleep(2)
        continue
    
    # Judge order A=small/B=large, then reverse with the same judge.
    judge_msg_1 = [{"role": "user", "content": JUDGE_PROMPT.format(
        question=query, answer_a=r_small.text, answer_b=r_large.text
    )}]
    try:
        j1 = judge_adapter.call(judge_msg_1, temperature=0.0)
    except ProviderError as exc:
        print(f"       judge failed: {exc}")
        incomplete.append({"query": query, "reason": f"judge: {exc}"})
        continue

    judge_msg_2 = [{"role": "user", "content": JUDGE_PROMPT.format(
        question=query, answer_a=r_large.text, answer_b=r_small.text
    )}]
    try:
        j2 = judge_adapter.call(judge_msg_2, temperature=0.0)
    except ProviderError as exc:
        print(f"       judge failed: {exc}")
        incomplete.append({"query": query, "reason": f"judge: {exc}"})
        continue

    raw_v1, raw_v2 = j1.text.strip(), j2.text.strip()
    v1, v2 = parse_verdict(raw_v1), parse_verdict(raw_v2)
    label = resolve_label(v1, v2)
    if label is None:
        reason = unresolved_reason(v1, v2)
        print(f"       unresolved: {reason}")
        unresolved_rows.append({
            "query": query, "reason": reason, "judge_v1": v1, "judge_v2": v2,
            "judge_raw_v1": raw_v1, "judge_raw_v2": raw_v2,
            "small_answer": r_small.text, "large_answer": r_large.text,
            "manual_label": None,    # set to 0 (small is enough) or 1 (large needed) after reading both answers
        })
        time.sleep(2)
        continue

    # Extract features
    risk = extract_risk(query)
    rf = extract_router_features(query, risk)
    features_list.append(rf.to_vector())
    labels.append(label)

    results.append({
        "query": query, "label": label, "label_version": LABEL_VERSION,
        "judge_v1": v1, "judge_v2": v2,
        "judge_raw_v1": raw_v1, "judge_raw_v2": raw_v2,
        "judge_model": config.models["judge1"].name,
        # Full answers, so a label can be audited later (the judge saw all of this text).
        "small_answer": r_small.text, "large_answer": r_large.text,
        "small_chars": len(r_small.text), "large_chars": len(r_large.text),
        "small_tokens_out": r_small.tokens_out, "large_tokens_out": r_large.tokens_out,
    })
    print(f"       label={label} ('large needed' if label else 'small ok')")

    # Rate limit mitigation
    if i < len(queries) - 1:
        time.sleep(2)

# A corrected run replaces legacy labels rather than mixing them with the
# known-biased dataset. Keep the old file separately if it is needed for audit.
existing_results = merge_results(previous, results)

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(existing_results, f, indent=2, ensure_ascii=False)

print(f"Labels saved to {output_path} ({len(existing_results)} accepted labels, {len(results)} new this run)")
print(f"Skipped this run: {len(incomplete)} failed/incomplete calls, {len(unresolved_rows)} unresolved judge results.")
if unresolved_rows:
    labelled = {r["query"] for r in existing_results}
    old = []
    if unresolved_path.exists():
        with open(unresolved_path, encoding="utf-8") as f:
            old = [r for r in json.load(f) if r["query"] not in labelled and r["query"] not in {u["query"] for u in unresolved_rows}]
    with open(unresolved_path, "w", encoding="utf-8") as f:
        json.dump(old + unresolved_rows, f, indent=2, ensure_ascii=False)
    print(f"Unresolved queries (with the judge's raw replies and both answers) saved to {unresolved_path}")
if incomplete:
    print("Incomplete answers mean a model hit its output limit: raise models.<name>.max_tokens or set reasoning_effort: low in config.yaml.")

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

ok, reason = trainable(int(n_small), int(n_large))
if not ok:
    print(f"\n{reason}")
    sys.exit(0)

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

print(f"\n✓ Router trained:")
print(f"  Training accuracy: {metrics['accuracy']:.2%}")
print(f"  Samples: {metrics['n_samples']}")
print(f"  Features: {metrics['n_features']}")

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
    gate_ok = auc >= 0.70 and score_std >= 0.10
else:
    gate_ok = True    # nothing held out to judge by

# Only replace the router file with a model that earned it. A useless model on disk is worse than none:
# it makes /health look fine while every query is routed on noise.
if gate_ok:
    router.save()
    print(f"\n✓ Model saved to: {config.router.model_path}")
else:
    print(f"\n✗ NOT saved: held-out AUROC {auc:.3f} (need >= 0.70) and score std {score_std:.3f} (need >= 0.10).")
    print(f"  {config.router.model_path} was left untouched.")
    print("  Run scripts/router_experiment.py to see whether any input can predict these labels.")