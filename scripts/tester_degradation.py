# scripts/test_degradation.py
"""
Step 12 definition of done:
  Test graceful degradation by deliberately breaking components.
"""

import httpx

client = httpx.Client(base_url="http://localhost:8000", timeout=60.0)

# Normal request — should work
print("1. Normal request (baseline)...")
resp = client.post("/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "What is 2 + 2?"}],
})
assert resp.status_code == 200
print(f"   Status: {resp.status_code} — OK")

# Request with cache bypassed — tests model-call path
print("\n2. Cache bypassed (force model call)...")
resp = client.post("/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "What is 2 + 2?"}],
    "x_routecache": {"bypass_cache": True},
})
assert resp.status_code == 200
print(f"   Status: {resp.status_code} — OK")

# Request with forced small model
print("\n3. Force small model...")
resp = client.post("/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "What is 2 + 2?"}],
    "x_routecache": {"force_model": "small"},
})
assert resp.status_code == 200
data = resp.json()
print(f"   Status: {resp.status_code} — OK")
print(f"   Route:  {data['x_routecache'].get('route')}")

# Invalid request — should return 400
print("\n4. Empty messages (expect 400)...")
resp = client.post("/v1/chat/completions", json={
    "messages": [],
})
assert resp.status_code == 400
print(f"   Status: {resp.status_code} — Correctly rejected")

# Invalid force_model — should return 400
print("\n5. Invalid force_model (expect 400)...")
resp = client.post("/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "Hello"}],
    "x_routecache": {"force_model": "nonexistent"},
})
assert resp.status_code == 400
print(f"   Status: {resp.status_code} — Correctly rejected")

print("\n" + "=" * 50)
print("To test verifier/router failure, temporarily rename or corrupt")
print("the verifier/router model files and send a request.")
print("The system should fall back to LARGE model, not crash.")
print("Check logs/requests.jsonl for fallback=true entries.")