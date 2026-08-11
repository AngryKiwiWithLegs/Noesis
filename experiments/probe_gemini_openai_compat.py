#!/usr/bin/env python3
"""
Phase 1.1c: confirm that gemini-flash-lite-latest works through the OpenAI-compatible endpoint (the one Noesis actually uses).
"""
import httpx

GEMINI_KEY = "YOUR_GEMINI_API_KEY_HERE"

print("=== Testing gemini-flash-lite-latest through the OpenAI-compatible endpoint ===\n")

# This is exactly the endpoint and model the Noesis proxy forwards to
r = httpx.post(
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    headers={"Authorization": f"Bearer {GEMINI_KEY}"},
    json={
        "model": "gemini-flash-lite-latest",
        "messages": [{"role":"user","content":"Answer in one word: hello"}],
        "max_tokens": 20,
    },
    timeout=30,
)
print(f"HTTP {r.status_code}")
if r.status_code == 200:
    data = r.json()
    content = data["choices"][0]["message"]["content"]
    print(f"✅ OK | answer: {content!r}")
    print(f"   Model: {data.get('model','?')}")
else:
    print(f"❌ | {r.text[:300]}")
