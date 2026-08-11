#!/usr/bin/env python3
"""
Phase 1.1: direct Gemini probe (new key).
"""
import httpx

GEMINI_KEY = "YOUR_GEMINI_API_KEY_HERE"

print("=" * 60)
print("Phase 1.1: direct probe with the new Gemini key")
print("=" * 60)
print()

# Test two endpoints: the OpenAI-compatible endpoint (what Noesis uses) + the native endpoint
print("--- Test A: OpenAI-compatible endpoint (generativelanguage.../v1beta/openai) ---")
try:
    r = httpx.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        headers={"Authorization": f"Bearer {GEMINI_KEY}"},
        json={"model": "gemini-2.0-flash",
              "messages": [{"role":"user","content":"Answer in one word: hello"}],
              "max_tokens": 20},
        timeout=30,
    )
    print(f"HTTP {r.status_code}")
    if r.status_code == 200:
        content = r.json()["choices"][0]["message"]["content"]
        print(f"✅ OK | answer: {content!r}")
    else:
        print(f"❌ | {r.text[:300]}")
except Exception as e:
    print(f"❌ Exception: {e}")

print()
print("--- Test B: native Gemini endpoint (with x-goog-api-key) ---")
try:
    r = httpx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
        headers={"x-goog-api-key": GEMINI_KEY},
        json={"contents":[{"parts":[{"text":"Answer in one word: hello"}]}],
              "generationConfig":{"maxOutputTokens":20}},
        timeout=30,
    )
    print(f"HTTP {r.status_code}")
    if r.status_code == 200:
        content = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        print(f"✅ OK | answer: {content!r}")
    else:
        print(f"❌ | {r.text[:300]}")
except Exception as e:
    print(f"❌ Exception: {e}")

print()
print("=" * 60)
