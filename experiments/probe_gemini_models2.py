#!/usr/bin/env python3
"""Test several Gemini models to find out which still has quota."""
import httpx

GEMINI_KEY = "YOUR_GEMINI_API_KEY_HERE"

candidates = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
    "gemini-flash-lite-latest",
    "gemma-4-26b-a4b-it",
]

print("=== Probing quota model by model ===\n")
for model in candidates:
    try:
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": GEMINI_KEY},
            json={"contents":[{"parts":[{"text":"Answer in one word: hello"}]}],
                  "generationConfig":{"maxOutputTokens":20}},
            timeout=30,
        )
        if r.status_code == 200:
            content = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            print(f"✅ {model:30s} HTTP 200 | answer: {content!r}")
        else:
            err = r.json().get("error",{})
            # Extract the limit information
            msg = err.get("message","")[:80]
            print(f"❌ {model:30s} HTTP {r.status_code} | {msg}")
    except Exception as e:
        print(f"⚠️  {model:30s} exception: {str(e)[:60]}")
