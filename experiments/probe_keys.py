#!/usr/bin/env python3
"""
Phase 1.1: direct probe: confirm that each of the 3 API keys is valid and the network works.
Bypasses the Noesis proxy and calls each provider's API directly. Sends only one of the cheapest requests.
"""
import sys
import os

# Keys only live in this process's memory and are never written to any file
OPENAI_KEY    = "YOUR_OPENAI_API_KEY_HERE"
GEMINI_KEY    = "YOUR_GEMINI_API_KEY_HERE"
DEEPSEEK_KEY  = "YOUR_DEEPSEEK_API_KEY_HERE"

import httpx

results = {}

def probe_openai():
    """OpenAI: direct, sends a 1-token request."""
    try:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_KEY}"},
            json={"model": "gpt-4o-mini", "messages": [{"role":"user","content":"hi"}], "max_tokens": 5},
            timeout=30,
        )
        if r.status_code == 200:
            return "✅ OK", f"{r.json()['choices'][0]['message']['content'][:30]!r}"
        return "❌ failed", f"HTTP {r.status_code}: {r.text[:150]}"
    except Exception as e:
        return "❌ exception", str(e)[:150]

def probe_gemini():
    """Gemini: through the OpenAI-compatible endpoint (the one Noesis uses)."""
    try:
        r = httpx.post(
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            headers={"Authorization": f"Bearer {GEMINI_KEY}"},
            json={"model": "gemini-2.0-flash", "messages": [{"role":"user","content":"hi"}], "max_tokens": 5},
            timeout=30,
        )
        if r.status_code == 200:
            return "✅ OK", f"{r.json()['choices'][0]['message']['content'][:30]!r}"
        return "❌ failed", f"HTTP {r.status_code}: {r.text[:150]}"
    except Exception as e:
        return "❌ exception", str(e)[:150]

def probe_deepseek():
    """DeepSeek: direct to the official API."""
    try:
        r = httpx.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {DEEPSEEK_KEY}"},
            json={"model": "deepseek-chat", "messages": [{"role":"user","content":"hi"}], "max_tokens": 5},
            timeout=30,
        )
        if r.status_code == 200:
            return "✅ OK", f"{r.json()['choices'][0]['message']['content'][:30]!r}"
        return "❌ failed", f"HTTP {r.status_code}: {r.text[:150]}"
    except Exception as e:
        return "❌ exception", str(e)[:150]

print("=" * 60)
print("Phase 1.1: direct API key probe (bypassing Noesis)")
print("=" * 60)
print()
for name, fn in [("OpenAI (gpt-4o-mini)", probe_openai),
                 ("Gemini (gemini-2.0-flash)", probe_gemini),
                 ("DeepSeek (deepseek-chat)", probe_deepseek)]:
    status, detail = fn()
    print(f"{name:30s} {status}")
    print(f"    └─ {detail}")
    print()

print("=" * 60)
