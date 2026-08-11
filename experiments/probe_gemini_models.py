#!/usr/bin/env python3
"""List the models this Gemini key can access, to see whether any model is available."""
import httpx, json

GEMINI_KEY = "YOUR_GEMINI_API_KEY_HERE"

print("=== Models this key can access ===")
r = httpx.get(
    "https://generativelanguage.googleapis.com/v1beta/models",
    headers={"x-goog-api-key": GEMINI_KEY},
    timeout=30,
)
print(f"HTTP {r.status_code}")
if r.status_code == 200:
    models = r.json().get("models", [])
    print(f"{len(models)} models in total")
    for m in models[:15]:
        name = m.get("name","")
        methods = m.get("supportedGenerationMethods", [])
        print(f"  {name:45s} {methods}")
else:
    print(r.text[:500])
