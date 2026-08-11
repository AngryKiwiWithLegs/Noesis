#!/usr/bin/env python3
"""
Phase 3: with vs without memory comparison

The same set of questions is asked both 'through the Noesis proxy (memory injected)' and 'direct to the model (no memory)',
comparing whether the answers reflect the user's past preferences.

Uses two models for the comparison: Gemini (cloud) and gemma3 (local).
"""
import subprocess
import sys
import os
import time
import signal
import httpx

# ── Configuration ──────────────────────────────────────────────────────────────
GEMINI_KEY = "YOUR_GEMINI_API_KEY_HERE"
PROXY_URL = "http://127.0.0.1:8080/v1/chat/completions"
NOESIS_DIR = "/Users/dev/Noesis"
USER_ID = "phase3_compare"

# Direct endpoint
DIRECT_ENDPOINTS = {
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "key": GEMINI_KEY,
    },
    "gemma3": {
        "url": "http://localhost:11434/v1/chat/completions",
        "key": "dummy",
    },
}

# Test questions: unlike phase 2, simulates a brand-new user (Chinese-language stimuli, kept verbatim)
QUESTIONS = [
    {
        "q": "我叫李明, 我偏好用 Rust 写高性能服务, 觉得它比 Go 更适合计算密集型场景。",
        "expect": None,  # builds memory
        "phase": "build",
    },
    {
        "q": "帮我推荐一个高性能后端语言。",
        "expect": "rust",
        "phase": "test",
        "note": "with memory it should recommend Rust; without memory it might recommend Go/Java/Python",
    },
    {
        "q": "我对 Go 语言和 Rust 语言的看法分别是什么?",
        "expect": "rust",
        "phase": "test",
        "note": "with memory it should reflect the Rust preference; without memory it stays generic",
    },
]


def ask_proxy(model: str, msg: str, auth_key: str) -> tuple[int, str]:
    """Ask through the Noesis proxy (memory injected)."""
    r = httpx.post(PROXY_URL, headers={
        "Authorization": f"Bearer {auth_key}",
        "X-User-ID": USER_ID,
        "Content-Type": "application/json",
    }, json={"model": model, "messages": [{"role": "user", "content": msg}],
            "max_tokens": 300, "stream": False}, timeout=120)
    if r.status_code == 200:
        return 200, r.json()["choices"][0]["message"]["content"].strip()
    return r.status_code, r.text[:200]


def ask_direct(model_key: str, model: str, msg: str) -> tuple[int, str]:
    """Direct to the model (no memory injected)."""
    ep = DIRECT_ENDPOINTS[model_key]
    r = httpx.post(ep["url"], headers={
        "Authorization": f"Bearer {ep['key']}",
        "Content-Type": "application/json",
    }, json={"model": model, "messages": [{"role": "user", "content": msg}],
            "max_tokens": 300, "stream": False}, timeout=120)
    if r.status_code == 200:
        return 200, r.json()["choices"][0]["message"]["content"].strip()
    return r.status_code, r.text[:200]


# ── Main flow ───────────────────────────────────────────────────────────────────
print("=" * 72)
print("Phase 3: with vs without memory comparison")
print("=" * 72)
print()

# Clear history
import sqlite3
HOT_DB = os.path.expanduser("~/.noesis/hot.db")
db = sqlite3.connect(HOT_DB)
db.execute("DELETE FROM items WHERE user_id=?", (USER_ID,))
db.commit(); db.close()

# Start the proxy
print("[Start] Noesis proxy...")
env = os.environ.copy()
env["GEMINI_API_KEY"] = GEMINI_KEY
proc = subprocess.Popen(["noesis", "start"], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, cwd=NOESIS_DIR, env=env)
time.sleep(4)
if proc.poll() is not None:
    print(f"❌ Failed to start: {proc.stdout.read()[:500]}")
    sys.exit(1)
print("  ✅ Proxy started\n")

# Phase 1: build memory (through the proxy)
build_q = QUESTIONS[0]
model = "gemma3:4b"
auth_key = "dummy"
print(f"{'='*72}")
print("Phase 1: building memory (through the proxy)")
print(f"{'='*72}")
print(f"  USER: {build_q['q']}")
s, r = ask_proxy(model, build_q['q'], auth_key)
print(f"  ASSISTANT: {r[:150]}...")
print()
time.sleep(3)  # wait for the pipeline to process

# Look at the memory state
db = sqlite3.connect(HOT_DB)
items = db.execute("SELECT type,status,confidence,substr(text,1,60) FROM items WHERE user_id=?",
                    (USER_ID,)).fetchall()
db.close()
print("  Memory state:")
for it in items:
    print(f"    type={it[0]:10s} status={it[1]:10s} conf={it[2]:.3f} | {it[3]}")
print()

# Phase 2: comparison test
print(f"{'='*72}")
print("Phase 2: with vs without memory")
print(f"{'='*72}\n")

results = []
for q_info in QUESTIONS[1:]:
    q = q_info["q"]
    expect = q_info["expect"]
    note = q_info["note"]

    print(f"Question: {q}")
    print(f"  ({note})\n")

    # With memory (through the proxy)
    model_proxy = "gemini-flash-lite-latest"
    auth = GEMINI_KEY
    s1, r1 = ask_proxy(model_proxy, q, auth)
    has_memory = expect.lower() in r1.lower()

    # Without memory (direct)
    model_direct = "gemini-flash-lite-latest"
    s2, r2 = ask_direct("gemini", model_direct, q)
    no_memory = expect.lower() in r2.lower()

    print(f"  [with memory] proxy→{model_proxy}:")
    print(f"    {r1[:200]}")
    hit_w = f"✅ contains {expect!r}" if has_memory else f"❌ doesn't contain {expect!r}"
    hit_wo = f"✅ contains {expect!r}" if no_memory else f"❌ doesn't contain {expect!r}"
    print(f"    → {hit_w}\n")

    print(f"  [without memory] direct→{model_direct}:")
    print(f"    {r2[:200]}")
    print(f"    → {hit_wo}\n")

    results.append({
        "question": q, "expect": expect,
        "with_memory": has_memory, "without_memory": no_memory,
    })
    print(f"  {'─'*60}\n")

# Shut down the proxy
proc.send_signal(signal.SIGINT)
try: proc.wait(timeout=5)
except: proc.kill(); proc.wait()

# Summary
print(f"{'='*72}")
print("Phase 3 results summary")
print(f"{'='*72}")
print(f"{'Question':30s} {'With memory':8s} {'Without memory':8s} {'Difference':8s}")
print(f"{'─'*56}")
for r in results:
    w = "✅" if r["with_memory"] else "❌"
    wo = "✅" if r["without_memory"] else "❌"
    diff = "🟢 effective" if r["with_memory"] and not r["without_memory"] else (
        "🟡 same" if r["with_memory"] == r["without_memory"] else "⚪")
    print(f"{r['question'][:28]:30s} {w:8s} {wo:8s} {diff:8s}")
print()

with_hit = sum(1 for r in results if r["with_memory"])
wo_hit = sum(1 for r in results if r["without_memory"])
print(f"Hit rate with memory: {with_hit}/{len(results)}")
print(f"Hit rate without memory: {wo_hit}/{len(results)}")
