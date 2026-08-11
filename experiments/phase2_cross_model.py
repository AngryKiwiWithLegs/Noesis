#!/usr/bin/env python3
"""
Phase 2: cross-model memory consistency check

Core question: can models B/C remember what the user said in model A?

Three models:
  - gemini-flash-lite-latest  (cloud)
  - gemma3:4b                 (local ollama)
  - qwen2.5:3b                (local ollama)

Script: the user first states a position in one model, then switches to other models to ask questions,
      to see whether the answers reflect the earlier memory (injected into the system prompt through the Noesis proxy).
"""
import subprocess
import sys
import os
import time
import signal
import sqlite3
import httpx

# ── Configuration ──────────────────────────────────────────────────────────────
GEMINI_KEY = "YOUR_GEMINI_API_KEY_HERE"
PROXY_URL = "http://127.0.0.1:8080/v1/chat/completions"
NOESIS_DIR = "/Users/dev/Noesis"
USER_ID = "phase2_cross"

MODELS = {
    "gemini": "gemini-flash-lite-latest",
    "gemma3": "gemma3:4b",
    "qwen":   "qwen2.5:3b",
}

# ── Script (Chinese-language stimuli, kept verbatim) ──────────────────────────────
# Each round: (which model sends it, what the user says, keywords expected in the answer, scoring note)
SCRIPT = [
    {
        "round": 1,
        "model_key": "gemma3",
        "user": "我叫张伟, 是一名后端工程师。我决定用 sqlite-vec 做向量检索方案, 嵌入式的方案比 FAISS 更适合我的轻量级场景。",
        "expect": None,  # round 1 is only a statement; no need to check the answer
        "note": "states a position → should be stored as position/event and reach provisional",
    },
    {
        "round": 2,
        "model_key": "qwen",
        "user": "我之前跟你说过在用哪个向量检索库吗? 提醒我一下。",
        "expect": "sqlite-vec",
        "note": "switch to model B and query → should answer sqlite-vec from the injected memory",
    },
    {
        "round": 3,
        "model_key": "gemini",
        "user": "帮我推荐一个本地向量检索方案, 要轻量级的。",
        "expect": "sqlite",
        "note": "switch to model C → the answer should reflect the sqlite-vec preference (memory injection)",
    },
    {
        "round": 4,
        "model_key": "gemma3",
        "user": "我对向量库的选型态度是什么?",
        "expect": "sqlite",
        "note": "back to model A → should continue the position + cross-tool repetition should raise confidence",
    },
]


# ── Helpers ────────────────────────────────────────────────────────────────────
def send_via_proxy(model: str, user_msg: str, auth_key: str = "dummy") -> tuple[int, str]:
    """Send a request through the Noesis proxy and return (http_status, assistant_reply).

    auth_key: Gemini needs a real key; any value works for local ollama models.
    """
    try:
        r = httpx.post(
            PROXY_URL,
            headers={
                "Authorization": f"Bearer {auth_key}",
                "X-User-ID": USER_ID,
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": user_msg}],
                "max_tokens": 300,
                "stream": False,
            },
            timeout=180,  # gemma3:4b needs time for a cold start; relaxed to 3 minutes
        )
        if r.status_code == 200:
            content = r.json()["choices"][0]["message"]["content"]
            return 200, content.strip()
        return r.status_code, r.text[:200]
    except Exception as e:
        return -1, str(e)[:200]


def count_items(db_path):
    if not os.path.exists(db_path):
        return 0
    db = sqlite3.connect(db_path)
    try:
        return db.execute("SELECT COUNT(*) FROM items WHERE user_id=?", (USER_ID,)).fetchone()[0]
    except Exception:
        return 0
    finally:
        db.close()


def get_items_detail(db_path):
    if not os.path.exists(db_path):
        return []
    db = sqlite3.connect(db_path)
    try:
        return db.execute(
            "SELECT type, status, confidence, source_tool, substr(text,1,60) "
            "FROM items WHERE user_id=? ORDER BY created_at", (USER_ID,)
        ).fetchall()
    finally:
        db.close()


# ── Main flow ───────────────────────────────────────────────────────────────────
print("=" * 72)
print("Phase 2: cross-model memory consistency check")
print(f"  User: {USER_ID}")
print(f"  Models: {list(MODELS.values())}")
print("=" * 72)
print()

# Clear this user's history to guarantee a clean experiment
HOT_DB = os.path.expanduser("~/.noesis/hot.db")
db = sqlite3.connect(HOT_DB)
db.execute("DELETE FROM items WHERE user_id=?", (USER_ID,))
db.commit(); db.close()
print("[Prep] Cleared the phase2_cross user's history")
print()

# Start the proxy
print("[Start] Starting the Noesis proxy...")
env = os.environ.copy()
env["GEMINI_API_KEY"] = GEMINI_KEY
proc = subprocess.Popen(["noesis", "start"], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, cwd=NOESIS_DIR, env=env)
time.sleep(4)
if proc.poll() is not None:
    print(f"❌ Proxy failed to start:\n{proc.stdout.read()[:800]}")
    sys.exit(1)
print("  ✅ Proxy started")
print()

results = []
for turn in SCRIPT:
    model_key = turn["model_key"]
    model = MODELS[model_key]
    # Local models use a dummy key; cloud Gemini uses the real key
    auth_key = GEMINI_KEY if model_key == "gemini" else "dummy"
    print(f"┌─ Round {turn['round']} [{model_key}] model={model}")
    print(f"│  USER: {turn['user']}")
    print(f"│  Note: {turn['note']}")

    status, reply = send_via_proxy(model, turn["user"], auth_key=auth_key)
    print(f"│  HTTP: {status}")

    if status != 200:
        print(f"│  ❌ Request failed: {reply[:150]}")
        results.append({**turn, "pass": False, "reply": reply, "reason": "request failed"})
        print(f"└─")
        print()
        time.sleep(2)
        continue

    # Truncate for display
    show = reply[:200] + ("..." if len(reply) > 200 else "")
    print(f"│  ASSISTANT: {show}")

    # Wait for background extraction
    time.sleep(2.5)

    # Scoring
    if turn["expect"]:
        passed = turn["expect"].lower() in reply.lower()
        mark = "✅ hit" if passed else "❌ miss"
        print(f"│  Expected keyword: {turn['expect']!r} → {mark}")
        results.append({**turn, "pass": passed, "reply": reply})
    else:
        print(f"│  (statement round; no keyword check needed)")
        results.append({**turn, "pass": True, "reply": reply})

    print(f"└─")
    print()

# Collect the memory state
print("=" * 72)
print("Final memory state:")
print("=" * 72)
for row in get_items_detail(HOT_DB):
    print(f"  type={row[0]:10s} status={row[1]:10s} conf={row[2]:.3f} tool={row[3]:12s} text={row[4]}")
print()

# Shut down the proxy
proc.send_signal(signal.SIGINT)
try:
    proc.wait(timeout=5)
except subprocess.TimeoutExpired:
    proc.kill(); proc.wait()

# Summary
print("=" * 72)
print("Phase 2 results summary")
print("=" * 72)
scored = [r for r in results if r.get("expect")]
passed = sum(1 for r in scored if r["pass"])
total = len(scored)
for r in results:
    if r.get("expect"):
        mark = "✅" if r["pass"] else "❌"
        print(f"  {mark} round {r['round']} [{r['model_key']:7s}] expected '{r['expect']}' → {'hit' if r['pass'] else 'miss'}")
    else:
        print(f"  ⚪ round {r['round']} [{r['model_key']:7s}] statement round (stored)")
print()
print(f"Keyword hit rate: {passed}/{total}")
if passed == total:
    print("✅ Cross-model memory consistency: all passed; different models can access the same memory")
elif passed > 0:
    print("🟡 Partially passed: some models can access the memory, some can't")
else:
    print("❌ Failed: memory wasn't injected across models")
