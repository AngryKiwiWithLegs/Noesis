#!/usr/bin/env python3
"""
Phase 1.2: full round-trip test of the Noesis proxy (single Gemini model)

Loop: start the proxy → send a request through the proxy → Gemini responds → check new nodes in hot.db → recall retrieval

Design:
  - start noesis start in a subprocess
  - send requests to localhost:8080 with httpx (model gemini-flash-lite-latest)
  - with a custom test utterance, to make later retrieval checks easy
  - after background extraction finishes, check hot.db and the recall results
  - print all results as a structured report
"""
import subprocess
import sys
import os
import time
import tempfile
import sqlite3
import httpx
import signal

# ── Configuration ──────────────────────────────────────────────────────────────

GEMINI_KEY = "YOUR_GEMINI_API_KEY_HERE"
PROXY_URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "gemini-flash-lite-latest"
USER_ID = "phase1_test"

# Test utterance: contains a clear position and identity information, to make later retrieval checks easy (Chinese-language stimulus, kept verbatim)
TEST_MESSAGES = [
    {"role": "user", "content": "我叫张伟, 是一名后端工程师, 最近在评估 sqlite-vec 做向量检索方案, 觉得嵌入式的方案非常适合我的场景"}
]

# Recall test query
RECALL_QUERY = "向量检索方案"

# ── Helpers ────────────────────────────────────────────────────────────────────

def count_nodes(db_path):
    """Count the nodes in the hot.db items table."""
    if not os.path.exists(db_path):
        return 0
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT COUNT(*) FROM items").fetchone()
        return rows[0] if rows else 0
    except Exception:
        return -1
    finally:
        conn.close()

def get_status(db_path):
    """Try to get the memory status."""
    if not os.path.exists(db_path):
        return None
    try:
        from noesis.memory.main import Memory
        # Query the database directly
        conn = sqlite3.connect(db_path)
        rows = conn.execute("SELECT status, COUNT(*) FROM items GROUP BY status").fetchall()
        conn.close()
        return dict(rows) if rows else {}
    except Exception as e:
        return {"error": str(e)}

# ── Main flow ───────────────────────────────────────────────────────────────────

print("=" * 70)
print("Phase 1.2: full round-trip test of the Noesis proxy")
print(f"  Model: {MODEL}")
print(f"  User: {USER_ID}")
print("=" * 70)
print()

# Step 1: record the node count before starting
HOT_DB = os.path.expanduser("~/.noesis/hot.db")
before_count = count_nodes(HOT_DB)
print(f"[Step 1] hot.db node count before start: {before_count}")
print()

# Step 2: start the Noesis proxy (in the background)
print(f"[Step 2] Starting the Noesis proxy...")
# Use the venv's python to keep the environment consistent
PYTHON = "/Users/dev/Noesis/.venv/bin/python"
NOESIS_DIR = "/Users/dev/Noesis"

env = os.environ.copy()
env["GEMINI_API_KEY"] = GEMINI_KEY
# OPENAI_API_KEY isn't set → the extractor falls back to MockExtractor (this is expected)

proc = subprocess.Popen(
    ["noesis", "start"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    cwd=NOESIS_DIR,
    env=env,
)

# Wait for the proxy to be ready
time.sleep(4)
if proc.poll() is not None:
    out = proc.stdout.read()[:1500]
    print(f"❌ Proxy failed to start (exit {proc.returncode})")
    print(out)
    sys.exit(1)

print("  ✅ Proxy started (PID: %d)" % proc.pid)

# Read the startup log
startup_lines = []
# proc.stdout is blocking; don't wait on it yet
print()

# Step 3: send a request through the proxy
print(f"[Step 3] Sending a request through the proxy (model={MODEL})...")
try:
    r = httpx.post(
        PROXY_URL,
        headers={
            "Authorization": f"Bearer {GEMINI_KEY}",
            "X-User-ID": USER_ID,
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": TEST_MESSAGES,
            "max_tokens": 200,
            "stream": False,
        },
        timeout=60,
    )
    proxy_status = "✅ OK" if r.status_code == 200 else f"❌ HTTP {r.status_code}"
    print(f"  Proxy response: {proxy_status}")
    if r.status_code == 200:
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        print(f"  Gemini answer: {content[:150]}")
    else:
        print(f"  Error: {r.text[:300]}")
except Exception as e:
    print(f"  ❌ Request exception: {e}")
    proxy_status = f"❌ exception: {e}"

print()

# Step 4: wait for background extraction to finish
print("[Step 4] Waiting for the background extraction pipeline (8 seconds)...")
time.sleep(8)

# Step 5: check hot.db node changes
after_count = count_nodes(HOT_DB)
new_nodes = after_count - before_count if before_count >= 0 and after_count >= 0 else "?"
print(f"  Before start: {before_count} → now: {after_count} (new: {new_nodes})")
store_status = "✅ new nodes" if isinstance(new_nodes, int) and new_nodes > 0 else "⚠️ no new nodes"
print(f"  {store_status}")

# Look at the node status distribution
statuses = get_status(HOT_DB)
if statuses:
    print(f"  Status distribution: {statuses}")

print()

# Step 6: retrieve with recall
print(f"[Step 6] Recall test (query='{RECALL_QUERY}', user={USER_ID})...")
try:
    env2 = os.environ.copy()
    env2["GEMINI_API_KEY"] = GEMINI_KEY
    recall_proc = subprocess.run(
        [PYTHON, "-c", f"""
import sys; sys.path.insert(0, '{NOESIS_DIR}')
import os; os.environ['GEMINI_API_KEY'] = '{GEMINI_KEY}'
from noesis.memory.main import Memory
m = Memory.from_config_file(os.path.expanduser('~/.noesis/config.yaml'))
ctx = m.build_context('{RECALL_QUERY}', user_id='{USER_ID}')
if ctx:
    print(ctx)
else:
    print('(empty: no related memories)')
"""],
        capture_output=True, text=True, timeout=30, env=env2,
    )
    recall_output = recall_proc.stdout.strip()
    if recall_output:
        print(f"  ✅ Memories retrieved:")
        for line in recall_output.split('\n'):
            print(f"    {line}")
    else:
        print(f"  ⚠️ Recall returned empty (the nodes may still be tentative)")
        if recall_proc.stderr:
            err = recall_proc.stderr.strip().split('\n')[-1]
            if 'WARNING' not in err and 'MockExtractor' not in err:
                print(f"    stderr: {err[:120]}")
except Exception as e:
    print(f"  ❌ Recall exception: {e}")

print()

# Step 7: clean up by shutting down the proxy
print("[Step 7] Shutting down the proxy...")
proc.send_signal(signal.SIGINT)
try:
    proc.wait(timeout=5)
    print("  ✅ Proxy shut down")
except subprocess.TimeoutExpired:
    proc.kill()
    proc.wait()
    print("  ⚠️ Proxy was force-terminated")

print()
print("=" * 70)
print("Phase 1.2 complete")
print("=" * 70)
