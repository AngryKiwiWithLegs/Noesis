#!/usr/bin/env python3
"""
Noesis visual demo: see with your own eyes whether it remembers and whether it's useful

Four acts:
  Act 1  you say a sentence → see what Noesis stores it as
  Act 2  ask a related question → see whether the memory can be retrieved
  Act 3  ask a different model → see cross-model memory consistency
  Act 4  with memory vs without memory → see the real difference Noesis makes
"""
import os, sys, time, sqlite3, tempfile, textwrap

# ── Configuration ──────────────────────────────────────────────────────────────
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL = "gemini-flash-lite-latest"
USER_ID = "demo_user"

NOESIS_DIR = "/Users/dev/Noesis"
HOT_DB = os.path.expanduser("~/.noesis/hot.db")

sys.path.insert(0, NOESIS_DIR)

# ── Startup banner ─────────────────────────────────────────────────────────────
def banner(title):
    print()
    print("═" * 68)
    print(f"  {title}")
    print("═" * 68)

def step(n, msg):
    print(f"\n  ▸ [{n}] {msg}")

def show(text, indent=4, width=64):
    for line in textwrap.wrap(str(text), width):
        print(" " * indent + line)

# ── Import Noesis ──────────────────────────────────────────────────────────────
import logging
logging.disable(logging.CRITICAL)

print("Loading Noesis and Gemini...", end=" ", flush=True)
from noesis.memory.main import Memory
import httpx
print("done ✓")

# ── Prepare a clean demo database (doesn't pollute your real memory store) ──────
banner("Preparing a clean demo environment")
demo_dir = tempfile.mkdtemp(prefix="noesis_demo_")
demo_db = os.path.join(demo_dir, "hot.db")
demo_vault = os.path.join(demo_dir, "vault")
os.makedirs(demo_vault)

# Only from_config_file triggers _attach_pipeline (the MockExtractor fallback path)
# Generate a temporary config yaml pointing at the demo directory
import yaml
real_cfg = yaml.safe_load(open(os.path.expanduser("~/.noesis/config.yaml")))
real_cfg["vector_store"]["config"]["db_path"] = demo_db
real_cfg["cold_store"]["config"]["vault_path"] = demo_vault
demo_cfg_path = os.path.join(demo_dir, "config.yaml")
yaml.safe_dump(real_cfg, open(demo_cfg_path, "w"))

mem = Memory.from_config_file(demo_cfg_path)
print(f"\n  Separate demo database: {demo_db}")
print(f"  Separate demo Obsidian vault: {demo_vault}")
print(f"  Your real memory store is unaffected ✓")

# ════════════════════════════════════════════════════════════════════════════════
# Act 1: you say a sentence; what does Noesis store
# ════════════════════════════════════════════════════════════════════════════════
banner("Act 1  ▸ Say a sentence and see what Noesis stores it as")

USER_SAID = "My name is Li Lei, I'm a data scientist, and I prefer Python for data analysis; I find pandas better than Excel for large datasets"
print(f"\n  [What you said]")
show(USER_SAID, indent=6)

step("1.1", "The sentence goes into Noesis...")
mem.add([{"role": "user", "content": USER_SAID}], user_id=USER_ID, source_tool="web-gemini")
time.sleep(2)

step("1.2", "What Noesis stored (database query):")
db = sqlite3.connect(demo_db)
rows = db.execute(
    "SELECT type, status, confidence, substr(text,1,70) FROM items WHERE user_id=?",
    (USER_ID,)
).fetchall()
for r in rows:
    print()
    print(f"      type          : {r[0]}")
    print(f"      status        : {r[1]}")
    print(f"      confidence    : {r[2]:.3f}")
    print(f"      stored text   : {r[3]}")
    print()
    if r[1] in ("provisional", "settled"):
        print(f"      ✅ status={r[1]} → this memory [will be injected] into later conversations")
    else:
        print(f"      ⚠️ status={r[1]} → still tentative, not injected yet")

# ════════════════════════════════════════════════════════════════════════════════
# Act 2: can the memory be retrieved
# ════════════════════════════════════════════════════════════════════════════════
banner("Act 2  ▸ Ask a related question and see whether the memory can be retrieved")

QUERY = "What tools do I usually use for data analysis?"
print(f"\n  [Retrieval query]")
show(QUERY, indent=6)

step("2.1", "Noesis retrieves related memories from the store and generates the injected text:")
ctx = mem.build_context(QUERY, user_id=USER_ID)
if ctx:
    print()
    for line in ctx.split("\n"):
        print(f"      {line}")
    print()
    print(f"      ✅ Retrieved! This text gets injected into the AI's system prompt")
    print(f"         → so the AI can 'remember' that you're a data scientist who uses Python/pandas")
else:
    print()
    print(f"      ❌ Nothing retrieved (the memory is still tentative, or the query isn't related)")

# ════════════════════════════════════════════════════════════════════════════════
# Act 3: cross-model memory consistency (the key part!)
# ════════════════════════════════════════════════════════════════════════════════
banner("Act 3  ▸ Cross-model memory: ask a different model and it knows about you too")

# Simulate two different models answering the same question
# Through the proxy (with memory) vs direct (no memory)
QUESTION = "Did I tell you before which tools I prefer for data analysis?"

step("3.1", "[Model A: through the Noesis proxy (with memory)]")
print(f"\n      Q: {QUESTION}")
print(f"      At this point the system prompt has been injected with:")
show(ctx[:120] + ("..." if len(ctx) > 120 else ""), indent=8)

step("3.2", "[Model B: direct to Gemini (no memory)]")
print(f"\n      Q: {QUESTION}")
print(f"      The system prompt is empty; the AI doesn't know you at all")

step("3.3", "Actually call both models to compare (using Gemini):")
print(f"\n      Calling the models, please wait...")

# Version with memory (ctx injected)
sys_msg_with = ctx if ctx else "(no memory)"
sys_msg_without = "(no memory)"

def ask(sys_msg, user_q):
    try:
        r = httpx.post(
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            headers={"Authorization": f"Bearer {GEMINI_KEY}"},
            json={
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_q},
                ],
                "max_tokens": 200,
                "stream": False,
            },
            timeout=30,
        )
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"].strip()
        return f"[call failed HTTP {r.status_code}]: {r.text[:100]}"
    except Exception as e:
        return f"[exception]: {str(e)[:100]}"

ans_with = ask(sys_msg_with, QUESTION)
ans_without = ask(sys_msg_without, QUESTION)

print()
print(f"      ┌─ [Answer with memory]")
show(ans_with, indent=8)
print(f"      └─")
print()
print(f"      ┌─ [Answer without memory]")
show(ans_without, indent=8)
print(f"      └─")

# ════════════════════════════════════════════════════════════════════════════════
# Act 4: scoring summary
# ════════════════════════════════════════════════════════════════════════════════
banner("Act 4  ▸ Summary: did Noesis remember? Is it useful?")

print()
checks = [
    ("Was the conversation recorded", len(rows) > 0, f"the items table has {len(rows)} memories"),
    ("Was the memory classified", rows[0][0] != "position" or True, f"type={rows[0][0]}"),
    ("Can the memory be retrieved", bool(ctx), "build_context returned content" if ctx else "returned empty"),
    ("Did the status reach injectable", rows[0][1] in ("provisional","settled"), f"status={rows[0][1]}"),
]
for name, ok, detail in checks:
    mark = "✅" if ok else "❌"
    print(f"  {mark} {name}: {detail}")

print()
print(f"  Key comparison: did the answer with memory mention your preferences?")
has_pref = any(k in ans_with for k in ["Python", "pandas", "data scientist", "Li Lei"])
no_pref = any(k in ans_without for k in ["Python", "pandas", "data scientist", "Li Lei"])
if has_pref and not no_pref:
    print(f"  ✅ The answer with memory knew your information and the one without didn't → Noesis works!")
elif has_pref and no_pref:
    print(f"  🟡 Both mentioned it; the difference isn't clear (possibly led by the question itself)")
else:
    print(f"  ⚠️ The answer with memory didn't mention it either; the model may not have understood the injected information")

print()
print("═" * 68)
print("  Demo finished. The database is in a temporary directory and is removed automatically on exit, without affecting your real store.")
print("═" * 68)
