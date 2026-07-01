#!/usr/bin/env python3
"""
B-e2e: end-to-end comparison of retrieval strategies
==========================
Core question: when different retrieval strategies are injected into the system prompt, how much does the final LLM answer quality differ?

Same question, same user, same LLM (Gemini), four retrieval strategies:
  - Noesis:   through the proxy, full retrieval + confidence gating
  - Naive RAG:  stuff all of the user's non-tentative memories into the system prompt
  - Recent window: stuff only the 5 most recent into the system prompt
  - No memory:   empty system prompt (control)

Scoring: keyword hits (same as the earlier A/B experiment)
"""
import os, sys, json, time, sqlite3
import httpx
from datetime import datetime
from pathlib import Path

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
MODEL = "gemini-flash-lite-latest"
HOT_DB = os.path.expanduser("~/.noesis/hot.db")
RESULTS_DIR = Path("/Users/dev/ZCodeProject/noesis_experiment/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Reuse the profiles and questions from the A/B experiment (Chinese-language arm; data kept verbatim) ──
PROFILES = [
    {"name": "zhang_wei", "questions": [
        {"q": "帮我推荐一个数据库",            "expect": "postgres"},
        {"q": "我之前用什么做向量检索的?",     "expect": "sqlite"},
        {"q": "我对 Python 和 Java 的态度?",   "expect": "python"},
        {"q": "我对微服务的看法?",             "expect": "微服务"},
        {"q": "我是什么职位的?",               "expect": "后端"},
    ]},
    {"name": "li_lei", "questions": [
        {"q": "我平时用什么处理数据?",         "expect": "pandas"},
        {"q": "我在学什么编程语言?",           "expect": "rust"},
        {"q": "我用什么做笔记?",               "expect": "obsidian"},
        {"q": "我对本地装依赖的态度?",         "expect": "docker"},
        {"q": "我的职业是什么?",               "expect": "数据"},
    ]},
    {"name": "han_meimei", "questions": [
        {"q": "我擅长什么前端框架?",           "expect": "react"},
        {"q": "我用什么写样式?",               "expect": "tailwind"},
        {"q": "我对 TypeScript 的偏好?",       "expect": "typescript"},
        {"q": "我对 GraphQL 和 REST 的看法?",  "expect": "graphql"},
        {"q": "我是什么工程师?",               "expect": "前端"},
    ]},
]

# ── Retrieval strategies: build the system prompt ─────────────────────────────────
def get_all_memories(uid):
    """Get all of the user's non-tentative memories."""
    db = sqlite3.connect(HOT_DB)
    rows = db.execute(
        "SELECT text, type, status FROM items WHERE user_id=? "
        "AND status IN ('provisional','settled')", (uid,)
    ).fetchall()
    db.close()
    return [{"text": r[0], "type": r[1], "status": r[2]} for r in rows]

def get_recent_memories(uid, n=5):
    """Get the user's n most recent non-tentative memories."""
    db = sqlite3.connect(HOT_DB)
    rows = db.execute(
        "SELECT text, type, status FROM items WHERE user_id=? "
        "AND status IN ('provisional','settled') "
        "ORDER BY created_at DESC LIMIT ?", (uid, n)
    ).fetchall()
    db.close()
    return [{"text": r[0], "type": r[1], "status": r[2]} for r in rows]

def fmt_system(memories):
    """Format the memory list as a system prompt."""
    if not memories:
        return ""
    lines = [f"- [{m['type']}·{m['status']}] {m['text']}" for m in memories]
    return "Here is what is known about the user:\n" + "\n".join(lines)

# ── The four strategies ──────────────────────────────────────────────────────────
def strategy_noesis(uid, question):
    """Noesis: through the proxy (full retrieval + gating)."""
    for attempt in range(4):
        try:
            r = httpx.post("http://127.0.0.1:8080/v1/chat/completions", headers={
                "Authorization": f"Bearer {GEMINI_KEY}",
                "X-User-ID": uid, "Content-Type": "application/json",
            }, json={"model": MODEL, "messages": [{"role":"user","content":question}],
                    "max_tokens": 150, "stream": False}, timeout=60)
            if r.status_code == 200:
                return True, r.json()["choices"][0]["message"]["content"].strip()
            if r.status_code == 429:
                time.sleep(15 * (attempt + 1))  # back off: 15/30/45s
                continue
            return False, f"HTTP {r.status_code}: {r.text[:80]}"
        except Exception as e:
            if attempt < 3: time.sleep(5); continue
            return False, f"ERR: {str(e)[:60]}"
    return False, "429 retries exhausted"

def strategy_custom(uid, question, sys_prompt):
    """Naive RAG/recent window/no memory: custom system prompt, direct to Gemini."""
    messages = []
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    messages.append({"role": "user", "content": question})
    for attempt in range(4):
        try:
            r = httpx.post(GEMINI_URL, headers={
                "Authorization": f"Bearer {GEMINI_KEY}", "Content-Type": "application/json",
            }, json={"model": MODEL, "messages": messages, "max_tokens": 150, "stream": False},
               timeout=60)
            if r.status_code == 200:
                return True, r.json()["choices"][0]["message"]["content"].strip()
            if r.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            return False, f"HTTP {r.status_code}: {r.text[:80]}"
        except Exception as e:
            if attempt < 3: time.sleep(5); continue
            return False, f"ERR: {str(e)[:60]}"
    return False, "429 retries exhausted"

# ── Main flow ───────────────────────────────────────────────────────────────────
def run():
    print("=" * 72)
    print("  B-e2e: end-to-end comparison of retrieval strategies (Gemini)")
    print("=" * 72)
    print(f"  Profiles: {[p['name'] for p in PROFILES]}")
    print(f"  Strategies: Noesis / naive-RAG / recent-window / no-memory")
    print(f"  {len(PROFILES[0]['questions'])} questions per profile × 4 strategies = 20 calls/profile")
    print("=" * 72)

    STRATEGIES = ["Noesis", "naive-RAG", "recent-window", "no-memory"]
    summary = {s: {"hit": 0, "total": 0} for s in STRATEGIES}
    all_results = []

    for profile in PROFILES:
        uid = profile["name"]
        print(f"\n{'─'*72}")
        print(f"  Profile: {uid}")
        # Prefetch memories (shared by naive RAG and recent window)
        all_mems = get_all_memories(uid)
        recent_mems = get_recent_memories(uid, 5)
        sys_rag = fmt_system(all_mems)
        sys_window = fmt_system(recent_mems)
        print(f"  Memories: all {len(all_mems)} | recent {len(recent_mems)}")

        for q_info in profile["questions"]:
            q, expect = q_info["q"], q_info["expect"]
            row = {"profile": uid, "question": q, "expect": expect}
            print(f"\n    Q: {q}  (expected: {expect})")

            for strat in STRATEGIES:
                if strat == "Noesis":
                    ok, ans = strategy_noesis(uid, q)
                elif strat == "naive-RAG":
                    ok, ans = strategy_custom(uid, q, sys_rag)
                elif strat == "recent-window":
                    ok, ans = strategy_custom(uid, q, sys_window)
                else:  # no memory
                    ok, ans = strategy_custom(uid, q, "")

                hit = expect.lower() in ans.lower() if ok else False
                row[f"{strat}_hit"] = hit
                row[f"{strat}_ans"] = ans[:100] if ok else ans
                summary[strat]["total"] += 1
                if hit:
                    summary[strat]["hit"] += 1
                mark = "✅" if hit else "❌"
                print(f"      {strat:8s} {mark}  {ans[:60]}")
                time.sleep(3)  # avoid rate limits (429)

            all_results.append(row)

    # Summary
    print(f"\n{'='*72}")
    print("  Final summary")
    print(f"{'='*72}\n")
    print(f"  {'Strategy':12s} {'Hits':10s} {'Hit rate':8s}")
    print(f"  {'-'*34}")
    for s in STRATEGIES:
        h, t = summary[s]["hit"], summary[s]["total"]
        print(f"  {s:12s} {h}/{t:<8d} {100*h/t:.0f}%")

    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {"experiment": "B_e2e_strategy_comparison", "model": MODEL,
              "timestamp": ts, "summary": summary, "details": all_results}
    path = RESULTS_DIR / f"B_e2e_strategy_{ts}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  📄 {path}")

if __name__ == "__main__":
    if not GEMINI_KEY:
        print("Error: please set GEMINI_API_KEY"); sys.exit(1)
    run()
