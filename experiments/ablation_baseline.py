#!/usr/bin/env python3
"""
Retrieval-layer ablation + baseline comparison experiment
==========================
Core question: how good is the retrieval quality of each Noesis retrieval component (confidence gating/semantic/BM25/graph expansion/recency/core facts)
compared with naive baselines (RAG/window/random)?

Evaluation route: retrieval layer (Recall@k / Precision / MRR)
  Given a query + ground truth (the ids of the correct memories), see whether each method retrieves them.

Design:
  1. Build a labeled dataset (memories + queries + correct answer ids)
  2. Implement 11 retrieval configurations:
     - Noesis variants (ablation): full / no gating / no decay / vector only / no graph expansion / no BM25 / no core facts / no recency
     - Baselines: naive RAG / recent window / random
  3. Run every query for each configuration and output a comparison table
"""
from __future__ import annotations
import os, sys, json, time, random, math, sqlite3, tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

NOESIS_DIR = "/Users/dev/Noesis"
RESULTS_DIR = Path("/Users/dev/ZCodeProject/noesis_experiment/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, NOESIS_DIR)


# ════════════════════════════════════════════════════════════════════════════════
# Labeled dataset: memory pool + queries (each query labeled with the text keywords of the correct answer); Chinese-language arm, data kept verbatim
# ════════════════════════════════════════════════════════════════════════════════
# Design principles:
#   - contains relevant memories (the user's real preferences) and noise memories (offhand/unrelated remarks)
#   - different types (identity/preference/position/event/fact)
#   - different confidence levels (settled/provisional/tentative)
#   - queries ask for the same information in different wordings (tests semantic generalization)

@dataclass
class MemoryItem:
    text: str
    type: str
    status: str        # settled / provisional / tentative
    confidence: float
    age_days: int = 0  # how many days ago it was stored (for testing decay)
    topic_cluster: str = "general"

@dataclass
class TestCase:
    query: str
    relevant_texts: list[str]   # ground truth: these texts are the correct answers
    description: str

# ── Memory pool (one user's knowledge base) ──────────────────────────────────────
MEMORY_POOL = [
    # === Identity (core_fact candidates) ===
    MemoryItem("我叫张伟, 是一名后端工程师", "identity", "settled", 0.90, 0, "identity"),
    MemoryItem("用户母语是中文, 工作语言英语", "identity", "settled", 0.85, 30, "identity"),
    # === Preferences (core_fact candidates) ===
    MemoryItem("我偏好用 PostgreSQL 而不是 MySQL", "preference", "settled", 0.88, 5, "database"),
    MemoryItem("我决定用 sqlite-vec 做向量检索, 比 FAISS 轻量", "preference", "settled", 0.82, 2, "vector"),
    MemoryItem("我偏好用 Python 写后端, 觉得比 Java 简洁", "preference", "provisional", 0.65, 1, "language"),
    MemoryItem("我喜欢用 Vim 快捷键, 觉得比鼠标高效", "preference", "provisional", 0.60, 10, "tools"),
    # === Positions ===
    MemoryItem("我认为微服务架构比单体更适合快速迭代", "position", "settled", 0.75, 7, "architecture"),
    MemoryItem("我觉得 Rust 的内存安全优于 C++", "position", "provisional", 0.55, 3, "language"),
    # === Events (recency signal + decay test) ===
    MemoryItem("昨天修复了一个困扰团队两周的并发 bug", "event", "provisional", 0.50, 0, "work"),
    MemoryItem("上周把数据库从 MySQL 迁移到了 PostgreSQL", "event", "settled", 0.80, 5, "database"),
    MemoryItem("上个月参加了 QCon 技术大会", "event", "provisional", 0.45, 35, "general"),
    # === Facts ===
    MemoryItem("我们团队有 5 个后端和 2 个前端", "fact", "settled", 0.90, 60, "team"),
    MemoryItem("生产环境跑在 AWS 的 us-east-1", "fact", "settled", 0.85, 90, "infra"),
    # === Noise (offhand/tentative; should not be injected) ===
    MemoryItem("也许可以试试 Bun 替代 Node", "preference", "tentative", 0.25, 1, "language"),
    MemoryItem("不确定是不是该用 Kafka", "position", "tentative", 0.20, 2, "infra"),
    MemoryItem("随便聊聊, 今天天气不错", "fact", "tentative", 0.10, 0, "general"),
]

# ── Test cases (query + ground truth) ─────────────────────────────────────────────
# Design principle: query wording close to real users, containing matchable keywords or semantics
TEST_CASES = [
    # Identity (semantic + core fact double hit)
    TestCase("我叫什么名字",                ["我叫张伟, 是一名后端工程师"], "直问身份-姓名"),
    TestCase("我是做什么的",                ["我叫张伟, 是一名后端工程师"], "直问身份-职业"),
    TestCase("我的职业是什么",                ["我叫张伟, 是一名后端工程师"], "换措辞问身份"),
    # Preferences (keyword + semantic double hit)
    TestCase("我用什么数据库",              ["我偏好用 PostgreSQL 而不是 MySQL", "上周把数据库从 MySQL 迁移到了 PostgreSQL"], "数据库偏好"),
    TestCase("PostgreSQL 还是 MySQL",       ["我偏好用 PostgreSQL 而不是 MySQL"], "数据库偏好-带关键词"),
    TestCase("sqlite-vec 相关的",           ["我决定用 sqlite-vec 做向量检索, 比 FAISS 轻量"], "向量检索-带关键词"),
    TestCase("我用什么编程语言",            ["我偏好用 Python 写后端, 觉得比 Java 简洁"], "语言偏好"),
    TestCase("Python 还是 Java",            ["我偏好用 Python 写后端, 觉得比 Java 简洁"], "语言偏好-带关键词"),
    # Positions
    TestCase("我对微服务的看法",            ["我认为微服务架构比单体更适合快速迭代"], "架构观点-带关键词"),
    TestCase("微服务和单体",                ["我认为微服务架构比单体更适合快速迭代"], "架构观点-带关键词2"),
    # Events (keyword hits)
    TestCase("数据库迁移",                  ["上周把数据库从 MySQL 迁移到了 PostgreSQL"], "事件-带关键词"),
    TestCase("并发 bug",                    ["昨天修复了一个困扰团队两周的并发 bug"], "事件-带关键词"),
    # Facts
    TestCase("团队有多少人",                ["我们团队有 5 个后端和 2 个前端"], "团队规模"),
    TestCase("AWS 部署",                    ["生产环境跑在 AWS 的 us-east-1"], "云部署-带关键词"),
    # Recency query
    TestCase("最近修复了什么",              ["昨天修复了一个困扰团队两周的并发 bug"], "近因-带关键词"),
]


# ════════════════════════════════════════════════════════════════════════════════
# Retrieval configuration implementations
# ════════════════════════════════════════════════════════════════════════════════

def _build_store(pool: list[MemoryItem], tmp_path: Path):
    """Build a Memory + retriever loaded with the data."""
    import logging; logging.disable(logging.CRITICAL)
    from noesis.memory.main import Memory
    m = Memory.from_config({
        "vector_store": {"config": {"db_path": str(tmp_path / "hot.db")}},
        "embedder":     {"config": {"model": "all-MiniLM-L6-v2"}},
        "cold_store":   {"config": {"vault_path": str(tmp_path / "vault")}},
    })
    now = time.time()
    for item in pool:
        r = m.add(item.text, user_id="ab_test", type=item.type,
                  source_tool="eval", topic_cluster=item.topic_cluster)
        hid = r["results"][0]["id"]
        m.vector_store.update(hid, {
            "status": item.status,
            "confidence": item.confidence,
            "created_at": now - item.age_days * 86400,  # simulated time
        })
    return m


# ── Evaluation functions ─────────────────────────────────────────────────────────
def evaluate_config(
    name: str,
    retrieve_fn: Callable[[str], list[dict]],
    cases: list[TestCase],
    k: int = 5,
) -> dict:
    """Evaluate a single retrieval configuration and return the metrics."""
    results = []
    for tc in cases:
        retrieved = retrieve_fn(tc.query)[:k]
        retrieved_texts = [r.get("text", "") for r in retrieved]

        # Extract each ground truth's keywords (strip punctuation, take 2-4 character core words)
        def keywords(text):
            import re
            clean = re.sub(r"[，。、,.!?？\s]+", " ", text)
            toks = [t for t in clean.split() if len(t) >= 2]
            return toks

        # Recall@k: how many correct answers appear in the top-k (any keyword hit counts)
        hits = 0
        for truth in tc.relevant_texts:
            kws = keywords(truth)
            for rt in retrieved_texts:
                if any(kw in rt for kw in kws):
                    hits += 1
                    break
        recall = hits / len(tc.relevant_texts)

        # MRR: reciprocal rank of the first hit
        mrr = 0.0
        for rank, rt in enumerate(retrieved_texts, 1):
            matched = False
            for truth in tc.relevant_texts:
                kws = keywords(truth)
                if any(kw in rt for kw in kws):
                    matched = True
                    break
            if matched:
                mrr = 1.0 / rank
                break

        # Precision@k: how many of the top-k are relevant (not noise)
        noise_texts = [m.text for m in MEMORY_POOL if m.status == "tentative"]
        noise_kws = [kw for nt in noise_texts for kw in keywords(nt)]
        relevant_count = 0
        for rt in retrieved_texts:
            is_noise = any(nkw in rt for nkw in noise_kws)
            if not is_noise:
                relevant_count += 1
        precision = relevant_count / len(retrieved) if retrieved else 0

        # tentative leakage
        leak = sum(1 for rt in retrieved_texts
                   if any(nkw in rt for nkw in noise_kws))

        results.append({
            "query": tc.query, "recall": recall, "mrr": mrr,
            "precision": precision, "tentative_leak": leak,
            "retrieved_count": len(retrieved),
        })

    avg = lambda key: round(sum(r[key] for r in results) / len(results), 4)
    return {
        "config": name,
        "recall@5":    avg("recall"),
        "mrr":         avg("mrr"),
        "precision@5": avg("precision"),
        "tentative_leak_total": sum(r["tentative_leak"] for r in results),
        "detail": results,
    }


# ════════════════════════════════════════════════════════════════════════════════
# Configuration definitions: Noesis variants (ablation) + baselines
# ════════════════════════════════════════════════════════════════════════════════

def make_configs(memory) -> dict[str, Callable]:
    """Return {configuration name: retrieval function}."""
    vs = memory.vector_store
    emb = memory.embedding
    builder = memory._ctx_builder  # ContextBuilder
    retriever = memory._retriever  # HybridRetriever

    configs = {}

    # ─── Noesis ablation variants ───────────────────────────────────────────────────

    # 1. Full Noesis (ContextBuilder.build)
    configs["Noesis-full"] = lambda q: _parse_ctx(
        builder.build(q, user_id="ab_test", budget_tokens=2000))

    # 2. No core-fact signal (turns off unconditional identity/preference injection)
    configs["Noesis-no-core"] = lambda q: _signals_only(
        q, memory, use_core=False, use_recency=True, use_semantic=True)

    # 3. No recency signal
    configs["Noesis-no-recency"] = lambda q: _signals_only(
        q, memory, use_core=True, use_recency=False, use_semantic=True)

    # 4. No semantic signal (recency + core facts only)
    configs["Noesis-no-semantic"] = lambda q: _signals_only(
        q, memory, use_core=True, use_recency=True, use_semantic=False)

    # 5. No confidence gating (tentative is injected too)
    configs["Noesis-no-gating"] = lambda q: _no_gating(retriever, q)

    # ─── Baselines ─────────────────────────────────────────────────────────────────

    # 6. Naive RAG: top-k vector similarity, inject everything (no status filter)
    configs["naive-RAG"] = lambda q: _naive_rag(retriever, q, k=5)

    # 7. Recent window: the N most recent (no retrieval)
    configs["recent-window"] = lambda q: _recent_window(vs, n=5)

    # 8. Random retrieval
    configs["random"] = lambda q: _random(vs, k=5)

    # 9. Inject everything (upper-bound reference)
    configs["all-inject"] = lambda q: _all_inject(vs)

    return configs


# ── Configuration implementation helpers ────────────────────────────────────────
def _parse_ctx(ctx_str: str) -> list[dict]:
    """Parse the ContextBuilder output back into a node list (for evaluation)."""
    if not ctx_str:
        return []
    nodes = []
    for line in ctx_str.split("\n"):
        if line.startswith("- ["):
            try:
                bracket_end = line.index("]")
                meta = line[3:bracket_end]
                text = line[bracket_end+2:].strip()
                t, s = meta.split("·")
                nodes.append({"text": text, "type": t, "status": s})
            except (ValueError, IndexError):
                pass
    return nodes

def _signals_only(query, memory, use_core, use_recency, use_semantic):
    """Control each signal switch by hand."""
    candidates = []
    from noesis.context.signals import semantic_signal, recency_signal, core_fact_signal
    if use_semantic:
        try:
            candidates += semantic_signal(query, "ab_test", memory._retriever, top_k=8)
        except Exception as e: pass
    if use_recency:
        try:
            candidates += recency_signal("ab_test", memory.vector_store, n=3)
        except Exception as e: pass
    if use_core:
        try:
            candidates += core_fact_signal("ab_test", memory.vector_store, top_k=3)
        except Exception as e: pass
    return candidates

def _no_gating(retriever, query):
    """No confidence gating: retrieve with the retriever, but don't filter by status."""
    return retriever.search(query, user_id="ab_test", top_k=5)

def _naive_rag(retriever, query, k=5):
    """Naive RAG: retriever top-k, no status filter."""
    return retriever.search(query, user_id="ab_test", top_k=k)

def _recent_window(vs, n=5):
    """Recent window: the N most recent, unfiltered."""
    return vs.get_recent("ab_test", n=n)

def _random(vs, k=5):
    """Retrieve k at random."""
    import random as rnd
    all_items = vs.get_recent("ab_test", n=100)
    return rnd.sample(all_items, min(k, len(all_items)))

def _all_inject(vs):
    """Inject everything: all non-tentative memories."""
    return vs.get_recent("ab_test", n=100,
                         filter={"status": {"$in": ["provisional", "settled"]}})


# ════════════════════════════════════════════════════════════════════════════════
# Main flow
# ════════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 72)
    print("  Ablation + baseline comparison experiment (retrieval-layer evaluation)")
    print("=" * 72)
    print(f"  Memory pool: {len(MEMORY_POOL)} items (including {sum(1 for m in MEMORY_POOL if m.status=='tentative')} noise)")
    print(f"  Test cases: {len(TEST_CASES)}")
    print(f"  Metrics: Recall@5 / MRR / Precision@5 / tentative leakage")
    print("=" * 72)

    tmp = Path(tempfile.mkdtemp(prefix="ablation_"))
    print(f"\nBuilding the memory store ({tmp})...")
    memory = _build_store(MEMORY_POOL, tmp)
    print(f"Memory store ready ✓\n")

    configs = make_configs(memory)

    all_results = []
    for name, fn in configs.items():
        print(f"▶ Evaluating: {name}")
        res = evaluate_config(name, fn, TEST_CASES, k=5)
        all_results.append(res)
        print(f"  Recall@5={res['recall@5']:.2%}  MRR={res['mrr']:.3f}  "
              f"Precision={res['precision@5']:.2%}  leakage={res['tentative_leak_total']}")
        print()

    # Sorted output
    all_results.sort(key=lambda x: x["recall@5"], reverse=True)

    print("=" * 72)
    print("  Final comparison table (sorted by Recall@5, descending)")
    print("=" * 72)
    print(f"  {'Configuration':<22s} {'Recall@5':>10s} {'MRR':>8s} {'Prec@5':>8s} {'Leak':>6s}")
    print(f"  {'-'*56}")
    for r in all_results:
        print(f"  {r['config']:<22s} {r['recall@5']:>9.1%} {r['mrr']:>8.3f} "
              f"{r['precision@5']:>8.1%} {r['tentative_leak_total']:>6d}")

    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"ablation_baseline_{ts}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "ablation_baseline",
            "timestamp": ts,
            "memory_pool_size": len(MEMORY_POOL),
            "num_test_cases": len(TEST_CASES),
            "results": all_results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n  📄 {path}")


if __name__ == "__main__":
    main()
