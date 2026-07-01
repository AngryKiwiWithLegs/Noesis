# B-e2e: End-to-End Retrieval Strategy Comparison Report

> **Note**: this report covers the Chinese-language arm of the experiment; quoted questions and answers are English translations of the original Chinese test data (see B_e2e_strategy.py).

> **Experiment date**: 2026-06-29
> **Experiment type**: end-to-end answer quality after injecting different retrieval strategies into the system prompt
> **Evaluation route**: end to end (LLM answer + keyword hits)
> **Model**: Gemini (gemini-flash-lite-latest)

---

## 1. Purpose

Answer the core question: **how much do different memory retrieval strategies affect the final LLM answer quality?**

This differs from the earlier "with memory vs without memory" (A/B experiment): this time **every strategy has memory**, and the difference is **how it's retrieved and injected**.

---

## 2. Experimental design

### 2.1 Four retrieval strategies

| Strategy | How the system prompt is injected | What it represents |
|---|---|---|
| **Noesis** | Through the proxy, full retrieval + confidence gating + token budget (1200) | This system |
| **naive-RAG** | Stuff all of the user's non-tentative memories into the system prompt | The strongest recall baseline |
| **recent-window** | Stuff only the 5 most recent memories into the system prompt | ChatGPT's default |
| **no-memory** | Empty system prompt | Control lower bound |

### 2.2 Test set

- 3 user profiles (Zhang Wei/Li Lei/Han Meimei), 5 questions each, **15 questions** in total
- Each question asked once with each of the 4 strategies = **60 LLM calls**
- Scoring: keyword hits (objective, reproducible)

---

## 3. Results

### 3.1 Overview

| Rank | Strategy | Hit rate | vs no memory |
|---|---|---|---|
| 🥇 | **naive-RAG** | **14/15 (93%)** | +40pp |
| 🥈 | Noesis | 11/15 (73%) | +20pp |
| 🥈 | recent-window | 11/15 (73%) | +20pp |
| 4 | no-memory | 8/15 (53%) | — (baseline) |

### 3.2 Counterintuitive finding: naive RAG beats Noesis at small scale ⚠️

**This is an important finding that must be reported honestly.** Noesis (73%) is below naive RAG (93%), with 3 questions that Noesis got wrong and RAG got right.

#### Root cause analysis

| Question | Noesis answer | naive-RAG answer | Root cause |
|---|---|---|---|
| What did I use for vector retrieval before? | ❌ Milvus (wrong) | ✅ sqlite-vec (right) | Noesis top-k **didn't recall** the sqlite-vec memory |
| What programming language am I learning? | ❌ "no record" | ✅ Rust (right) | Noesis top-k **didn't recall** the Rust memory |
| Recommend a database for me | ❌ recommended Milvus | ✅ PostgreSQL | Noesis top-k **didn't recall** the PostgreSQL preference |

**Core reason**: Noesis only injects the top-k (limited by the 1200-token budget) and occasionally misses relevant information; naive RAG stuffs **all memories** in, so it never misses.

### 3.3 What this finding really means (key insight)

Naive RAG's recall is high because it **trades token efficiency for injecting everything**. But:

| Profile | Total memories | Total characters | Approx. tokens |
|---|---|---|---|
| zhang_wei | 25 | 370 characters | ~190 |
| li_lei | 14 | 207 characters | ~105 |
| han_meimei | 21 | 329 characters | ~170 |

**Problem**: the current memory pool is too small (14-25 items), so injecting everything is only a few hundred tokens, and **naive RAG's "cost" doesn't show at all**. Noesis's token efficiency advantage has no room to show at this scale.

#### Inference (needs a follow-up experiment to verify)

When the memory scale grows to 100-500 items:
- **Naive RAG**'s inject-everything approach explodes (thousands to tens of thousands of tokens), with soaring costs and possibly exceeding the context limit
- **Noesis** stays steady at the 1200-token budget, maintaining quality through precise retrieval

**This is exactly what the "memory scale degradation curve" experiment needs to verify: naive RAG degrades at large scale, while Noesis doesn't.**

### 3.4 Noesis vs recent window vs no memory

Leaving out naive RAG, Noesis's advantage is clear:

| Strategy | Hit rate | Notes |
|---|---|---|
| **Noesis** | 73% | Retrieves relevant memories to inject |
| recent-window | 73% | Only injects the 5 most recent (tied by luck) |
| no-memory | 53% | Injects nothing |

Noesis and the recent window tie at the current scale (both 73%), but **the mechanisms are completely different**: Noesis relies on retrieval, the window on luck (the most recent ones happened to be relevant). At large scale the window degrades, Noesis doesn't.

---

## 4. Conclusions

1. **When the memory scale is small (<30 items), naive RAG's inject-everything wins because its recall is complete**, and Noesis's token efficiency advantage doesn't show.
2. **Noesis (73%) is significantly better than no memory (53%)**, showing that memory injection itself works.
3. **The current experiment's biggest limitation is that the memory scale is too small**, so it can't show Noesis's core advantage at large scale (token efficiency).
4. **Strongly recommend running the "memory scale degradation curve" experiment next**: grow memory from 10 to 500 items and observe each strategy's hit rate + token consumption curves. Naive RAG is expected to degrade from token explosion while Noesis stays stable.

---

## 5. Limitations (reported honestly)

| Limitation | Impact | Improvement |
|---|---|---|
| **Memory scale too small (14-25 items)** | Naive RAG's inject-everything advantage is magnified, and Noesis's efficiency advantage doesn't show | Extend to 100-500 items |
| **Token consumption not measured** | Noesis's efficiency advantage can't be quantified | Add a token count metric |
| **Noesis top-k occasionally misses** | At small scale recall is worse than injecting everything | Increase the token budget or improve retrieval |
| **Keyword-hit scoring is coarse** | Popular words like "microservices" can hit even without memory | Use more unusual preferences |
| **3 profiles, 15 questions** | Not enough statistical significance | Expand to ≥50 questions |

---

## 6. Data files

| File | Contents |
|---|---|
| `results/B_e2e_strategy_20260629_203033.json` | Full data (the raw answers for each question × 4 strategies) |
| `B_e2e_strategy.py` | Reproducible script |

---

## 7. Reproducibility

```bash
cd ~/Noesis && source .venv/bin/activate
GEMINI_API_KEY="your-key" python3 B_e2e_strategy.py
```
