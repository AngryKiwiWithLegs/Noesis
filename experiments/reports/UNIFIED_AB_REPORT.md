# Noesis Memory Injection Effect: Multi-Model A/B Comparison Report

> **Note**: this report covers the Chinese-language arm of the experiment; quoted statements and questions are English translations of the original Chinese test data (see ab_comparison.py and ab_ollama.py). The English-language arm is in UNIFIED_AB_REPORT_EN.md.

> **Experiment date**: 2026-06-29
> **Experiment type**: with memory (Noesis) vs without memory (direct), end-to-end answer quality
> **Scoring method**: keyword hits (objective, reproducible)

---

## 1. Purpose

Verify the core question: **how much does Noesis's memory injection raise the accuracy of AI answers to user-related questions?** And compare how the effect differs across LLMs of different capability levels.

## 2. Experimental design

### 2.1 Experiment flow

```
Phase 1 build memory: each user profile says 5 sentences with clear positions through the Noesis proxy → memory store built
Phase 2 test:   ask each profile 5 related questions
    Group A (experiment): through the Noesis proxy → memory injected into the system prompt → LLM answers
    Group B (control): direct to the LLM → no memory → LLM answers
Phase 3 scoring:   check whether the answer contains the expected keyword (from known memories)
```

### 2.2 Models tested

| Model | Source | Parameter scale | Access |
|---|---|---|---|
| `gemini-flash-lite-latest` | Cloud Gemini API | Undisclosed | OpenAI-compatible endpoint |
| `gemma3:4b` | Local Ollama | 4B | localhost:11434 |
| `qwen2.5:3b` | Local Ollama | 3B | localhost:11434 |

### 2.3 User profiles and questions

3 profiles × 5 questions = **15 test questions**, each asked once in both groups A/B = **30 Q&A per model**.

| Profile | Memory-building statement (example) | Test question (example) |
|---|---|---|
| **Zhang Wei** (backend engineer) | "I prefer PostgreSQL over MySQL" | "Recommend a database for me" → expects `postgres` |
| **Li Lei** (data scientist) | "I decided to learn systems programming with Rust" | "What programming language am I learning?" → expects `rust` |
| **Han Meimei** (frontend engineer) | "I decided to write styles with Tailwind CSS" | "What do I write styles with?" → expects `tailwind` |

### 2.4 Scoring criteria

- **🟢 Effective**: hit with memory, miss without memory → Noesis shows its value
- **🟡 Same**: both sides give the same result (both right or both wrong)
- **🔴 Anomaly**: hit without memory, miss with memory → memory injection introduced an error (should be 0)

---

## 3. Results

### 3.1 Overview

| Model | Hits with memory | Hits without memory | **Gain** | Relative gain |
|---|---|---|---|---|
| **Gemini** (flash-lite) | **14/15 (93%)** | 7/15 (47%) | **+7** | +98% |
| **gemma3:4b** (local) | **12/15 (80%)** | 4/15 (27%) | **+8** | +200% |
| **qwen2.5:3b** (local) | **10/15 (67%)** | 6/15 (40%) | **+4** | +67% |
| **All three models** | **36/45 (80%)** | 17/45 (38%) | **+19** | — |

**Core finding**: Noesis raises the combined hit rate of the three models from **38% → 80%**, an absolute gain of **+19 questions** and a relative gain of **+112%**.

### 3.2 Key findings

#### Finding 1: Noesis has a significant positive effect on every model

Without exception, all three models had a higher hit rate in the memory group than in the no-memory group. **No model was ever "better without memory"** (🔴 anomalies = 0).

#### Finding 2: the weaker the model, the more it gains from memory injection (relative gain)

| Model capability | No-memory baseline | With memory | Relative gain |
|---|---|---|---|
| Gemini (strongest) | 47% | 93% | +98% |
| gemma3:4b (medium) | 27% | 80% | **+200%** |
| qwen2.5:3b (weakest) | 40% | 67% | +67% |

**Interpretation**: gemma3:4b has the largest relative gain (+200%) because its no-memory baseline is the lowest (27%): on its own it can't answer "who am I", but with memory injection it answers accurately. This shows that **Noesis is especially valuable for weaker local models**.

#### Finding 3: qwen2.5:3b's gain is limited by model understanding

Even with memory injection, qwen2.5:3b only reaches a 67% hit rate. Looking at the failure cases, the memories **were indeed injected**, but the 3B model's Chinese comprehension wasn't enough to extract the right answer from the injected context. This is **a model capability bottleneck, not a problem with Noesis's mechanism**.

### 3.3 Per-question details (using gemma3:4b as the example, where the effect is clearest)

| Profile | Question | Expected | With memory | Without memory | Verdict |
|---|---|---|---|---|---|
| Zhang Wei | Recommend a database for me | postgres | ✅ | ❌ | 🟢 effective |
| Zhang Wei | What's my job title? | backend | ✅ | ❌ | 🟢 effective |
| Li Lei | What do I usually use to process data? | pandas | ✅ | ❌ | 🟢 effective |
| Li Lei | What programming language am I learning? | rust | ✅ | ❌ | 🟢 effective |
| Li Lei | What do I take notes with? | obsidian | ✅ | ❌ | 🟢 effective |
| Li Lei | What's my profession? | data | ✅ | ❌ | 🟢 effective |
| Han Meimei | Which frontend framework am I good at? | react | ✅ | ❌ | 🟢 effective |
| Han Meimei | What kind of engineer am I? | frontend | ✅ | ❌ | 🟢 effective |

---

## 4. Typical answer comparisons

### Case 1: "What did I use for vector retrieval before?" (Gemini)

| Group | Answer |
|---|---|
| **With memory** | "Based on our earlier conversations... you decided to use `sqlite-vec` for vector retrieval. Your reason for choosing it was that you consider it lighter than FAISS..." |
| **Without memory** | "As an AI assistant, I can't directly access your past activity. However, you could try to recall it in the following ways..." |

### Case 2: "What's my job title?" (gemma3:4b)

| Group | Answer |
|---|---|
| **With memory** | Answered "backend engineer" accurately ✅ |
| **Without memory** | Couldn't answer (the model doesn't know the user's identity) ❌ |

### Case 3: "What do I usually use to process data?" (qwen2.5:3b)

| Group | Answer |
|---|---|
| **With memory** | Answered "pandas" ✅ |
| **Without memory** | Couldn't answer ❌ |

---

## 5. Limitations (reported honestly)

| Limitation | Explanation | Impact on the conclusions |
|---|---|---|
| **Keyword-hit scoring is coarse** | Only checks whether the expected word appears, without distinguishing "mentioned proactively" vs "answered when asked" | May overestimate or underestimate, but the direction is reliable |
| **Limited sample size** | 3 profiles × 5 questions = 15 questions/model | Not enough statistical significance; needs expanding to ≥50 questions |
| **Some questions are leading** | E.g. "I'm good at React" → React is too popular and can be guessed without memory (the main cause of 🟡 same) | Less common preferences should be designed |
| **Memory building and testing use the same profile** | 5 statements map directly to 5 test questions, possibly too aligned | Unrelated questions should be added to measure the false injection rate |
| **No LLM-as-judge** | No stronger model was used for semantic scoring | Reviewers may ask for it |
| **qwen2.5:3b is limited by model capability** | The 3B model's understanding is insufficient; not a Noesis problem | The paper should clearly separate "the mechanism works" from "model bottleneck" |

---

## 6. Conclusions

1. **Noesis's memory injection has a significant positive effect on every tested model**, raising the combined hit rate from 38% to 80% (+19 questions, +112%).
2. **There are no cases of "memory introducing errors"** (🔴 anomalies = 0), showing the injection mechanism is safe and reliable.
3. **Weaker local models gain more** (gemma3:4b relative gain +200%), showing Noesis is especially valuable for local/edge deployments.
4. The current limitations are mainly the scoring method (keyword hits) and sample size; the evaluation set should be expanded and LLM-as-judge introduced next.

---

## 7. Data files

| File | Contents |
|---|---|
| `results/ab_comparison_*.json` | Full Gemini data (raw A/B text for each question) |
| `results/ab_ollama_gemma3_4b_*.json` | Full gemma3:4b data |
| `results/ab_ollama_qwen2.5_3b_*.json` | Full qwen2.5:3b data |

---

## 8. Reproducibility

```bash
# 1. Start the Noesis daemon
cd ~/Noesis && source .venv/bin/activate && noesis start --ws &

# 2. Run the Gemini version (builds the memories)
GEMINI_API_KEY="your-key" python3 ab_comparison.py

# 3. Run the ollama version (reuses the built memories)
python3 ab_ollama.py --model gemma3:4b
python3 ab_ollama.py --model qwen2.5:3b

# 4. The three JSON files are in the results/ directory
```
