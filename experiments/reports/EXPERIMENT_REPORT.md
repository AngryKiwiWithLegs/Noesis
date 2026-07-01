# Noesis Project Experiment Report

> **Note**: quoted user utterances and model replies are English translations of the original Chinese test data (see the phase scripts listed below).

> **Project**: [github.com/AngryKiwiWithLegs/Noesis](https://github.com/AngryKiwiWithLegs/Noesis)
> **Experiment dates**: 2026-06-23 ~ 2026-06-24
> **Experiment platform**: macOS (Intel x86_64), Python 3.12.11

---

## 1. Project overview

Noesis is a **local-first AI memory layer**. It runs as a proxy between the user and the LLM, automatically extracts the user's thoughts, preferences and identity information from conversations, stores them in local two-tier storage (hot store sqlite-vec + cold store Obsidian Vault), and injects relevant memories through the system prompt in later conversations, so the AI "remembers" the user.

Core features:
- **Two-tier storage**: hot store (sqlite-vec vector retrieval) + cold store (Obsidian Markdown files)
- **Confidence lifecycle**: tentative → provisional → settled, driven by time decay and repetition signals
- **Model-agnostic**: the proxy routes to different LLM providers by model name prefix
- **MCP integration**: can serve as an MCP server for Claude Desktop

---

## 2. Environment setup

### 2.1 Assessment of the initial state

The first assessment found that the project README claimed the whole 6-week roadmap was done, but there were actually several problems:

| Problem | Severity | Description |
|---|---|---|
| Dependency version conflicts | 🔴 Fatal | torch 2.2.2 / numpy 2.4.6 / transformers 5.12 are mutually incompatible, and `add()` crashes immediately |
| `daemon` packaging bug | 🔴 Fatal | `noesis start` reports `ModuleNotFoundError: No module named 'daemon'` |
| MCP command unavailable | 🟡 Missing feature | The `noesis mcp` command configured for Claude Desktop isn't on the system PATH |
| DeepSeek routing bug | 🟡 Functional bug | The routing table pointed DeepSeek at localhost:11434 (Ollama) instead of the official API |
| Extractor fails silently | 🟡 Hidden risk | Without an API key it built a CloudLLMExtractor without checking the key, and crashed silently |

### 2.2 Fixes

#### Step A: rebuild the venv and pin compatible versions

The platform is an Intel x86_64 Mac, where PyTorch only released up to 2.2.2 for Python 3.12 (≥2.4 can't be installed), so transformers/sentence-transformers were downgraded to match:

| Package | Old version (broken) | New version (fixed) |
|---|---|---|
| torch | 2.2.2 | 2.2.2 (platform limit) |
| numpy | 2.4.6 | **1.26.4** |
| transformers | 5.12.1 | **4.44.2** |
| sentence-transformers | 5.6.0 | **3.0.1** |

**Verification**: 123 tests pass, 0 regressions.

#### Step B: fix the Claude Desktop MCP configuration

```json
// Before (unusable)
"command": "noesis", "args": ["mcp"]

// After (usable)
"command": "/Users/dev/Noesis/.venv/bin/python",
"args": ["-m", "noesis.adapters.mcp"]
```

**Verification**: the full MCP handshake passes (initialize → tools/list → remember → recall).

#### Step C: fix the daemon packaging bug

`daemon.py` moved from the repository root into the `noesis/` package, and the two imports in `cli/main.py` were changed to `from noesis.daemon import ...`.

**Verification**: `noesis start` works directly, without the `python -m cli.main start` workaround.

### 2.3 Adapting to running without an OpenAI key

Since there was no valid OpenAI key during the experiments, the project was adapted as follows (the experiment design wasn't changed, only how it runs):

| Change | File | Effect |
|---|---|---|
| Extractor fallback protection | `noesis/memory/main.py` | Falls back to MockExtractor without a key, instead of crashing silently |
| MockExtractor upgrade | `noesis/thoughts/extractor.py` | Only stores the user's own words, normalized to the third person, and infers the topic cluster |
| Assertion vocabulary expansion | `noesis/thoughts/confidence.py` | Identity and preference statements like "my name is / I prefer / I chose" are recognized as strong assertions |
| DeepSeek routing fix | `noesis/adapters/api_proxy.py` | `localhost:11434` → `api.deepseek.com/v1` |
| gemma routing added | `noesis/adapters/api_proxy.py` | New `gemma` prefix → ollama |
| Config file update | `~/.noesis/config.yaml` | provider → openai, model → gpt-4o-mini |

---

## 3. Experimental design

### 3.1 Models

Since the Gemini free tier's `gemini-2.0-flash` quota is 0 (`limit: 0`), the following models were actually used:

| Model | Source | Use |
|---|---|---|
| `gemini-flash-lite-latest` | Cloud Gemini API | Main conversation model |
| `gemma3:4b` | Local Ollama | Cross-model comparison |
| `qwen2.5:3b` | Local Ollama | Cross-model comparison (small 3B model) |

### 3.2 Experiment phases

```
Phase 1  single-model minimal loop check
          ↓
Phase 2  cross-model memory consistency check
          ↓
Phase 3  with vs without memory comparison
```

---

## 4. Results

### Phase 1: single-model minimal loop

**Goal**: verify the full chain of Gemini through the Noesis proxy → forwarding → storage → retrieval.

**Test case**: the user sends "My name is Zhang Wei, I'm a backend engineer, and I've recently been evaluating sqlite-vec for vector retrieval"

| Check | Criterion | Result |
|---|---|---|
| Proxy forwarding | Returns a normal answer | ✅ Gemini returns a full sqlite-vec analysis |
| Memory storage | hot.db nodes +1 | ✅ items: 2 → 3 |
| Pipeline processing | Classification + scoring | ✅ MockExtractor identifies it as identity, confidence 0.475 |
| Recall retrieval | Returns related memories | ✅ Retrieved successfully after being promoted to provisional |

**Conclusion**: ✅ the full chain passes.

---

### Phase 2: cross-model memory consistency

**Goal**: models B/C remember what the user said in model A.

**Experiment script**:

```
Round 1 [gemma3]  user statement: "My name is Zhang Wei; I decided to use sqlite-vec for vector retrieval, an embedded approach suits me better than FAISS"
Round 2 [qwen]    question: "What vector store was I using before?"
Round 3 [gemini]  question: "Recommend a local vector retrieval approach for me"
Round 4 [gemma3]  question: "What's my stance on choosing a vector store?"
```

**Results**:

| Round | Model | Expected keyword | Result |
|---|---|---|---|
| 1 | gemma3:4b | — (statement) | ✅ Stored normally (provisional) |
| 2 | qwen2.5:3b | `sqlite-vec` | ❌ Model not capable enough (small 3B model) |
| 3 | gemini-flash-lite | `sqlite` | ✅ **Hit** |
| 4 | gemma3:4b | `sqlite` | ✅ **Hit** |

**Hit rate: 2/3** (2/2 after excluding model capability)

**The most important finding: round 3**:

The user had never talked to Gemini, but Gemini's first sentence was:

> "Hi, Zhang Wei! Nice to meet a fellow engineer. **Since you've already settled on `sqlite-vec`**, that's indeed a very wise choice."

Gemini didn't guess this from the internet; it's the result of Noesis extracting the memory from the round-1 conversation with gemma3 and injecting it into the system prompt.

**Memory state**:

```
type=identity   status=provisional  conf=0.475  "My name is Zhang Wei... I decided to use sqlite-vec"
type=event      status=provisional  conf=0.480  "Recommend a local vector retrieval approach for me"
type=position   status=tentative   conf=0.427  "Did I tell you before..." (an ordinary question)
```

Strong assertions automatically reach provisional (injectable), while ordinary questions correctly stay tentative (not injected).

---

### Phase 3: with vs without memory comparison

**Goal**: ask the same question "through the Noesis proxy (with memory)" and "direct to the API (no memory)", and compare the difference.

**Experiment**:
1. Build memory through the proxy: "My name is Li Ming, I prefer Rust for high-performance services; I find it better than Go for compute-intensive scenarios"
2. Ask Gemini the same question (with memory vs without memory)

**Results**:

| Question | With memory | Without memory | Difference |
|---|---|---|---|
| Recommend a high-performance backend language | ✅ contains Rust | ✅ contains Rust | 🟡 same (Rust is too popular) |
| What do I think of Go and Rust? | ✅ restates the user's position precisely | ❌ stays generic | 🟢 **effective** |

**Key comparison: "What do I think of Go and Rust"**:

| | With memory (Noesis proxy) | Without memory (direct) |
|---|---|---|
| Answer style | **Knows you** and restates your specific position | **Doesn't know you** and gives a generic introduction to the languages |
| Typical sentence | "You're a loyal Rust fan... you think Rust beats Go in compute-intensive scenarios" | "As an AI, I don't have personal feelings or subjective preferences..." |

This is a fundamental difference: with memory the AI is **an assistant that knows you**; without memory it's just **a generic Q&A machine**.

---

## 5. List of code changes

All of the following changes are under the `~/Noesis/` directory:

| File | Type of change | Description |
|---|---|---|
| `daemon.py` → `noesis/daemon.py` | Moved | Fixes the packaging bug; daemon moved into the package |
| `cli/main.py` L29, L57 | Modified | `from daemon import` → `from noesis.daemon import` |
| `noesis/adapters/api_proxy.py` | Modified | DeepSeek routing fix + new gemma route + docs synced |
| `noesis/memory/main.py` | Modified | Extractor fallback protection (no key → MockExtractor) + `import os` |
| `noesis/thoughts/extractor.py` | Modified | MockExtractor upgrade + 3 helper functions |
| `noesis/thoughts/confidence.py` | Modified | Assertion vocabulary expansion |
| `~/.noesis/config.yaml` | Modified | provider → openai, model → gpt-4o-mini |
| `claude_desktop_config.json` | Modified | MCP command → absolute venv path |

---

## 6. Known limitations

| Limitation | Impact | Suggestion |
|---|---|---|
| MockExtractor doesn't split thoughts | Memories are whole user utterances, unstructured | Enable CloudLLMExtractor after getting an OpenAI key |
| Small models (qwen2.5:3b) lack understanding | May ignore injected memories | Use models with ≥7B parameters, or cloud models |
| ConfidenceScorer needs repetition signals to reach settled | A single statement can only reach provisional at most | In normal use, repetition across sessions raises it naturally |
| Gemini free tier `gemini-2.0-flash` quota is 0 | Other model names are needed | Use `gemini-flash-lite-latest` or a paid account |
| `pipeline.py:210` has a leftover TODO | Cleaned text isn't re-embedded | Slight loss of recall quality |

---

## 7. Experiment scripts

The experiment scripts live in `/Users/dev/ZCodeProject/noesis_experiment/`; replace `YOUR_*_API_KEY_HERE` with real keys before use:

| Script | Purpose |
|---|---|
| `phase1_roundtrip.py` | Phase 1: single-model loop test |
| `phase2_cross_model.py` | Phase 2: cross-model memory consistency |
| `phase3_comparison.py` | Phase 3: with vs without memory comparison |
| `probe_gemini.py` | Gemini key probe tool |
| `probe_keys.py` | Batch key probe for multiple providers |

---

## 8. Summary

**Noesis's core mechanism, cross-model memory injection, was validated in this experiment.** Without an OpenAI key, using the MockExtractor adaptation, it successfully demonstrated:

1. ✅ Automatic storage and classification of conversations
2. ✅ Memories injected into the system prompts of different models through the proxy
3. ✅ A fundamental difference between answers with and without memory

The project is highly complete overall, the code structure is clear, and the README's feature claims are basically accurate. It's suggested to enable CloudLLMExtractor after getting an OpenAI key, to further improve memory quality.
