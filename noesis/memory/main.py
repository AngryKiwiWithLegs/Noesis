"""
noesis/memory/main.py  — Week 2

Two-phase commit:
  Phase 1 (sync <15ms): embed → similarity check → insert tentative
  Phase 2 (async):      LLM extraction → confidence → status → cold store
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

from ..vector_stores.sqlite_vec import SqliteVecStore
from ..embeddings.local import LocalEmbedding
from ..cold_stores.obsidian import ObsidianStore
from ..cold_stores.base import ColdStoreBase
from ..thoughts.types import ConsolidationTask, ThoughtCandidate

logger = logging.getLogger(__name__)

URGENT_THRESHOLD = 0.95


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _token_est(text: str) -> int:
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return cjk // 2 + (len(text) - cjk) // 4 + 1


class Memory:
    """
    Noesis Memory — public API, Mem0-compatible.

    Key read interface:
        build_context(query, user_id) → str for system prompt injection

    Key write interface:
        add(messages, user_id)        → stores thought, returns {results:[...]}
    """

    def __init__(
        self,
        vector_store:    SqliteVecStore,
        embedding_model: LocalEmbedding,
        cold_store:      Optional[ColdStoreBase] = None,
        pipeline:        Any = None,
        retriever:       Any = None,
        context_builder: Any = None,
    ):
        self.vector_store = vector_store
        self.embedding    = embedding_model
        self.cold_store   = cold_store
        self._pipeline    = pipeline
        self._retriever   = retriever
        self._ctx_builder = context_builder
        self._linker:     Any = None
        self._synced:    set[str]         = set()
        self._last_sync: dict[str, float] = {}

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_config(cls, config: dict) -> "Memory":
        vs_cfg   = config.get("vector_store", {}).get("config", {})
        db_path  = Path(vs_cfg.get("db_path", "~/.noesis/hot.db")).expanduser()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        vector_store = SqliteVecStore(str(db_path))

        emb_cfg  = config.get("embedder", {}).get("config", {})
        embedding = LocalEmbedding(emb_cfg.get("model", "all-MiniLM-L6-v2"))

        cold_store: Optional[ColdStoreBase] = None
        if cs := config.get("cold_store"):
            vp = cs.get("config", {}).get("vault_path", "~/NoesisVault")
            cold_store = ObsidianStore(vp)

        inst = cls(vector_store=vector_store,
                   embedding_model=embedding,
                   cold_store=cold_store)

        # Build the linker once and share it with both the pipeline and the
        # retriever. Previously the linker was only attached in
        # _attach_retriever, so the pipeline's self.linker stayed None and
        # graph linking (including the wiki cross-link step) never fired.
        inst._build_linker(config)

        if llm_cfg := config.get("llm"):
            inst._attach_pipeline(llm_cfg)

        # Week 3: attach HybridRetriever + ContextBuilder
        inst._attach_retriever(config)

        return inst

    @classmethod
    def from_config_file(cls, path: str) -> "Memory":
        import yaml
        with open(Path(path).expanduser()) as f:
            return cls.from_config(yaml.safe_load(f))

    def _build_linker(self, config: dict):
        """Build the ObsidianLinker once, store it on self._linker.

        Shared by the consolidation pipeline (write-side: links nodes after
        they're confirmed) and the retriever (read-side: graph expansion).
        """
        vault_path = None
        if cs := config.get("cold_store"):
            vault_path = cs.get("config", {}).get("vault_path")
        if not vault_path:
            self._linker = None
            return
        try:
            from ..graphs.obsidian_linker import ObsidianLinker
            self._linker = ObsidianLinker(
                vault_path=vault_path,
                vector_store=self.vector_store,
                embedding_model=self.embedding,
            )
        except Exception as le:
            logger.debug(f"Linker not attached: {le}")
            self._linker = None

    def _attach_pipeline(self, llm_cfg: dict):
        try:
            from ..thoughts.confidence import ConfidenceScorer
            from .pipeline import ConsolidationPipeline

            # Resolve api_key: explicit config first, then env var, else fall back.
            provider = llm_cfg.get("provider", "anthropic")
            model    = llm_cfg.get("model", "claude-haiku-4-5-20251001")
            api_key  = llm_cfg.get("api_key")
            if not api_key:
                env_var = {
                    "anthropic": "ANTHROPIC_API_KEY",
                    "openai":    "OPENAI_API_KEY",
                }.get(provider, "OPENAI_API_KEY")
                api_key = os.environ.get(env_var)

            if api_key:
                from ..thoughts.extractor import CloudLLMExtractor
                extractor = CloudLLMExtractor(
                    provider=provider, model=model, api_key=api_key,
                )
                logger.info("Pipeline attached with Cloud LLM extractor (%s)", provider)
            else:
                from ..thoughts.extractor import MockExtractor
                extractor = MockExtractor()
                logger.warning(
                    "No API key for provider '%s' (config or env); "
                    "falling back to MockExtractor. Thoughts will NOT be "
                    "classified/consolidated — set an API key to enable extraction.",
                    provider,
                )
            self._pipeline = ConsolidationPipeline(
                vector_store=self.vector_store,
                embedding   =self.embedding,
                cold_store  =self.cold_store,
                extractor   =extractor,
                scorer      =ConfidenceScorer(),
                linker      =self._linker,   # ← was missing; graph/wiki links never fired
            )
        except Exception as e:
            logger.warning(f"Pipeline attach failed: {e}")

    def _attach_retriever(self, config: dict):
        """Build HybridRetriever + ContextBuilder and attach to self."""
        try:
            from ..retrieval.hybrid import HybridRetriever
            from ..context.builder import ContextBuilder

            linker = self._linker   # built once in _build_linker

            retriever = HybridRetriever(
                vector_store=self.vector_store,
                embedding_model=self.embedding,
                linker=linker,
            )
            self._retriever   = retriever

            # Resolve vault_path for the wiki signal (knowledge grounding)
            vault_path = None
            if cs := config.get("cold_store"):
                vault_path = cs.get("config", {}).get("vault_path")

            self._ctx_builder = ContextBuilder(
                vector_store=self.vector_store,
                embedding_model=self.embedding,
                retriever=retriever,
                linker=linker,
                vault_path=vault_path,
            )
            logger.info("HybridRetriever + ContextBuilder attached")
        except Exception as e:
            logger.warning(f"Retriever attach failed: {e}")

    def attach_pipeline(self, pipeline) -> "Memory":
        """Inject a pre-built pipeline (used in tests)."""
        self._pipeline = pipeline
        return self

    # ── Write ─────────────────────────────────────────────────────────────────

    def add(
        self,
        messages,
        user_id:       str = "default",
        type:          str = "position",
        source_tool:   str = "",
        session_id:    str = "",
        topic_cluster: str = "",
        created_at:    float | None = None,
        **kwargs,
    ) -> dict:
        text = self._to_text(messages)
        if not text.strip():
            return {"results": []}

        h   = _hash(text)
        vec = self.embedding.embed(text)

        # Phase 1: sync, must stay <15ms
        neighbors = self.vector_store.search(
            vec, top_k=5, filter={"user_id": user_id}
        )
        max_score = max((n.get("score", 0) for n in neighbors), default=0.0)

        self.vector_store.insert(h, vec, {
            "text": text, "type": type, "status": "tentative",
            "confidence": 0.0, "user_id": user_id,
            "source_tool": source_tool, "source_session": session_id,
            "topic_cluster": topic_cluster, "created_at": created_at or time.time(),
        })

        # fact_ref dual-store link (README design principle #3):
        # If a wiki page semantically documents this thought's fact, point
        # fact_ref at it so the thought carries a pointer instead of duplicating
        # the fact. Done synchronously on the main thread (not in the async
        # pipeline worker) because sentence-transformers/PyTorch is not
        # thread-safe across the GIL, and we already have `vec` computed here.
        self._maybe_link_fact_ref(h, text, vec)

        # Phase 2: async
        if self._pipeline is not None:
            task = ConsolidationTask(
                hash_id  = h,
                candidate= ThoughtCandidate(
                    type=type, text=text,
                    initial_confidence=0.2, assertion_strength=0.5,
                    source_tool=source_tool, source_session=session_id,
                    topic_cluster=topic_cluster,
                ),
                neighbors=neighbors,
                user_id  =user_id,
            )
            if max_score > URGENT_THRESHOLD:
                self._pipeline.put_urgent(task)
            else:
                self._pipeline.put(task)
        else:
            if self.cold_store:
                try:
                    self.cold_store.write(h, {
                        "text": text, "type": type, "status": "tentative",
                        "confidence": 0.0, "user_id": user_id,
                        "source_tool": source_tool, "source_session": session_id,
                        "topic_cluster": topic_cluster,
                    })
                except Exception as e:
                    logger.warning(f"Cold write [{h[:8]}]: {e}")

        return {"results": [{"id": h, "status": "tentative"}]}

    # ── Read ──────────────────────────────────────────────────────────────────

    def build_context(
        self,
        query: str,
        user_id: str = "default",
        budget_tokens: int = 1200,
    ) -> str:
        self._sync_if_needed(user_id)

        # Week 3: delegate to ContextBuilder (hybrid retrieval + graph expansion)
        if self._ctx_builder is not None:
            return self._ctx_builder.build(query, user_id, budget_tokens)

        # Fallback: inline three-signal retrieval (Week 1/2)
        vec = self.embedding.embed(query)
        candidates: list[dict] = []
        candidates += self.vector_store.search(
            vec, top_k=5, filter={"user_id": user_id, "status": "settled"})
        candidates += [
            p for p in self.vector_store.search(
                vec, top_k=4,
                filter={"user_id": user_id, "status": "provisional"},
                min_score=0.68)
        ]
        candidates += self.vector_store.get_recent(user_id, n=3)
        candidates += self.vector_store.get_by_type(
            user_id, types=["identity", "preference"], top_k=3)
        return self._fmt(candidates, budget_tokens)

    def attach_context_builder(self, builder) -> "Memory":
        """Inject a pre-built ContextBuilder (used in tests)."""
        self._ctx_builder = builder
        return self

    def search(
        self, query: str, user_id: str = "default",
        top_k: int = 5, limit: int = 0, **kwargs,
    ) -> list[dict]:
        self._sync_if_needed(user_id)
        k = limit if limit > 0 else top_k
        return self.vector_store.search(
            self.embedding.embed(query), top_k=k,
            filter={"user_id": user_id})

    def get(self, hash_id: str) -> Optional[str]:
        if self.cold_store:
            try:
                return self.cold_store.read(hash_id)
            except FileNotFoundError:
                pass
        n = self.vector_store.get(hash_id)
        return n["text"] if n else None

    def delete_all(self, user_id: str = "default"):
        self.vector_store.delete_all(user_id)

    def status(self, user_id: str = "default") -> dict:
        nodes = self.vector_store.get_all(user_id)
        c: dict[str, int] = {}
        for n in nodes:
            s = n.get("status", "tentative")
            c[s] = c.get(s, 0) + 1
        return {
            "total": len(nodes),
            "settled": c.get("settled", 0),
            "provisional": c.get("provisional", 0),
            "tentative": c.get("tentative", 0),
            "pipeline_depth": self._pipeline.queue_depth if self._pipeline else 0,
        }

    # ── Internals ─────────────────────────────────────────────────────────────

    def _sync_if_needed(self, user_id: str) -> dict:
        """Automatic sync: vault edits → hot store (Phase A only).

        Runs at most once per user per session (gated by _synced).
        Only syncs *modified* vault files — does NOT detect deletions or
        additions because the vault is a lagging replica (Phase 2 writes
        asynchronously).  Deletion/addition detection is too dangerous
        without a record of what was previously synced.

        Use ``sync_full()`` (via ``noesis sync`` CLI) for the full
        three-phase bidirectional sync.
        """
        if user_id in self._synced:
            return {"text_edits": 0, "metadata_edits": 0,
                    "deletions": 0, "additions": 0}

        report = self._sync_vault_edits(user_id)

        if self.cold_store:
            self._last_sync[user_id] = time.time()
        self._synced.add(user_id)
        return report

    def sync_full(self, user_id: str) -> dict:
        """Full bidirectional vault ↔ hot store sync.

        Three phases:
          A) Modified files — sync text + frontmatter fields, re-embed if text changed
          B) Deleted files — soft-delete hot store rows whose vault .md is gone
          C) New files    — insert vault-only .md files as tentative thoughts

        Intended for the ``noesis sync`` CLI command, not for automatic use.
        Returns a dict with sync counts.
        """
        report = {"text_edits": 0, "metadata_edits": 0,
                  "deletions": 0, "additions": 0}

        if not self.cold_store:
            return report

        vault_hashes = set(self.cold_store.list_all())

        # Phase A: Modified files
        a = self._sync_vault_edits(user_id)
        report["text_edits"] += a["text_edits"]
        report["metadata_edits"] += a["metadata_edits"]

        # Phase B: Deleted files — vault .md removed by user
        hot_items = self.vector_store.get_all(user_id)
        for item in hot_items:
            hid = item.get("hash_id", "")
            if hid and hid not in vault_hashes:
                self.vector_store.soft_delete(hid)
                report["deletions"] += 1
                logger.info("Sync delete [%s]: vault file removed", hid[:8])

        # Phase C: New files — manually created in vault, not yet in hot store
        if vault_hashes:
            for hid in vault_hashes:
                if not self.vector_store.exists(hid):
                    try:
                        text = self.cold_store.read(hid)
                        if not text.strip():
                            continue
                        fm = self.cold_store.read_frontmatter(hid) or {}
                        vec = self.embedding.embed(text)
                        self.vector_store.insert(hid, vec, {
                            "text": text,
                            "type": fm.get("type", "position"),
                            "status": fm.get("status", "tentative"),
                            "confidence": float(fm.get("confidence", 0.0)),
                            "user_id": user_id,
                            "topic_cluster": fm.get("topic_cluster", ""),
                            "created_at": time.time(),
                        })
                        report["additions"] += 1
                    except Exception as e:
                        logger.warning(f"Sync add [{hid[:8]}]: {e}")

        self._last_sync[user_id] = time.time()
        self._synced.add(user_id)
        return report

    def _sync_vault_edits(self, user_id: str) -> dict:
        """Phase A: sync modified vault files → hot store.

        Reads frontmatter (status, confidence, type, topic_cluster) and
        body text.  If text changed, re-embeds the vector.
        """
        report = {"text_edits": 0, "metadata_edits": 0,
                  "deletions": 0, "additions": 0}

        if not self.cold_store:
            return report

        since = self._last_sync.get(user_id, 0.0)
        for hid in self.cold_store.scan_modified(since):
            try:
                if not self.vector_store.exists(hid):
                    continue
                existing = self.vector_store.get(hid)
                if not existing:
                    continue

                updates: dict[str, Any] = {}

                # Sync frontmatter fields
                fm = self.cold_store.read_frontmatter(hid)
                if fm:
                    for fm_key, col_key in (
                        ("status",        "status"),
                        ("confidence",    "confidence"),
                        ("type",          "type"),
                        ("topic_cluster", "topic_cluster"),
                    ):
                        fm_val = fm.get(fm_key)
                        if fm_val is not None:
                            if col_key == "confidence":
                                try:
                                    fm_val = float(fm_val)
                                except (TypeError, ValueError):
                                    fm_val = None
                            if fm_val is not None and fm_val != existing.get(col_key):
                                # Guard: never regress the confidence lifecycle.
                                # The vault is a lagging replica — Phase 1 writes
                                # tentative/0.0 immediately, but Phase 2 may
                                # have already promoted the hot store to
                                # provisional or settled.  Only sync status
                                # when the vault's status is equal or higher.
                                if col_key == "status":
                                    _STATUS_RANK = {"tentative": 0,
                                                    "provisional": 1,
                                                    "settled": 2}
                                    vault_rank = _STATUS_RANK.get(str(fm_val), -1)
                                    hot_rank   = _STATUS_RANK.get(
                                        str(existing.get(col_key, "")), -1)
                                    if vault_rank < hot_rank:
                                        continue
                                updates[col_key] = fm_val

                # Sync body text
                text = self.cold_store.read(hid)
                if text != existing.get("text", ""):
                    updates["text"] = text
                    report["text_edits"] += 1
                    try:
                        new_vec = self.embedding.embed(text)
                        self.vector_store.update_vector(hid, new_vec)
                    except Exception as e:
                        logger.warning(f"Sync re-embed [{hid[:8]}]: {e}")

                if updates:
                    self.vector_store.update(hid, updates)
                    metadata_keys = set(updates.keys()) - {"text"}
                    if metadata_keys:
                        report["metadata_edits"] += 1

            except Exception as e:
                logger.warning(f"Sync modified [{hid[:8]}]: {e}")

        return report

    def _fmt(self, candidates: list[dict], budget: int) -> str:
        seen, out, used = set(), [], 0
        for m in candidates:
            mid = m.get("id") or m.get("hash_id", "")
            if not mid or mid in seen:
                continue
            seen.add(mid)
            text = m.get("text", "")
            cost = _token_est(text)
            if used + cost > budget:
                break
            out.append(m)
            used += cost
        if not out:
            return ""
        lines = [
            f"- [{m.get('type','?')}·{m.get('status','?')}] {m.get('text','').strip()}"
            for m in out
        ]
        return "Here is what is known about the user:\n" + "\n".join(lines)

    # ── fact_ref dual-store linking ────────────────────────────────────────────

    FACT_REF_SIM_THRESHOLD = 0.72

    def _maybe_link_fact_ref(self, hash_id: str, text: str, tvec: list) -> None:
        """If a wiki page semantically documents this thought's fact, set
        fact_ref → [[wiki/page]] so the thought carries a pointer instead of
        duplicating the fact.

        Runs on the main thread (not the async pipeline worker) because the
        embedding model is not thread-safe across the GIL. `tvec` is the
        already-computed embedding of `text`, reused to avoid a second embed.
        """
        if self.cold_store is None:
            return
        vault = getattr(self.cold_store, "root", None)
        if vault is None:
            return
        wiki_dir = vault / "wiki"
        if not wiki_dir.exists():
            return

        try:
            from ..wiki.writer import WikiWriter
            import math
            writer = WikiWriter(str(vault))
            pages = [writer.read_page(pid) for pid in writer.list_pages()]
            pages = [p for p in pages if p and p.body.strip()]
            if not pages:
                return

            def _cos(a, b):
                dot = sum(x * y for x, y in zip(a, b))
                na = math.sqrt(sum(x * x for x in a))
                nb = math.sqrt(sum(y * y for y in b))
                return dot / (na * nb) if na and nb else 0.0

            best_pid, best_sim = None, 0.0
            for p in pages:
                pvec = self.embedding.embed(p.title + " " + p.body[:500])
                sim = _cos(tvec, pvec)
                if sim > best_sim:
                    best_sim, best_pid = sim, p.page_id

            if best_pid is None or best_sim < self.FACT_REF_SIM_THRESHOLD:
                return

            ref = f"[[wiki/{best_pid}]]"
            self.vector_store.update(hash_id, {"fact_ref": ref})
            if hasattr(self.cold_store, "_patch_frontmatter"):
                self.cold_store._patch_frontmatter(hash_id, {"fact_ref": f'"{ref}"'})
            logger.info("fact_ref link %s → %s (sim %.2f)", hash_id[:8], best_pid, best_sim)
        except Exception as e:
            logger.warning(f"fact_ref link failed [{hash_id[:8]}]: {e}")

    @staticmethod
    def _to_text(messages) -> str:
        if isinstance(messages, str):
            return messages
        if isinstance(messages, list):
            parts = []
            for m in messages:
                if isinstance(m, dict):
                    role, content = m.get("role", ""), m.get("content", "")
                    if content:
                        parts.append(f"{role}: {content}" if role else content)
                elif isinstance(m, str):
                    parts.append(m)
            return "\n".join(parts)
        return str(messages)
