import hashlib
import logging
import math
from collections import OrderedDict
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from backend.app.core.config import get_settings
from backend.app.models.schemas import QueryResult

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    """Map real-valued cross-encoder logit to [0.0, 1.0] probability."""
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


def _resolve_device(requested_device: Optional[str] = None) -> str:
    """Resolve execution device ('cuda' if available and not overridden, else 'cpu')."""
    if requested_device:
        return requested_device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class CodeReranker:
    """Lazy-loaded Cross-Encoder reranker for precision reranking of candidate chunks.

    Supports batched inference, candidate deduplication, optional query-document
    score caching (keyed by model, batch size, device, query, and content hash),
    CPU/GPU device selection, and graceful fallback if the model cannot be loaded.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        enabled: Optional[bool] = None,
        batch_size: Optional[int] = None,
        device: Optional[str] = None,
        enable_cache: Optional[bool] = None,
        cache_max_size: int = 2048,
    ):
        settings = get_settings()
        self.model_name = model_name or settings.RERANKER_MODEL_NAME
        self.enabled = enabled if enabled is not None else settings.ENABLE_RERANKER
        self.batch_size = batch_size if batch_size is not None else getattr(settings, "RERANKER_BATCH_SIZE", 16)
        self.resolved_device = _resolve_device(
            device if device is not None else getattr(settings, "RERANKER_DEVICE", None)
        )
        self.enable_cache = (
            enable_cache if enable_cache is not None else getattr(settings, "RERANKER_ENABLE_CACHE", False)
        )
        self.cache_max_size = max(1, cache_max_size)
        self._score_cache: OrderedDict[Tuple[str, int, str, str, str, str], float] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._model = None
        self._failed_to_load = False

    @property
    def is_available(self) -> bool:
        """Check if reranker is enabled and model can be loaded."""
        if not self.enabled or self._failed_to_load:
            return False
        return self._get_model() is not None

    @property
    def cache_stats(self) -> Dict[str, int]:
        """Return cache hit, miss, and entry count statistics."""
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "size": len(self._score_cache),
        }

    def clear_cache(self) -> None:
        """Invalidate all cached query-document reranker scores."""
        self._score_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def _make_cache_key(
        self,
        query: str,
        candidate: QueryResult,
        eff_batch_size: int,
    ) -> Tuple[str, int, str, str, str, str]:
        content_hash = hashlib.sha256(candidate.chunk.content.encode("utf-8", errors="replace")).hexdigest()[:16]
        return (
            self.model_name,
            eff_batch_size,
            self.resolved_device,
            query,
            candidate.chunk.chunk_id,
            content_hash,
        )

    def _get_model(self):
        """Lazily load CrossEncoder model with error recovery."""
        if self._model is not None:
            return self._model
        if self._failed_to_load or not self.enabled:
            return None

        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading CrossEncoder reranker model: %s on %s", self.model_name, self.resolved_device)
            try:
                self._model = CrossEncoder(self.model_name, device=self.resolved_device)
            except TypeError:
                self._model = CrossEncoder(self.model_name)
            return self._model
        except Exception as exc:
            self._failed_to_load = True
            logger.warning(
                "Could not load CrossEncoder model '%s': %s. "
                "Retrieval will fall back gracefully to hybrid search without reranking.",
                self.model_name, exc,
            )
            return None

    def _predict_batch(self, model, pairs: List[Tuple[str, str]], eff_batch_size: int):
        """Invoke model.predict with batch_size, falling back if a mock omits batch_size."""
        try:
            return model.predict(pairs, batch_size=eff_batch_size)
        except TypeError:
            return model.predict(pairs)

    def rerank(
        self,
        query: str,
        candidates: List[QueryResult],
        top_k: int = 5,
        batch_size: Optional[int] = None,
    ) -> List[QueryResult]:
        """Score candidate chunks with Cross-Encoder and return top-k reranked results.

        Deduplicates candidates by chunk_id, uses batched inference, and optionally
        reuses cached query-document scores. Falls back seamlessly to candidate order
        if reranker is disabled or model is unavailable.
        """
        if not candidates or top_k <= 0:
            return []

        # Deduplicate candidates while preserving first-seen order
        deduped: List[QueryResult] = []
        seen_ids = set()
        for c in candidates:
            if c.chunk.chunk_id not in seen_ids:
                seen_ids.add(c.chunk.chunk_id)
                deduped.append(c)

        if len(deduped) == 1:
            return deduped[:top_k]

        model = self._get_model()
        if model is None:
            return deduped[:top_k]

        eff_batch_size = max(1, batch_size if batch_size is not None else self.batch_size)

        try:
            raw_scores: List[Optional[float]] = [None] * len(deduped)
            miss_indices: List[int] = []
            miss_pairs: List[Tuple[str, str]] = []
            miss_keys: List[Tuple[str, int, str, str, str, str]] = []

            for idx, cand in enumerate(deduped):
                if self.enable_cache:
                    ckey = self._make_cache_key(query, cand, eff_batch_size)
                    if ckey in self._score_cache:
                        self._score_cache.move_to_end(ckey)
                        raw_scores[idx] = self._score_cache[ckey]
                        self._cache_hits += 1
                        continue
                    self._cache_misses += 1
                    miss_keys.append(ckey)
                miss_indices.append(idx)
                miss_pairs.append((query, f"File: {cand.chunk.file_path}\n{cand.chunk.content}"))

            if miss_pairs:
                predicted = self._predict_batch(model, miss_pairs, eff_batch_size)
                for pos, raw_val in enumerate(predicted):
                    score_val = float(raw_val)
                    orig_idx = miss_indices[pos]
                    raw_scores[orig_idx] = score_val
                    if self.enable_cache:
                        ckey = miss_keys[pos]
                        self._score_cache[ckey] = score_val
                        self._score_cache.move_to_end(ckey)
                        if len(self._score_cache) > self.cache_max_size:
                            self._score_cache.popitem(last=False)

            scored: List[Tuple[QueryResult, float]] = []
            for candidate, raw_score in zip(deduped, raw_scores):
                val = float(raw_score) if raw_score is not None else 0.0
                prob = _sigmoid(val)
                calibrated_score = max(candidate.score, round(prob, 4))
                scored.append(
                    (
                        QueryResult(
                            chunk=candidate.chunk,
                            score=calibrated_score,
                        ),
                        val,
                    )
                )

            scored.sort(key=lambda x: x[1], reverse=True)
            return [item[0] for item in scored[:top_k]]

        except Exception as exc:
            logger.warning("Reranking failed with error: %s. Using hybrid rank.", exc)
            return deduped[:top_k]


@lru_cache
def get_reranker() -> CodeReranker:
    """Return cached singleton instance of CodeReranker."""
    return CodeReranker()
