import logging
import re
from functools import lru_cache

logger = logging.getLogger(__name__)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


@lru_cache(maxsize=1)
def _sentence_model():
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            local_files_only=True,
        )
    except Exception as exc:
        logger.info("Sentence-transformers model unavailable; using local lexical fallback (%s)", type(exc).__name__)
        return None


def similarity(query: str, document: str) -> float:
    model = _sentence_model()
    if model is not None:
        try:
            query_vector, document_vector = model.encode(
                [query, document], normalize_embeddings=True
            )
            return max(
                0.0,
                min(100.0, float(query_vector @ document_vector) * 100),
            )
        except Exception as exc:
            logger.info("Embedding inference unavailable; using local lexical fallback (%s)", type(exc).__name__)

    query_tokens = _tokens(query)
    document_tokens = _tokens(document)
    if not query_tokens or not document_tokens:
        return 0.0
    query_terms = set(query_tokens) | {
        f"{left}_{right}" for left, right in zip(query_tokens, query_tokens[1:])
    }
    document_terms = set(document_tokens) | {
        f"{left}_{right}" for left, right in zip(document_tokens, document_tokens[1:])
    }
    overlap = len(query_terms & document_terms)
    return round(100 * overlap / len(query_terms | document_terms), 2)
