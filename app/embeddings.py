from functools import lru_cache

from sentence_transformers import SentenceTransformer

from .config import settings


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    model = SentenceTransformer(settings.embed_model, device=settings.device or None)
    if model.device.type == "cuda":
        model.half()  # GPU'da yarim aniqlik: xotira 2 baravar kam va tezroq, vektorlar deyarli o'zgarmaydi
    return model


def embed_passages(texts: list[str]) -> list[list[float]]:
    prefixed = [settings.embed_passage_prefix + t for t in texts]
    return _model().encode(prefixed, batch_size=16, normalize_embeddings=True).tolist()


_query_cache: dict[str, list[float]] = {}
_QUERY_CACHE_MAX = 4096


def embed_queries(texts: list[str]) -> list[list[float]]:
    """So'rov vektorlari: keshda yo'qlari bitta encode chaqiruvida (CPU da har birini alohida hisoblashdan tezroq).
    Bir xil so'rov har doim bir xil vektor beradi — takroriy savollar qayta hisoblanmaydi."""
    missing = [t for t in dict.fromkeys(texts) if t not in _query_cache]
    if missing:
        vectors = _model().encode([settings.embed_query_prefix + t for t in missing], batch_size=16,
                                  normalize_embeddings=True).tolist()
        if len(_query_cache) + len(missing) > _QUERY_CACHE_MAX:
            _query_cache.clear()
        _query_cache.update(zip(missing, vectors))
    return [_query_cache[t] for t in texts]


def embed_query(text: str) -> list[float]:
    return embed_queries([text])[0]


def warm_up() -> None:
    _model()
