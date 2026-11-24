"""Gibrid qidiruv: vektor (ma'no) + BM25 (so'z), Reciprocal Rank Fusion bilan birlashtiriladi,
so'ng eng yaxshi nomzodlar cross-encoder bilan qayta tartiblanadi (rerank.py).

Vektor qidiruv xotirada aniq hisoblanadi (numpy): ChromaDB'ning taxminiy HNSW indeksi qayta yuklangan
hujjatlarda eng mos bo'laklarni ham o'tkazib yuborardi, o'n minglab bo'lak uchun esa aniq hisob bir necha ms.
"""
import re
import threading
import time

import numpy as np

from . import embeddings, rerank, vectorstore
from .bm25 import BM25Index
from .chunking import split_heading
from .config import settings
from .vectorstore import Hit

CANDIDATES = 30  # har bir usuldan olinadigan nomzodlar soni
RRF_K = 60

# Savolda "106-modda", "57-moddasida" kabi aniq havola bo'lsa, o'sha modda bo'laklari birinchi qo'yiladi:
# vektor qidiruv raqamni tushunmaydi, BM25 natijasi esa birlashtirishda boshqa bo'laklar orasida yo'qoladi
_ARTICLE_REF = re.compile(r"\b(\d+)\s*[-‐‑–—]?\s*modda", re.IGNORECASE)
_ARTICLE_LINE = re.compile(r"^(\d+)-modda\b", re.MULTILINE)

# Uzun modda bir necha bo'lakka bo'linadi ("173-modda (davomi)"): qidiruv ko'pincha faqat boshini topadi,
# miqdor yoki istisno esa davomida qoladi. Eng yaxshi natijalarga modda davomi qo'shib beriladi.
_ARTICLE_START = re.compile(r"^(\d[\d.\-]*-modda)\b(?! \(davomi\))", re.MULTILINE)
_CONTINUATION = re.compile(r"^(\d[\d.\-]*-modda) \(davomi\)$", re.MULTILINE)
EXPAND_TOP = 3  # nechta eng yaxshi natijaga davomi qo'shiladi
EXPAND_MAX_CHARS = 2500  # bitta natijaga qo'shiladigan matn chegarasi

_lock = threading.Lock()
_index: BM25Index | None = None
_chunks: list[Hit] = []
_vectors = np.zeros((0, 0), np.float16)
_continuations: dict[tuple[str, str], list[int]] = {}
_index_version = -1
_built_at = 0.0


def _corpus() -> tuple[BM25Index, list[Hit], np.ndarray]:
    """Barcha bo'laklar, ularning vektorlari va BM25 indeksi; baza o'zgarganda qayta yuklanadi.
    Katta bazada qayta qurish ~1 daqiqa oladi, shuning uchun ommaviy yuklash paytida (har hujjatdan keyin baza
    o'zgaradi) ko'pi bilan settings.corpus_rebuild_seconds da bir marta quriladi — yangi hujjatlar biroz kechikib qidiruvga tushadi."""
    global _index, _chunks, _vectors, _continuations, _index_version, _built_at
    with _lock:
        stale = _index_version != vectorstore.version
        if _index is None or (stale and (len(_chunks) < 20000 or time.time() - _built_at > settings.corpus_rebuild_seconds)):
            _chunks, _vectors = vectorstore.all_chunks()
            if settings.vectors_float32 and _vectors.dtype != np.float32:
                wide = np.empty(_vectors.shape, np.float32)  # qismlab: butun nusxa uchun ortiqcha xotira kerak bo'lmasin
                for start in range(0, len(_vectors), _BLOCK):
                    wide[start:start + _BLOCK] = _vectors[start:start + _BLOCK]
                _vectors = wide
                del wide
            _index = BM25Index([f"{c.title}\n{c.text}" for c in _chunks])  # vektordagi kabi hujjat nomi bilan
            _continuations = _find_continuations(_chunks)
            _index_version, _built_at = vectorstore.version, time.time()
        return _index, _chunks, _vectors


def _locator_order(hit: Hit) -> tuple[int, str]:
    # lex.uz element id'lari ("-6261740") hujjat ichida tartib bilan o'sadi
    locator = hit.locator or ""
    return (abs(int(locator)), "") if re.fullmatch(r"-?\d+", locator) else (0, locator)


def _find_continuations(chunks: list[Hit]) -> dict[tuple[str, str], list[int]]:
    found: dict[tuple[str, str], list[int]] = {}
    for i, chunk in enumerate(chunks):
        if "(davomi)" in chunk.text:
            for article in _CONTINUATION.findall(chunk.text):
                found.setdefault((chunk.source, article), []).append(i)
    for positions in found.values():
        positions.sort(key=lambda i: _locator_order(chunks[i]))
    return found


def _with_continuation(hit: Hit, chunks: list[Hit]) -> Hit:
    """Modda boshidagi bo'lakka shu moddaning davomini qo'shadi (sarlavhalarsiz, takrorlanuvchi paragraflarsiz)."""
    start = _ARTICLE_START.search(hit.text)
    positions = _continuations.get((hit.source, start.group(1))) if start else None
    if not positions:
        return hit
    seen = set(hit.text.split("\n"))
    added: list[str] = []
    size = 0
    for i in positions:
        for paragraph in split_heading(chunks[i].text)[1].split("\n"):
            if paragraph in seen:
                continue  # bo'laklar orasidagi overlap
            if size + len(paragraph) > EXPAND_MAX_CHARS:
                break
            seen.add(paragraph)
            added.append(paragraph)
            size += len(paragraph) + 1
    return Hit(**{**hit.__dict__, "text": "\n".join([hit.text, *added])}) if added else hit


def warm_up() -> None:
    """Katta bazada bo'laklarni o'qish va BM25 qurish bir daqiqagacha oladi — server ishga tushganda fonda bajariladi."""
    vectorstore.list_documents()
    if not vectorstore.is_empty():
        _corpus()


_BLOCK = 32768


def _similarities(vectors: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Hamma so'rovlarning har bir bo'lakka o'xshashligi (so'rovlar soni x bo'laklar soni). Vektorlar xotirada float16
    (yarim joy) saqlanadi; hisob float32 da, qismlab: butun matritsani float32 ga o'tkazish xotirani ikki baravar oshirardi."""
    if vectors.dtype == np.float32:
        return (vectors @ queries.T).T
    out = np.empty((len(queries), len(vectors)), np.float32)
    for start in range(0, len(vectors), _BLOCK):
        out[:, start:start + _BLOCK] = (vectors[start:start + _BLOCK].astype(np.float32) @ queries.T).T
    return out


def _key(hit: Hit) -> tuple[str, str, str]:
    return (hit.source, hit.locator or "", hit.text[:80])


_ARTICLE_HEAD = re.compile(r"^(\d[\d.\-¹²³⁴⁵⁶⁷⁸⁹⁰]*-modda)\b", re.MULTILINE)
CODE_BOOST = 0.004  # RRF da ~4 o'rin farqiga teng
LAW_BOOST = 0.002


def _authority(title: str) -> float:
    """Kodeks/Konstitutsiya va qonun natijalari Prezident va hukumat qarorlaridan biroz yuqori: eski qarorlardagi
    stavka va muddatlar (masalan, QQS 20%) kodeksdagi amaldagi qoidadan oldin chiqib qolmasin."""
    lower = title.lower()
    old = re.search(r"\(\d{2}\.\d{2}\.(\d{4})\)", title)
    if old and int(old.group(1)) < 2021 and lower.split(":")[0].endswith(("qarori", "farmoni")):
        return -CODE_BOOST  # 2021-yildan oldingi qaror/farmon: stavkalari kodeks bilan almashgan bo'lishi mumkin
    if ":" not in lower:
        return CODE_BOOST if "kodeks" in lower or "konstitutsiya" in lower else 0.0
    return LAW_BOOST if lower.split(":")[0].endswith("qonuni") else 0.0


def _one_per_article(ranked: list, by_key: dict) -> list:
    """Bir moddaning bir necha bo'lagi (boshi va "davomi") natijalarda joy olmasin: moddaga bitta bo'lak, bor bo'lsa
    modda boshi. Davomi baribir eng yaxshi natijalarga _with_continuation orqali qo'shiladi."""
    chosen: dict[tuple[str, str], int] = {}
    out: list = []
    for key in ranked:
        hit = by_key[key]
        match = _ARTICLE_HEAD.search(hit.text)
        if not match:
            out.append(key)
            continue
        article = (hit.source, match.group(1))
        if article not in chosen:
            chosen[article] = len(out)
            out.append(key)
        elif not _ARTICLE_START.search(by_key[out[chosen[article]]].text) and _ARTICLE_START.search(hit.text):
            out[chosen[article]] = key
    return out


DENSE_RERANKER = "bge-m3-dense-rescore"


def reranker_name() -> str | None:
    """Javobdagi system.reranker: cross-encoder yoqilgan bo'lsa uning nomi, aks holda vektor bilan qayta baholash."""
    if settings.rerank_model:
        return settings.rerank_model
    return f"{DENSE_RERANKER} (blend={settings.dense_rerank_blend:g})" if settings.dense_rerank else None


_TITLE_DATE = re.compile(r"\((\d{2})\.(\d{2})\.(\d{4})\)")
_dates_cache: dict[int, np.ndarray] = {}


def _title_dates(chunks: list[Hit]) -> np.ndarray:
    """Har bir bo'lak hujjatining sarlavhadagi qabul sanasi (YYYYMMDD, sana yo'q bo'lsa 0) — as_of_date filtri uchun."""
    cached = _dates_cache.get(id(chunks))
    if cached is None:
        by_title: dict[str, int] = {}
        out = np.zeros(len(chunks), np.int32)
        for i, chunk in enumerate(chunks):
            value = by_title.get(chunk.title)
            if value is None:
                m = _TITLE_DATE.search(chunk.title)
                value = by_title[chunk.title] = int(m.group(3) + m.group(2) + m.group(1)) if m else 0
            out[i] = value
        _dates_cache.clear()
        _dates_cache[id(chunks)] = cached = out
    return cached


def hybrid_search(question: str | list[str], top_k: int, source: str | None = None,
                  as_of_date: str | None = None, stats: dict | None = None) -> list[Hit]:
    """Bir yoki bir nechta so'rov bo'yicha qidiradi va natijalarni birlashtiradi.
    Birinchi so'rov — foydalanuvchi savoli (yoki uning mustaqil shakli): modda havolasi faqat undan olinadi,
    LLM yozgan qo'shimcha so'rovlarda raqam to'qilgan bo'lishi mumkin. source berilsa, faqat o'sha hujjatdan.
    as_of_date (YYYY-MM-DD) berilsa, shu sanadan keyin qabul qilingan hujjatlar chiqarib tashlanadi.
    score — yakuniy tartib bali; retrieval_score — RRF (0..1), rerank_score — 2-bosqich bali (0..1).
    stats (lug'at) berilsa, unga bosqichlar vaqti va nomzodlar soni yoziladi."""
    queries = [question] if isinstance(question, str) else list(dict.fromkeys(question))
    if vectorstore.is_empty():
        return []
    started = time.perf_counter()
    index, chunks, vectors = _corpus()
    mask = np.fromiter((c.source == source for c in chunks), bool, len(chunks)) if source else None
    if as_of_date:
        limit = int(as_of_date.replace("-", ""))
        dates = _title_dates(chunks)
        allowed = (dates == 0) | (dates <= limit)
        mask = allowed if mask is None else (mask & allowed)

    fused: dict[tuple[str, str, str], float] = {}
    by_key: dict[tuple[str, str, str], Hit] = {}
    position: dict[tuple[str, str, str], int] = {}

    def add(i: int, rank: int) -> None:
        key = _key(chunks[i])
        fused[key] = fused.get(key, 0.0) + 1 / (RRF_K + rank)
        by_key.setdefault(key, chunks[i])
        position.setdefault(key, i)

    t0 = time.perf_counter()
    query_vectors = np.asarray(embeddings.embed_queries(queries), dtype=np.float32)
    t1 = time.perf_counter()
    similarities = _similarities(vectors, query_vectors)
    t2 = time.perf_counter()
    bm25_s = 0.0
    for query, similarity in zip(queries, similarities):
        if mask is not None:
            similarity = np.where(mask, similarity, -np.inf)
        best = np.argpartition(-similarity, CANDIDATES)[:CANDIDATES] if len(similarity) > CANDIDATES else np.arange(len(similarity))
        for rank, i in enumerate(best[np.argsort(-similarity[best])], start=1):
            if mask is not None and not mask[i]:
                break  # tanlangan hujjatning bo'laklari tugadi
            add(int(i), rank)
        b0 = time.perf_counter()
        for rank, i in enumerate(index.top(query, CANDIDATES, mask), start=1):
            add(i, rank)
        bm25_s += time.perf_counter() - b0

    articles = set(_ARTICLE_REF.findall(queries[0]))
    exact = set()
    if articles:
        for i, chunk in enumerate(chunks):
            if mask is not None and not mask[i]:
                continue
            if articles.intersection(_ARTICLE_LINE.findall(chunk.text)):
                key = _key(chunk)
                fused.setdefault(key, 0.0)
                by_key.setdefault(key, chunk)
                position.setdefault(key, i)
                exact.add(key)

    for key in fused:  # kodeks va qonun bir xil darajada mos kelganda eski qaror/farmondan yuqori turadi
        fused[key] += _authority(by_key[key].title)
    ranked = _one_per_article(sorted(fused, key=lambda k: (k in exact, fused[k]), reverse=True), by_key)
    # RRF ning nazariy maksimumi: har bir so'rovda ikkala usulda 1-o'rin (+ kodeks ustunligi)
    rrf_max = len(queries) * 2 / (RRF_K + 1) + CODE_BOOST
    retrieval = {k: max(0.0, min(1.0, fused[k] / rrf_max)) for k in fused}
    first_ms = (time.perf_counter() - started) * 1000
    rerank_started = time.perf_counter()
    score, second = retrieval, None
    n = settings.rerank_candidates
    if settings.rerank_model:
        # Savolda tilga olingan moddalar baribir birinchi qoladi, ular ichida ham tartib reranker'dan
        ranked = [k for k in ranked if k in exact][:n] + [k for k in ranked if k not in exact][:n]
        raw = rerank.scores(queries[0], [by_key[k] for k in ranked])
        second = {k: 1 / (1 + float(np.exp(-s))) for k, s in zip(ranked, raw)}  # logit -> 0..1
        score = second
        ranked.sort(key=lambda k: (k in exact, score[k]), reverse=True)
    elif settings.dense_rerank:
        # Ikkinchi bosqich: nomzodning barcha so'rov variantlariga eng katta kosinus o'xshashligi (bge-m3). RRF faqat
        # o'rinlarni ko'radi; kosinus esa mos kelish darajasini beradi — yaqin o'rinlardagi bo'laklarni ajratadi
        ranked = [k for k in ranked if k in exact][:n] + [k for k in ranked if k not in exact][:n]
        cos = {k: float(similarities[:, position[k]].max()) for k in ranked}
        second = {k: max(0.0, min(1.0, v)) for k, v in cos.items()}
        lo, hi = min(cos.values(), default=0.0), max(cos.values(), default=1.0)
        r_hi = max((retrieval[k] for k in ranked), default=1.0) or 1.0
        blend = settings.dense_rerank_blend
        score = {k: (1 - blend) * retrieval[k] / r_hi + blend * ((cos[k] - lo) / (hi - lo) if hi > lo else 1.0)
                 for k in ranked}
        ranked.sort(key=lambda k: (k in exact, score[k]), reverse=True)
    if stats is not None:
        stats.update(retrieval_ms=round(first_ms), rerank_ms=round((time.perf_counter() - rerank_started) * 1000),
                     candidates=len(fused), queries=len(queries), embed_ms=round((t1 - t0) * 1000),
                     vector_ms=round((t2 - t1) * 1000), bm25_ms=round(bm25_s * 1000))
    hits = [Hit(**{**by_key[k].__dict__, "score": round(score[k], 4), "retrieval_score": round(retrieval[k], 4),
                   "rerank_score": round(second[k], 4) if second is not None else None}) for k in ranked[:top_k]]
    return [_with_continuation(hit, chunks) if n < EXPAND_TOP else hit for n, hit in enumerate(hits)]


_ITEM = re.compile(r"^\s*(?:\d+[\d.]*\)|[a-zа-яʻʼ'’]{1,2}\)|[-—–•])")
_NOTE = re.compile(r"^\(.*(?:tahrir|qo.shil|kiritil|chiqaril|редакци|дополн|изменен)", re.IGNORECASE)
_POINT = re.compile(r"^\s*(\d+)[.)]\s")


def article_body(hit: Hit) -> list[str]:
    """Moddaning to'liq paragraflari (sarlavhasiz): modda boshi bo'lagi va uning davomlaridan. Bo'lak modda davomi
    bo'lsa, shu hujjatdan modda boshi topiladi. Modda bo'lmasa — bo'lakning o'z paragraflari."""
    _, chunks, _ = _corpus()
    target = hit
    cont = _CONTINUATION.search(hit.text)
    if cont and not _ARTICLE_START.search(hit.text):
        for chunk in chunks:
            if chunk.source == hit.source:
                start = _ARTICLE_START.search(chunk.text)
                if start and start.group(1) == cont.group(1):
                    target = chunk
                    break
    full = _with_continuation(target, chunks) if _ARTICLE_START.search(target.text) else target
    return [ln.strip() for ln in split_heading(full.text)[1].split("\n") if ln.strip()]


def part_of(hit: Hit, quote: str) -> str | None:
    """Iqtibos moddaning nechanchi qismida: qism — ro'yxat bandi (1), a), —) bo'lmagan paragraf; band esa o'zidan
    oldingi qismga tegishli. Moddasiz hujjatda (qaror) — raqamli band ("5-band")."""
    body = article_body(hit)
    head = quote.strip()[:120]
    if not head:
        return None
    has_article = bool(_ARTICLE_HEAD.search(hit.text))
    part, point = 0, None
    for line in body:
        if _NOTE.match(line):
            continue
        if has_article:
            if not _ITEM.match(line) or part == 0:
                part += 1
        else:
            m = _POINT.match(line)
            point = m.group(1) if m else point
        if line.startswith(head) or head.startswith(line[:120]):
            if has_article:
                return f"{part}-qism"
            return f"{point}-band" if point else None
    return None
