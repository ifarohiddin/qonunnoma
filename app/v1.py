"""Tashqi baholash API (/v1): "RAG API — test spetsifikatsiyasi (lex.uz)" talablari.

Test jamoasi 10 tadan savol yuboradi, har bir savolga javob, manbalar (hujjat + modda) va topilgan kontekst
bo'laklarini oladi. Autentifikatsiya: Authorization: Bearer <kalit>:
  - test kalitlari (.env dagi EVAL_API_KEYS) — yuqori limit, natijalar alohida;
  - hammaga ochiq kalit (PUBLIC_API_KEY, /docs da ko'rsatilgan) — limit IP bo'yicha.
"""
import asyncio
import contextvars
import hashlib
import hmac
import json
import re
import sqlite3
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import anthropic
from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse
from openai import APIConnectionError, APITimeoutError, RateLimitError

from . import embeddings, lexmeta, limits, llm, retrieval, vectorstore
from .config import settings
from .numwords import to_digits
from .v1_docs import CONFLICT, ERR, NOT_FOUND, SECURED, BatchRequest, BatchResponse, Health, Meta, Processing, QueryRequest, QueryResponse, body

router = APIRouter(prefix="/v1", tags=["Baholash API (v1)"])

PIPELINE_VERSION = "1.1.0"
MAX_ITEMS = 10
SYNC_SECONDS = 90  # Cloudflare ~100 s dan keyin 524 beradi, shuning uchun 90 s dan oshsa 202 va GET orqali olinadi
LANGUAGES = {"uz-Latn", "uz-Cyrl", "ru"}
RATE_PER_MINUTE = 120  # test kaliti: kamida 1 batch/soniya
TZ = timezone(timedelta(hours=5))
LEXMETA_WAIT = 3.0  # citations uchun lex.uz metama'lumotini kutish chegarasi (LLM javobi bilan parallel boshlanadi)


class Utf8JSON(JSONResponse):
    media_type = "application/json; charset=utf-8"


# Xotira: har bir qidiruv vaqtincha ~130 MB oladi, serverda bo'sh joy kam — bir vaqtda 3 savol
_ITEMS = ThreadPoolExecutor(max_workers=3, thread_name_prefix="v1-item")
_BATCHES = ThreadPoolExecutor(max_workers=2, thread_name_prefix="v1-batch")
_AUX = ThreadPoolExecutor(max_workers=4, thread_name_prefix="v1-aux")  # LLM so'rovni qayta yozishi (tarmoq) parallel

_db_lock = threading.Lock()
_db = sqlite3.connect(settings.data_dir / "v1.db", check_same_thread=False)
_db.execute(
    "CREATE TABLE IF NOT EXISTS batches (batch_id TEXT PRIMARY KEY, run_id TEXT, request_hash TEXT, status TEXT,"
    " response TEXT, created REAL)"
)
if "owner" not in {row[1] for row in _db.execute("PRAGMA table_info(batches)")}:
    _db.execute("ALTER TABLE batches ADD COLUMN owner TEXT")  # eski yozuvlar (NULL) — test kalitlariniki
# Takrorlanuvchanlik: temperature=0 da LLM natijasi (qayta yozilgan so'rov va javob) shu yerda saqlanadi —
# bir xil savol bir xil indeksda bir xil so'rov, manba va javob beradi
_db.execute("CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, value TEXT, created REAL)")
_db.execute("DELETE FROM batches WHERE status = 'processing'")  # qayta ishga tushganda yarim qolganlar qayta hisoblansin
_db.execute("DELETE FROM batches WHERE created < ?", (time.time() - 45 * 86400,))  # natija 30 kundan ko'p saqlanadi
_db.commit()


def _sql(query: str, args: tuple = ()) -> list[tuple]:
    with _db_lock:
        rows = _db.execute(query, args).fetchall()
        _db.commit()
    return rows


def _cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _cache_get(key: str):
    rows = _sql("SELECT value FROM llm_cache WHERE key = ?", (key,))
    return json.loads(rows[0][0]) if rows else None


def _cache_put(key: str, value) -> None:
    _sql("INSERT OR REPLACE INTO llm_cache (key, value, created) VALUES (?, ?, ?)",
         (key, json.dumps(value, ensure_ascii=False), time.time()))


# ---------------------------------------------------------------- yordamchi


def _now() -> datetime:
    return datetime.now(TZ)


def _error(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return Utf8JSON({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


_rate: dict[str, deque] = {}
_daily: dict[str, tuple[str, int]] = {}
_rate_lock = threading.Lock()


def _hit_rate(key: str, per_minute: int) -> int | None:
    """None — ruxsat; aks holda necha soniyadan keyin qayta yuborish mumkin."""
    now = time.monotonic()
    with _rate_lock:
        window = _rate.setdefault(key, deque())
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= per_minute:
            return max(1, int(61 - (now - window[0])))
        window.append(now)
    return None


def _auth(authorization: str | None, request: Request) -> tuple[JSONResponse | None, dict]:
    """(xato javobi yoki None, foydalanuvchi). 401 — kalit yo'q, 403 — kalit noto'g'ri, 429 — limit."""
    public_hint = f" Hammaga ochiq kalit: Bearer {settings.public_api_key} (yoki Authorization sarlavhasisiz)"         if settings.public_api_key else ""
    if not authorization and settings.public_api_key:
        authorization = "Bearer " + settings.public_api_key  # ro'yxatdan o'tmasdan, kalitsiz: ochiq kirish
    if not authorization or not authorization.lower().startswith("bearer "):
        return _error(401, "UNAUTHORIZED", "Authorization: Bearer <API_KEY> sarlavhasi kerak." + public_hint), {}
    token = authorization[7:].strip()
    keys = [k.strip() for k in settings.eval_api_keys.split(",") if k.strip()]
    if any(hmac.compare_digest(token.encode(), k.encode()) for k in keys):
        who = {"public": False, "owner": None, "rate_key": "key:" + hashlib.sha256(token.encode()).hexdigest()}
        per_minute = RATE_PER_MINUTE
    elif settings.public_api_key and hmac.compare_digest(token.encode(), settings.public_api_key.encode()):
        ip = limits.client_ip(request)
        who = {"public": True, "owner": "public", "rate_key": "ip:" + ip, "ip": ip}
        per_minute = settings.public_batches_per_minute
    else:
        return _error(403, "FORBIDDEN", "API kalit noto'g'ri." + public_hint), {}
    wait = _hit_rate(who["rate_key"], per_minute)
    if wait is not None:
        return _error(429, "RATE_LIMITED", f"So'rovlar juda tez: daqiqasiga {per_minute} ta.", {"Retry-After": str(wait)}), who
    return None, who


def _charge_questions(who: dict, count: int) -> JSONResponse | None:
    """Ochiq kalit: IP bo'yicha kunlik savol limiti (LLM xarajati cheklangan)."""
    if not who.get("public"):
        return None
    today = _now().date().isoformat()
    with _rate_lock:
        day, used = _daily.get(who["ip"], (today, 0))
        if day != today:
            used = 0
        if used + count > settings.public_questions_per_day:
            midnight = datetime.combine(_now().date() + timedelta(days=1), datetime.min.time(), TZ)
            wait = int((midnight - _now()).total_seconds()) + 1
            return _error(429, "DAILY_LIMIT", f"Ochiq kalit bilan kuniga {settings.public_questions_per_day} ta savol "
                          f"(bugun: {used}). Ertaga qayta urinib ko'ring yoki test kaliti oling.", {"Retry-After": str(wait)})
        _daily[who["ip"]] = (today, used + count)
    return None


def _stored_id(who: dict, batch_id: str) -> str:
    # Ochiq kalit foydalanuvchilarining batch_id lari test kalitinikidan alohida (bir xil nom to'qnashmaydi)
    return f"public|{batch_id}" if who.get("public") else batch_id


_corpus_info: dict[int, tuple[int, int]] = {}


def _index_stats() -> tuple[int, int]:
    """(hujjatlar soni, bo'laklar soni) — qidiruv indeksidan (u keshlangan)."""
    _, chunks, _ = retrieval._corpus()
    cached = _corpus_info.get(id(chunks))
    if cached is None:
        cached = (len({c.source for c in chunks}), len(chunks))
        _corpus_info.clear()
        _corpus_info[id(chunks)] = cached
    return cached


def _system() -> dict:
    docs, chunks = _index_stats() if not vectorstore.is_empty() else (0, 0)
    return {
        "pipeline_version": PIPELINE_VERSION,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embed_model,
        "reranker": retrieval.reranker_name(),
        "index_version": f"lex-idx-{settings.lex_snapshot_date}-{docs}d-{chunks}c",
        "lex_snapshot_date": settings.lex_snapshot_date,
    }


# ---------------------------------------------------------------- manba maydonlari

NO_ANSWER_TEXT = {
    "uz-Latn": "Bu haqda hujjatlarda ma'lumot topilmadi.",
    "uz-Cyrl": "Бу ҳақда ҳужжатларда маълумот топилмади.",
    "ru": "В документах информация по этому вопросу не найдена.",
}
_REFUSAL = re.compile(
    r"(?:ma'lumot|ma’lumot|maʼlumot|javob|информаци\w*|маълумот|жавоб)[^.!?]{0,80}(?:topilmadi|топилмади|не найден\w*)|"
    r"(?:topilmadi|топилмади)\W*$|"
    r"(?:hujjatlarda|manbalarda|ҳужжатларда|документах)[^.!?]{0,120}(?:yo'q|yo‘q|mavjud emas|йўқ|нет|отсутствует)",
    re.IGNORECASE,
)
_ARTICLE = re.compile(r"^\s*(\d[\d.\-¹²³⁴⁵⁶⁷⁸⁹⁰]*)-modda\b", re.IGNORECASE | re.MULTILINE)
_LEX_ID = re.compile(r"lex\.uz/(?:[\w-]+/)?docs/(-?\d+)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"\w{3,}", re.UNICODE)
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _doc_id(hit) -> str:
    m = _LEX_ID.search(hit.url or "") or _LEX_ID.search(hit.source or "")
    return f"lex:{m.group(1)}" if m else "src:" + hashlib.sha1((hit.source or hit.title).encode()).hexdigest()[:10]


def _doc_type(title: str) -> str:
    head = title.split(":")[0].lower() if ":" in title else title.lower()
    if re.search(r"\bsud|plenum|prokuratur", head) and not re.search(r"vazirlar mahkamasi|prezident", head):
        return "sud"
    if head.endswith("qonuni"):
        return "qonun"
    if head.endswith("farmoni"):
        return "farmon"
    if head.endswith("qarori"):
        return "qaror"
    if "konstitutsiya" in title.lower():
        return "konstitutsiya"
    if "kodeks" in title.lower():
        return "kodeks"
    return "boshqa"


def _article(hit) -> str | None:
    m = _ARTICLE.search(hit.text)
    return f"{m.group(1)}-modda" if m else None


def _chunk_id(hit) -> str:
    art = _article(hit)
    slug = f"art-{art[:-len('-modda')]}" if art else "x"
    return f"{_doc_id(hit)}#{slug}#{hashlib.sha1(hit.text.encode()).hexdigest()[:8]}"


def _quote(hit, answer: str, ref: int) -> str:
    """Javobdagi [ref] gaplariga eng mos paragraf — bo'lakdan so'zma-so'z olinadi (sarlavha qatorlari emas)."""
    wanted = set(_WORD.findall(" ".join(s for s in _SENTENCE.split(answer) if f"[{ref}]" in s).lower()))
    body = retrieval.split_heading(hit.text)[1]
    lines = [ln.strip() for ln in body.split("\n") if len(ln.strip()) > 20] \
        or [ln.strip() for ln in hit.text.split("\n") if len(ln.strip()) > 20]
    best = max(lines, key=lambda ln: len(wanted & set(_WORD.findall(ln.lower()))), default=hit.text.strip())
    return best[:400]


def _context(rank: int, hit, used: bool, with_text: bool) -> dict:
    return {
        "rank": rank,
        "chunk_id": _chunk_id(hit),
        "doc_id": _doc_id(hit),
        "doc_title": hit.title,
        "url": hit.url,
        "article": _article(hit),
        "text": hit.text if with_text else None,
        "retrieval_score": hit.retrieval_score if hit.retrieval_score is not None else hit.score,
        "rerank_score": hit.rerank_score,
        "used_in_answer": used,
    }


def _citation(ref: int, hit, answer: str, meta: dict | None) -> dict:
    quote = _quote(hit, answer, ref)
    try:
        part = retrieval.part_of(hit, quote)
    except Exception:
        part = None
    meta = meta or {}
    edition = meta.get("edition_date")
    return {
        "ref": ref,
        "doc_id": _doc_id(hit),
        "doc_title": hit.title,
        "doc_type": _doc_type(hit.title),
        "url": hit.url,
        "article": _article(hit),
        "part": part,
        # lex.uz dagi tahrir sanasi (snapshot kunidagi amaldagi tahrir); olinmagan bo'lsa — snapshot sanasi
        "edition_date": edition or settings.lex_snapshot_date,
        "edition_date_source": "lex.uz" if edition else "snapshot",
        "doc_status": meta.get("status") or ("amalda" if hit.url and "lex.uz" in hit.url else "noma'lum"),
        "chunk_id": _chunk_id(hit),
        "quote": quote,
    }


# ---------------------------------------------------------------- javobni manbaga bog'lash

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_REF = re.compile(r"\[(\d+)\]")
_PIECES = re.compile(r"((?<=[.!?])\s+|\n+)")


def _num_text(text: str) -> str:
    return re.sub(r"\s+", "", to_digits(re.sub(r"[ʻʼ’‘`]", "'", text.lower())))


def _ground_numbers(text: str, hits: list) -> str:
    """Gapdagi son (muddat, summa, foiz) o'sha gapda keltirilgan manbada bo'lmasa, lekin boshqa topilgan bo'lakda
    bo'lsa — o'sha bo'lak havolasi qo'shiladi: har bir raqamli da'vo uni tasdiqlaydigan manbaga bog'lanadi."""
    contexts = [_num_text(h.text) for h in hits]
    pieces = _PIECES.split(text)
    for i in range(0, len(pieces), 2):
        piece = pieces[i]
        if "|" in piece:  # jadval qatori
            continue
        numbers = set(_NUMBER.findall(_REF.sub("", piece)))
        if not numbers:
            continue
        refs = {int(n) for n in _REF.findall(piece) if 1 <= int(n) <= len(hits)}
        covered = "".join(contexts[r - 1] for r in refs)
        missing = {n for n in numbers if n not in covered and n.replace(",", ".") not in covered}
        if not missing:
            continue
        best, best_count = None, 0
        for j, ctx in enumerate(contexts, start=1):
            if j in refs:
                continue
            count = sum(n in ctx or n.replace(",", ".") in ctx for n in missing)
            if count > best_count:
                best, best_count = j, count
        if best is None:
            continue
        if re.search(r"[.!?]\s*$", piece):
            pieces[i] = re.sub(r"([.!?])(\s*)$", rf"[{best}]\1\2", piece, count=1)
        else:
            pieces[i] = piece.rstrip() + f" [{best}]"
    return "".join(pieces)


def _confidence(no_answer: bool, text: str, cited: list[int], hits: list) -> float:
    """0..1: manbalar savolga qanchalik mos (rerank_score), javob gaplarining qanchasi manbaga bog'langan va
    keltirilgan bo'lak qidiruvda nechanchi o'rinda. Javob topilmasa — eng yaxshi bo'lak qanchalik zaif bo'lsa, shuncha yuqori."""
    def rel(hit) -> float:
        value = hit.rerank_score if hit.rerank_score is not None else (hit.retrieval_score or 0.0)
        return max(0.0, min(1.0, (value - 0.35) / 0.45))

    if no_answer or not cited:
        top = max((rel(h) for h in hits[:5]), default=0.0)
        return round(0.3 + 0.6 * (1 - top), 2)
    sentences = [s for s in _SENTENCE.split(text.strip()) if len(s) > 15]
    coverage = sum(bool(_REF.search(s)) for s in sentences) / max(1, len(sentences))
    relevance = max(rel(hits[n - 1]) for n in cited)
    rank_bonus = 1.0 if min(cited) <= 3 else 0.5
    return round(min(0.99, 0.5 * relevance + 0.3 * coverage + 0.2 * rank_bonus), 2)


# ---------------------------------------------------------------- bitta savol


def _fail(item_id: str, status: str, code: str, message: str, retryable: bool, timing: dict | None = None) -> dict:
    return {
        "id": item_id, "status": status, "answer": None, "answer_language": None, "no_answer": False, "confidence": None,
        "citations": [], "contexts": [], "debug": None, "timing": timing, "usage": None,
        "error": {"code": code, "message": message, "retryable": retryable},
    }


def _llm_error(exc: Exception) -> tuple[str, str, str, bool]:
    if isinstance(exc, (APITimeoutError, anthropic.APITimeoutError)):
        return "timeout", "LLM_TIMEOUT", "LLM javobi vaqtida kelmadi", True
    retryable = isinstance(exc, (RateLimitError, anthropic.RateLimitError, APIConnectionError, anthropic.APIConnectionError)) \
        or getattr(exc, "status_code", 0) >= 500
    return "error", "LLM_ERROR", f"LLM xatosi: {type(exc).__name__}", bool(retryable)


def _detect_language(text: str) -> str:
    """Savol tilini taxminan aniqlaydi (tester `language` bermasa va javob tili auto bo'lsa)."""
    low = text.lower()
    if sum("а" <= ch <= "я" or ch in "ўқғҳё" for ch in low) < len(low) * 0.3:
        return "uz-Latn"
    if re.search(r"[ўқғҳ]", low):
        return "uz-Cyrl"
    return "ru" if re.search(r"[ыэщъё]|\b(что|как|какой|какая|и|в|на|не)\b", low) else "uz-Cyrl"


def _rewrite(question: str) -> tuple[list[str], bool]:
    try:
        return llm.search_queries(question, []), True
    except Exception:  # qayta yozish ishlamasa, savolning o'zi bilan qidiramiz (chatdagi kabi)
        return [], False


def _run_item(item: dict, opts: dict) -> dict:
    started = time.perf_counter()
    item_id, question = item["id"], item["question"].strip()
    usage = {"input_tokens": 0, "output_tokens": 0}
    llm.usage_var.set(usage)

    language = item.get("language")
    if language is not None and language not in LANGUAGES:
        return _fail(item_id, "error", "INVALID_LANGUAGE", f"language: {sorted(LANGUAGES)} dan biri bo'lishi kerak", False)
    if vectorstore.is_empty():
        return _fail(item_id, "error", "INDEX_UNAVAILABLE", "Indeks bo'sh", True)

    deterministic = opts["deterministic"]
    system = _system()
    top_k = opts["top_k"]
    cache_hits = []
    stats: dict = {}
    try:
        rewrite_key = _cache_key("rewrite", settings.llm_model, PIPELINE_VERSION, question)
        rewritten = _cache_get(rewrite_key) if deterministic else None
        rewrite_started = time.perf_counter()
        if rewritten is None:
            # LLM so'rovni qayta yozayotganda (tarmoq, ~1 s) savolning o'z vektori hisoblab qo'yiladi
            future = _AUX.submit(contextvars.copy_context().run, _rewrite, question)
            try:
                embeddings.embed_queries([question])
            except Exception:
                pass
            rewritten, ok = future.result()
            if deterministic and ok:
                _cache_put(rewrite_key, rewritten)
        else:
            cache_hits.append("rewrite")
        rewrite_ms = int((time.perf_counter() - rewrite_started) * 1000)
        queries = [question, *rewritten]
        hits = retrieval.hybrid_search(queries, max(top_k, settings.top_k), as_of_date=opts["as_of_date"], stats=stats)
    except Exception as exc:
        return _fail(item_id, "error", "RETRIEVAL_FAILED", f"Qidiruv xatosi: {type(exc).__name__}", True)
    retrieval_done = time.perf_counter()
    if not hits:
        return _fail(item_id, "error", "RETRIEVAL_FAILED", "Qidiruv natija bermadi", True)

    # lex.uz tahrir sanalari LLM javob yozayotganda parallel olinadi
    lexmeta.prefetch(h.url for h in hits)

    answer_language = opts["answer_language"]
    target = language if answer_language == "auto" else answer_language  # tester tilni aytgan bo'lsa, modelga ham aytamiz
    answer_key = _cache_key("answer", PIPELINE_VERSION, settings.llm_model, system["index_version"], question, target,
                            opts["seed"], [_chunk_id(h) for h in hits])
    generation_started = time.perf_counter()
    text = _cache_get(answer_key) if deterministic else None
    if text is None:
        try:
            text = llm.answer(question, hits, None, language=target)
        except Exception as exc:
            status, code, message, retryable = _llm_error(exc)
            return _fail(item_id, status, code, message, retryable, {"retrieval_ms": int((retrieval_done - started) * 1000)})
        if text == llm.EMPTY_ANSWER:
            return _fail(item_id, "error", "LLM_ERROR", "Model bo'sh javob qaytardi", True,
                         {"retrieval_ms": int((retrieval_done - started) * 1000)})
        if deterministic:
            _cache_put(answer_key, text)
    else:
        cache_hits.append("answer")
    generation_ms = int((time.perf_counter() - generation_started) * 1000)

    raw_answer = text
    cited = sorted(n for n in llm.cited_numbers(text) if 1 <= n <= len(hits))
    # Javob "ma'lumot topilmadi" deb boshlansa (model kontekstdan bir parchani keltirib bo'lsa ham), bu rad etishdir
    no_answer = not cited or bool(_REFUSAL.search(re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]))
    if no_answer:  # manbasiz javob asoslanmagan hisoblanadi: o'ylab topilgan qo'shimcha gaplar o'rniga qisqa standart javob
        text, cited = NO_ANSWER_TEXT[target or _detect_language(question)], []
    else:
        text = _ground_numbers(text, hits)
        cited = sorted(n for n in llm.cited_numbers(text) if 1 <= n <= len(hits))
    shown = min(len(hits), max(top_k, max(cited, default=0)))  # keltirilgan bo'lak har doim contexts ichida bo'ladi
    contexts = [_context(n, hit, n in cited, opts["return_contexts"]) for n, hit in enumerate(hits[:shown], start=1)]
    meta = lexmeta.lookup([hits[n - 1].url for n in cited], timeout=LEXMETA_WAIT) if cited else {}
    citations = [_citation(n, hits[n - 1], text, meta.get(hits[n - 1].url)) for n in cited]
    total_ms = int((time.perf_counter() - started) * 1000)
    return {
        "id": item_id,
        "status": "no_answer" if no_answer else "ok",
        "answer": text,
        "answer_language": _detect_language(text),  # javobning haqiqiy tili (so'ralgani emas)
        "no_answer": no_answer,
        "confidence": _confidence(no_answer, text, cited, hits),
        "citations": citations,
        "contexts": contexts,
        "debug": {
            "rewritten_query": " | ".join(rewritten),
            "queries": list(dict.fromkeys(queries)),
            "retrieved_total": stats.get("candidates", len(hits)),
            "raw_answer": raw_answer if raw_answer != text else None,
            "as_of_date_applied": bool(opts["as_of_date"]),
            "deterministic": deterministic,
            "seed": opts["seed"],
            "cache": cache_hits,
            "rewrite_ms": rewrite_ms,
            "search_ms": {k: stats.get(k) for k in ("embed_ms", "vector_ms", "bm25_ms", "rerank_ms")},
        } if opts["return_debug"] else None,
        "timing": {
            "retrieval_ms": int((retrieval_done - started) * 1000) - stats.get("rerank_ms", 0),
            "rerank_ms": stats.get("rerank_ms"),
            "generation_ms": generation_ms,
            "total_ms": total_ms,
        },
        "usage": usage,
        "error": None,
    }


# ---------------------------------------------------------------- so'rovni tekshirish


def _options(raw) -> tuple[dict | None, str | None]:
    if raw is not None and not isinstance(raw, dict):
        return None, "options JSON obyekt bo'lishi kerak"
    raw = raw or {}
    top_k = raw.get("top_k", 5)
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 20:
        return None, "options.top_k 1–20 oralig'ida butun son bo'lishi kerak"
    language = raw.get("answer_language", "auto")
    if language != "auto" and language not in LANGUAGES:
        return None, "options.answer_language: auto, uz-Latn, uz-Cyrl yoki ru"
    temperature = raw.get("temperature", 0)
    if temperature is not None and (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                                    or not 0 <= temperature <= 2):
        return None, "options.temperature 0–2 oralig'ida son bo'lishi kerak"
    seed = raw.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        return None, "options.seed butun son bo'lishi kerak"
    as_of = raw.get("as_of_date")
    if as_of is not None:
        try:
            if not isinstance(as_of, str) or not _DATE.match(as_of):
                raise ValueError
            date.fromisoformat(as_of)
        except ValueError:
            return None, "options.as_of_date YYYY-MM-DD formatida bo'lishi kerak"
    return {
        "top_k": top_k,
        "return_contexts": bool(raw.get("return_contexts", True)),
        "return_debug": bool(raw.get("return_debug", False)),
        "answer_language": language,
        "deterministic": not temperature,  # 0 yoki null — bir xil savolga bir xil natija (kesh)
        "temperature": temperature,
        "seed": seed,
        "as_of_date": as_of,
    }, None


def _validate(body) -> tuple[dict | None, str | None]:
    if not isinstance(body, dict):
        return None, "So'rov JSON obyekt bo'lishi kerak"
    for key in ("run_id", "batch_id"):
        if not isinstance(body.get(key), str) or not body[key].strip():
            return None, f"{key} (string) majburiy"
        if len(body[key]) > 200:
            return None, f"{key} 200 belgidan oshmasligi kerak"
    for key in ("batch_index", "total_batches"):
        value = body.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            return None, f"{key} musbat butun son bo'lishi kerak"
    items = body.get("items")
    if not isinstance(items, list) or not items:
        return None, "items: kamida 1 ta savol"
    if len(items) > MAX_ITEMS:
        return None, f"items: {MAX_ITEMS} tadan ko'p bo'lmasligi kerak (yuborildi: {len(items)})"
    seen = set()
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            return None, "Har bir savolda id (string) bo'lishi kerak"
        if item["id"] in seen:
            return None, f"Takroriy id: {item['id']}"
        seen.add(item["id"])
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            return None, f"{item['id']}: question bo'sh"
        if len(question) > 2000:
            return None, f"{item['id']}: question 2000 belgidan oshmasligi kerak"
    opts, problem = _options(body.get("options"))
    if problem:
        return None, problem
    return opts, None


async def _json_body(request: Request):
    try:
        return json.loads((await request.body()).decode("utf-8")), None
    except (ValueError, UnicodeDecodeError):
        return None, _error(400, "INVALID_REQUEST", "Tanasi to'g'ri JSON (UTF-8) emas.")


# ---------------------------------------------------------------- batch


def _process(body: dict, opts: dict, received: datetime) -> dict:
    started = time.perf_counter()
    futures = [_ITEMS.submit(_run_item, item, opts) for item in body["items"]]
    results = []
    for item, future in zip(body["items"], futures):
        try:
            results.append(future.result())
        except Exception as exc:  # bitta savoldagi kutilmagan xato butun batchni yiqitmasin
            results.append(_fail(item["id"], "error", "LLM_ERROR", f"Ichki xato: {type(exc).__name__}", True))
    done = _now()
    count = lambda s: sum(r["status"] == s for r in results)  # noqa: E731
    return {
        "run_id": body["run_id"],
        "batch_id": body["batch_id"],
        "status": "completed",
        "system": _system(),
        "timing": {
            "received_at": received.isoformat(timespec="seconds"),
            "completed_at": done.isoformat(timespec="seconds"),
            "total_ms": int((time.perf_counter() - started) * 1000),
        },
        "summary": {
            "total": len(results), "ok": count("ok"), "no_answer": count("no_answer"),
            "error": count("error") + count("timeout"), "timeout": count("timeout"),
        },
        "results": results,
    }


def _job(body: dict, opts: dict, received: datetime, stored_id: str) -> dict:
    try:
        response = _process(body, opts, received)
        status = "completed"
    except Exception as exc:
        response = {"run_id": body["run_id"], "batch_id": body["batch_id"], "status": "failed",
                    "error": {"code": "INTERNAL", "message": type(exc).__name__, "retryable": True}}
        status = "failed"
    _sql("UPDATE batches SET status = ?, response = ? WHERE batch_id = ?",
         (status, json.dumps(response, ensure_ascii=False), stored_id))
    return response


@router.get("/health", summary="Servis ishlayaptimi", response_model=Health)
def health():
    """Servis ishlayaptimi (kalit shart emas). `index_ready` — qidiruv indeksi yuklanganmi."""
    return Utf8JSON({"status": "ok", "time": _now().isoformat(timespec="seconds"), "index_ready": not vectorstore.is_empty(),
                     "pipeline_version": PIPELINE_VERSION})


@router.get("/meta", summary="Model, embedding, indeks versiyasi va lex.uz snapshot sanasi",
            responses={200: {"model": Meta}, 401: ERR[401], 403: ERR[403], 429: ERR[429]}, openapi_extra=SECURED)
def meta(request: Request, authorization: str | None = Header(default=None)):
    """Tizim versiyalari va imkoniyatlari: model, embedding, indeks, lex.uz snapshot sanasi."""
    denied, who = _auth(authorization, request)
    if denied is not None:
        return denied
    return Utf8JSON({
        "system": _system(),
        "limits": {"max_items_per_batch": MAX_ITEMS, "sync_timeout_seconds": SYNC_SECONDS,
                   "rate_limit_batches_per_minute": settings.public_batches_per_minute if who["public"] else RATE_PER_MINUTE,
                   "questions_per_day": settings.public_questions_per_day if who["public"] else None,
                   "batch_retention_days": 30, "key_type": "public" if who["public"] else "test"},
        "capabilities": {
            "temperature": True, "seed": True, "as_of_date": True, "idempotent_batch_id": True,
            "async_mode": True, "languages": sorted(LANGUAGES), "reranker": retrieval.reranker_name(),
        },
        "notes": {
            "determinism": "temperature=0 (standart) da qayta yozilgan so'rov va javob indeks versiyasi, savol, javob tili "
                           "va seed bo'yicha saqlanadi: bir xil savol bir xil indeksda bir xil manba va javobni qaytaradi. "
                           "Boshqa seed — yangi generatsiya; temperature>0 — keshsiz.",
            "chunking": "Modda bo'yicha: har modda alohida bo'lak (uzun moddalar bir nechta bo'lak, boshlanishi modda sarlavhasi).",
            "documents": "Faqat lex.uz dagi amaldagi hujjatlar indekslangan; kuchini yo'qotganlari olinmagan.",
            "edition_date": "lex.uz dagi shu hujjat tahrirlari ichidan snapshot sanasigacha bo'lgan eng so'nggisi "
                            "(edition_date_source=lex.uz); vaqtincha olinmasa — snapshot sanasi (edition_date_source=snapshot).",
            "part": "Modda qismi: ro'yxat bandi bo'lmagan paragraf tartib raqami (iqtibos joylashgan qism).",
            "as_of_date": "Shu sanadan keyin qabul qilingan hujjatlar qidiruvdan chiqariladi; matn — snapshotdagi amaldagi tahrir.",
            "chunk_id": "doc_id + modda raqami + bo'lak matni xeshi: matn o'zgarmasa barqaror.",
            "scores": "retrieval_score — RRF (vektor + BM25), 0..1; rerank_score — bge-m3 kosinus o'xshashligi (0..1); "
                      "tartib — ikkalasining aralashmasi.",
            "confidence": "0..1: manba mosligi, gaplarning manbaga bog'langanligi va keltirilgan bo'lak o'rni asosida.",
            "contexts": "Kamida options.top_k ta; javobda keltirilgan bo'lak top_k dan keyinda bo'lsa, u ham qo'shiladi.",
        },
    })


@router.post("/rag/batch", summary="1–10 savolni yuborish va javoblarni olish",
             responses={200: {"model": BatchResponse, "description": "Batch qayta ishlandi (ba'zi savollarda xato bo'lishi mumkin)"},
                        202: {"model": Processing, "description": "Async: qabul qilindi, natijani GET bilan oling"},
                        409: CONFLICT, **ERR},
             openapi_extra={**SECURED, **body(BatchRequest)})
async def batch(request: Request, authorization: str | None = Header(default=None)):
    """1–10 savolni yuboradi. Javob 90 s ichida tayyor bo'lmasa 202 qaytadi va natija GET orqali olinadi."""
    denied, who = _auth(authorization, request)
    if denied is not None:
        return denied
    body, bad = await _json_body(request)
    if bad is not None:
        return bad
    opts, problem = _validate(body)
    if problem:
        return _error(400, "INVALID_REQUEST", problem)

    stored_id = _stored_id(who, body["batch_id"])
    request_hash = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    existing = _sql("SELECT request_hash, status, response FROM batches WHERE batch_id = ?", (stored_id,))
    if existing:
        stored_hash, status, response = existing[0]
        if stored_hash != request_hash:
            return _error(409, "BATCH_ID_CONFLICT", "Bu batch_id boshqa mazmun bilan yuborilgan; yangi batch_id ishlating.")
        if status == "processing":
            return Utf8JSON({"batch_id": body["batch_id"], "status": "processing"}, status_code=202)
        return Utf8JSON(json.loads(response))
    if (limited := _charge_questions(who, len(body["items"]))) is not None:
        return limited

    _sql("INSERT INTO batches (batch_id, run_id, request_hash, status, response, created, owner) VALUES (?, ?, ?, 'processing', NULL, ?, ?)",
         (stored_id, body["run_id"], request_hash, time.time(), who["owner"]))
    future = asyncio.wrap_future(_BATCHES.submit(_job, body, opts, _now(), stored_id))
    done, _ = await asyncio.wait({future}, timeout=SYNC_SECONDS)  # wait_for emas: u ishni bekor qilib yuborardi
    if not done:
        return Utf8JSON({"batch_id": body["batch_id"], "status": "processing"}, status_code=202)
    return Utf8JSON(future.result())


@router.get("/rag/batch/{batch_id}", summary="Batch natijasini qayta olish (async yoki qayta tekshirish)",
            responses={200: {"model": BatchResponse}, 202: {"model": Processing}, 404: NOT_FOUND,
                       401: ERR[401], 403: ERR[403], 429: ERR[429]}, openapi_extra=SECURED)
def batch_result(batch_id: str, request: Request, authorization: str | None = Header(default=None)):
    """Saqlangan batch natijasi (async rejim yoki qayta tekshirish). Natija 30 kun saqlanadi."""
    denied, who = _auth(authorization, request)
    if denied is not None:
        return denied
    rows = _sql("SELECT status, response FROM batches WHERE batch_id = ?", (_stored_id(who, batch_id),))
    if not rows:
        return _error(404, "NOT_FOUND", "Bunday batch_id topilmadi.")
    status, response = rows[0]
    if status == "processing":
        return Utf8JSON({"batch_id": batch_id, "status": "processing"}, status_code=202)
    return Utf8JSON(json.loads(response))


@router.post("/rag/query", summary="Bitta savol (debug uchun)",
             responses={200: {"model": QueryResponse}, **ERR}, openapi_extra={**SECURED, **body(QueryRequest)})
async def query(request: Request, authorization: str | None = Header(default=None)):
    """Bitta savol (debug uchun): {"question": "...", "language": "uz-Latn", "options": {...}}."""
    denied, who = _auth(authorization, request)
    if denied is not None:
        return denied
    body, bad = await _json_body(request)
    if bad is not None:
        return bad
    if not isinstance(body, dict):
        return _error(400, "INVALID_REQUEST", "So'rov JSON obyekt bo'lishi kerak")
    wrapped = {"run_id": "query", "batch_id": "query", "items": [{
        "id": "q", "question": body.get("question"), "language": body.get("language")}], "options": body.get("options")}
    opts, problem = _validate(wrapped)
    if problem:
        return _error(400, "INVALID_REQUEST", problem)
    if (limited := _charge_questions(who, 1)) is not None:
        return limited
    opts["return_debug"] = bool((body.get("options") or {}).get("return_debug", True))
    result = await asyncio.get_running_loop().run_in_executor(_ITEMS, _run_item, wrapped["items"][0], opts)
    return Utf8JSON({"system": _system(), "result": result})
