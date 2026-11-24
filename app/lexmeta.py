"""lex.uz hujjatlari metama'lumoti: amaldagi tahrir sanasi (edition_date), qabul qilingan sana va holat.

Indeksda faqat hujjat matni bor; /v1 javobidagi citations[].edition_date va doc_status uchun bu ma'lumot lex.uz
sahifasining boshidan olinadi (tahrirlar ro'yxati sahifaning dastlabki kilobaytlarida, butun sahifa yuklanmaydi)
va data/lexmeta.db da saqlanadi. Server fonda barcha hujjatlarni asta-sekin yig'adi; javob paytida keshda yo'q
hujjat parallel ravishda (LLM javob yozayotganda) olinadi.
"""
import logging
import re
import sqlite3
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait

import httpx

from .config import settings

log = logging.getLogger("lexmeta")

_db_lock = threading.Lock()
_db = sqlite3.connect(settings.data_dir / "lexmeta.db", check_same_thread=False)
_db.execute(
    "CREATE TABLE IF NOT EXISTS docs (doc_id TEXT PRIMARY KEY, edition_date TEXT, adopted_date TEXT, effective_date TEXT,"
    " status TEXT, ok INTEGER, fetched REAL)"
)
_db.commit()

MAX_BYTES = 400_000  # tahrirlar ro'yxati ~4 KB, "Kuchga kirish sanasi" ~220 KB da; katta kodeks sahifasi 3+ MB
RETRY_FAILED_AFTER = 6 * 3600
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; Qonunnoma-RAG/1.0; +https://qonunnoma.uz)"}
_DATE = r"(\d{2})\.(\d{2})\.(\d{4})"
_ADOPTED = re.compile(r'id="lx_lact_num_top">\s*' + _DATE)
_EFFECTIVE = re.compile(r"Kuchga kirish sanasi</div>\s*<div[^>]*>\s*" + _DATE)
_WARNING = re.compile(r'<div[^>]*class="[^"]*act_warning[^"]*"[^>]*>(.*?)</div>', re.S)
_REPEALED = re.compile(r"kuchini yo|кучини йў|утратил", re.I)
_LEX_NUM = re.compile(r"lex\.uz/(?:[\w-]+/)?docs/(-?\d+)")

_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="lexmeta")
_pending: dict[str, Future] = {}
_pending_lock = threading.Lock()
_client = httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=httpx.Timeout(8.0, connect=4.0))


def lex_number(url: str | None) -> str | None:
    m = _LEX_NUM.search(url or "")
    return m.group(1) if m else None


def _iso(match) -> str | None:
    return f"{match.group(3)}-{match.group(2)}-{match.group(1)}" if match else None


def parse(html: str, number: str, snapshot: str) -> dict:
    """Sahifa boshidan: shu hujjatning tahrir sanalari (ONDATE), qabul va kuchga kirish sanasi, holati."""
    own = re.compile(r"/docs/-?" + re.escape(number.lstrip("-")) + r"\?ONDATE=" + _DATE)
    editions = sorted({_iso(m) for m in own.finditer(html)})
    adopted = _iso(_ADOPTED.search(html))
    effective = _iso(_EFFECTIVE.search(html))
    upto = [d for d in editions if d <= snapshot]
    # Indeksdagi matn — snapshot kunidagi amaldagi tahrir: undan keyingi tahrirlar hisobga olinmaydi
    edition = upto[-1] if upto else (adopted if adopted and adopted <= snapshot else None) or effective
    warning = _WARNING.search(html)
    repealed = bool(warning and _REPEALED.search(re.sub(r"<[^>]+>", " ", warning.group(1))))
    return {"edition_date": edition, "adopted_date": adopted, "effective_date": effective,
            "status": "kuchini yo'qotgan" if repealed else "amalda"}


def _download(url: str) -> str:
    buf = bytearray()
    with _client.stream("GET", url) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            buf += chunk
            if len(buf) >= MAX_BYTES:
                break
    return buf.decode("utf-8", "ignore")


def _store(number: str, data: dict | None) -> None:
    data_ = data or {}
    values = (number, data_.get("edition_date"), data_.get("adopted_date"), data_.get("effective_date"),
              data_.get("status"), int(data is not None), time.time())
    with _db_lock:
        _db.execute("INSERT OR REPLACE INTO docs VALUES (?, ?, ?, ?, ?, ?, ?)", values)
        _db.commit()


def _fetch(number: str, url: str) -> None:
    try:
        data = parse(_download(url), number, settings.lex_snapshot_date)
        _store(number, data if (data["edition_date"] or data["adopted_date"]) else None)
    except Exception as exc:  # tarmoq xatosi javobni yiqitmasin: keyinroq qayta urinamiz
        log.warning("lexmeta %s: %s", url, type(exc).__name__)
        _store(number, None)
    finally:
        with _pending_lock:
            _pending.pop(number, None)


def cached(number: str) -> dict | None:
    with _db_lock:
        row = _db.execute("SELECT edition_date, adopted_date, effective_date, status, ok, fetched FROM docs WHERE doc_id = ?",
                          (number,)).fetchone()
    if not row:
        return None
    edition, adopted, effective, status, ok, fetched = row
    if not ok:
        return {"failed_at": fetched}
    return {"edition_date": edition, "adopted_date": adopted, "effective_date": effective, "status": status}


def _needs_fetch(number: str) -> bool:
    found = cached(number)
    return found is None or ("failed_at" in found and time.time() - found["failed_at"] > RETRY_FAILED_AFTER)


def prefetch(urls) -> list[Future]:
    """Keshda yo'q hujjatlarni fonda olishni boshlaydi (bloklamaydi)."""
    futures = []
    for url in dict.fromkeys(u for u in urls if u):
        number = lex_number(url)
        if not number or not _needs_fetch(number):
            continue
        with _pending_lock:
            future = _pending.get(number)
            if future is None:
                future = _pending[number] = _pool.submit(_fetch, number, url)
        futures.append(future)
    return futures


def lookup(urls, timeout: float = 3.0) -> dict[str, dict]:
    """url -> metama'lumot; keshda yo'qlari uchun timeout soniyagacha kutadi."""
    futures = prefetch(urls)
    if futures:
        wait(futures, timeout=timeout)
    out = {}
    for url in urls:
        number = lex_number(url)
        data = cached(number) if number else None
        if data and "failed_at" not in data:
            out[url] = data
    return out


def _priority(doc: dict) -> int:
    title = (doc.get("title") or "").lower()
    if "kodeks" in title or "konstitutsiya" in title:
        return 0
    return 1 if ":" not in title or title.split(":")[0].endswith("qonuni") else 2


def background_fill(documents: list[dict]) -> None:
    """Barcha hujjatlar metama'lumotini asta-sekin yig'adi (lex.uz ga yuklama bermaslik uchun ketma-ket, pauza bilan)."""
    todo = sorted((d for d in documents if lex_number(d.get("url"))), key=_priority)
    done = 0
    for doc in todo:
        number = lex_number(doc["url"])
        if not _needs_fetch(number):
            continue
        _fetch(number, doc["url"])
        done += 1
        time.sleep(settings.lex_delay_seconds)
    log.info("lexmeta: fon yig'ish tugadi (%d ta yangi)", done)
