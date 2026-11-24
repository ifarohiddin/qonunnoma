"""Ochiq API hujjatlari: https://qonunnoma.uz/docs (Swagger) va /openapi.json — faqat /v1 baholash API.

Admin endpointlari (hujjat yuklash/o'chirish va h.k.) bu sxemaga kirmaydi; to'liq sxema avvalgidek faqat admin panelda
(/admin/api/openapi.json). Modellar faqat hujjat uchun: /v1 so'rovni o'zi tekshiradi va spetsifikatsiyadagi 400 xatosini qaytaradi.
"""
import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .config import settings

Lang = Literal["uz-Latn", "uz-Cyrl", "ru"]
# Haqiqiy javoblardan olingan misollar (jonli /v1/rag/query va /v1/meta, 2026-11-19)
EX = json.loads((Path(__file__).with_name("v1_examples.json")).read_text(encoding="utf-8"))
ex = lambda value: ConfigDict(json_schema_extra={"example": value})  # noqa: E731


# ---------------------------------------------------------------- so'rov
class Options(BaseModel):
    top_k: int = Field(5, ge=1, le=20, description="Nechta kontekst bo'lagi qaytarilsin (keltirilgan bo'lak top_k dan keyin bo'lsa, u ham qo'shiladi)")
    return_contexts: bool = Field(True, description="Topilgan bo'laklar to'liq matni bilan qaytsinmi")
    return_debug: bool = Field(False, description="Qayta yozilgan so'rov va qidiruv ma'lumotlari")
    temperature: float | None = Field(0, ge=0, le=2, description="0 (standart) — takrorlanuvchan: bir xil savol bir xil indeksda bir xil manba va javob (natija saqlanadi); >0 — har safar yangi generatsiya")
    seed: int | None = Field(None, description="Takrorlanuvchanlik kaliti: bir xil seed — bir xil natija, boshqa seed — yangi generatsiya")
    as_of_date: str | None = Field(None, description="YYYY-MM-DD: shu sanadan keyin qabul qilingan hujjatlar qidiruvdan chiqariladi")
    answer_language: Literal["auto", "uz-Latn", "uz-Cyrl", "ru"] = Field("auto", description="auto — savol tilida")


class Item(BaseModel):
    id: str = Field(..., description="Batch ichida unikal (q001–q100)", examples=["q001"])
    question: str = Field(..., min_length=1, max_length=2000)
    language: Lang | None = Field(None, description="Ko'rsatilmasa avtomatik aniqlanadi")


class BatchRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "run_id": "eval-2026-11-03",
        "batch_id": "eval-2026-11-03-b01",
        "batch_index": 1,
        "total_batches": 10,
        "options": {"top_k": 5, "return_contexts": True, "return_debug": True, "temperature": 0, "seed": 42,
                    "as_of_date": "2026-11-01", "answer_language": "auto"},
        "items": [
            {"id": "q001", "question": "Yillik asosiy mehnat ta'tilining eng kam muddati qancha?", "language": "uz-Latn"},
            {"id": "q002", "question": "Какой срок исковой давности установлен Гражданским кодексом?", "language": "ru"},
        ],
    }})
    run_id: str = Field(..., description="Butun 100 savollik test sessiyasi ID si")
    batch_id: str = Field(..., description="Unikal; idempotentlik kaliti")
    batch_index: int | None = Field(None, description="1–10 (log va monitoring uchun)")
    total_batches: int | None = Field(None, description="10")
    options: Options | None = None
    items: list[Item] = Field(..., min_length=1, max_length=10, description="1–10 ta savol; 10 dan ko'p bo'lsa 400")


class QueryRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "question": "Yillik asosiy mehnat ta'tilining eng kam muddati qancha?", "language": "uz-Latn", "options": {"top_k": 5}}})
    question: str = Field(..., min_length=1, max_length=2000)
    language: Lang | None = None
    options: Options | None = None


# ---------------------------------------------------------------- javob
class Citation(BaseModel):
    ref: int = Field(..., description="Javobdagi [n] havola raqami")
    doc_id: str = Field(..., description="lex.uz hujjat raqamiga barqaror bog'langan: lex:<id>", examples=["lex:-6257288"])
    doc_title: str
    doc_type: str = Field(..., description="kodeks | qonun | farmon | qaror | sud | konstitutsiya | boshqa")
    url: str | None
    article: str | None = Field(None, examples=["217-modda"])
    part: str | None = Field(None, description="Modda qismi (\"2-qism\"): iqtibos joylashgan paragraf; moddasiz hujjatda band (\"5-band\")", examples=["1-qism"])
    edition_date: str = Field(..., description="Hujjatning lex.uz dagi tahrir sanasi (snapshot kunidagi amaldagi tahrir), YYYY-MM-DD", examples=["2026-09-12"])
    edition_date_source: Literal["lex.uz", "snapshot"] = Field("lex.uz", description="lex.uz — hujjat sahifasidan; snapshot — vaqtincha olinmadi, lex_snapshot_date qo'yildi")
    doc_status: str = Field(..., description="amalda | kuchini yo'qotgan (lex.uz holati)")
    chunk_id: str = Field(..., description="Har doim contexts[].chunk_id ichida bo'ladi")
    quote: str = Field(..., description="Bo'lakdan so'zma-so'z olingan parcha")


class Context(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    doc_title: str
    url: str | None
    article: str | None
    text: str | None = Field(None, description="return_contexts=false bo'lsa null")
    retrieval_score: float = Field(..., description="1-bosqich: RRF (vektor + BM25), 0..1")
    rerank_score: float | None = Field(None, description="2-bosqich: reranker bali (bge-m3 kosinus o'xshashligi), 0..1")
    used_in_answer: bool


class ItemError(BaseModel):
    code: str = Field(..., description="RETRIEVAL_FAILED | INDEX_UNAVAILABLE | LLM_TIMEOUT | LLM_ERROR | CONTEXT_TOO_LONG | INVALID_LANGUAGE")
    message: str
    retryable: bool


class ItemTiming(BaseModel):
    retrieval_ms: int | None = None
    rerank_ms: int | None = None
    generation_ms: int | None = None
    total_ms: int | None = None


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class Debug(BaseModel):
    rewritten_query: str = Field(..., description="LLM qonun tiliga o'girgan qidiruv so'rovlari (| bilan)")
    queries: list[str] = Field(..., description="Qidiruvda ishlatilgan barcha so'rovlar (savolning o'zi + qayta yozilganlar)")
    retrieved_total: int = Field(..., description="Birlashtirishdagi nomzod bo'laklar soni")
    raw_answer: str | None = Field(None, description="Modelning asl matni (javob o'zgartirilgan bo'lsa, masalan no_answer)")
    as_of_date_applied: bool
    deterministic: bool = Field(..., description="temperature=0: natija saqlanadi va takrorlanadi")
    seed: int | None
    cache: list[str] = Field(..., description="Saqlangan natijadan olingan bosqichlar: rewrite, answer")
    rewrite_ms: int
    search_ms: dict = Field(default_factory=dict, description="Qidiruv bosqichlari vaqti: embed, vector, bm25, rerank (ms)")


class Result(BaseModel):
    model_config = ex(EX["result"])
    id: str
    status: Literal["ok", "no_answer", "error", "timeout"]
    answer: str | None
    answer_language: str | None
    no_answer: bool = Field(..., description="Qonunda javob topilmasa true (to'qilgan javob yo'q)")
    confidence: float | None = Field(None, description="0..1: manba mosligi, gaplarning manbaga bog'langanligi va manba o'rni (xato bo'lsa null)")
    citations: list[Citation]
    contexts: list[Context]
    debug: Debug | None = None
    timing: ItemTiming | None = None
    usage: Usage | None = None
    error: ItemError | None = None


class SystemInfo(BaseModel):
    model_config = ex(EX["system"])
    pipeline_version: str
    llm_model: str
    embedding_model: str
    reranker: str | None
    index_version: str
    lex_snapshot_date: str


class BatchTiming(BaseModel):
    received_at: str
    completed_at: str
    total_ms: int


class Summary(BaseModel):
    total: int
    ok: int
    no_answer: int
    error: int
    timeout: int


class BatchResponse(BaseModel):
    model_config = ex(EX["batch"])
    run_id: str
    batch_id: str
    status: Literal["completed", "failed"]
    system: SystemInfo
    timing: BatchTiming
    summary: Summary
    results: list[Result] = Field(..., description="items soniga teng; har bir id bir marta")


class Processing(BaseModel):
    model_config = ex({"batch_id": "eval-2026-11-03-b01", "status": "processing"})
    batch_id: str
    status: Literal["processing"]


class ErrorBody(BaseModel):
    code: str = Field(..., examples=["INVALID_REQUEST"])
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class Meta(BaseModel):
    model_config = ex(EX["meta"])
    system: SystemInfo
    limits: dict
    capabilities: dict
    notes: dict


class Health(BaseModel):
    model_config = ex({"status": "ok", "time": "2026-11-20T16:05:00+05:00", "index_ready": True, "pipeline_version": "1.1.0"})
    status: str
    time: str
    index_ready: bool
    pipeline_version: str


class QueryResponse(BaseModel):
    model_config = ex(EX["query"])
    system: SystemInfo
    result: Result


# endpoint dekoratorlari uchun tayyor javob tavsiflari
def err(description: str, code: str, message: str) -> dict:
    return {"model": ErrorResponse, "description": description,
            "content": {"application/json": {"example": {"error": {"code": code, "message": message}}}}}


ERR = {
    400: err("Validatsiya: 10 dan ko'p savol, takroriy id, bo'sh question", "INVALID_REQUEST", "items: 10 tadan ko'p bo'lmasligi kerak (yuborildi: 11)"),
    401: err("Authorization: Bearer <API_KEY> yo'q", "UNAUTHORIZED", "Authorization: Bearer <API_KEY> sarlavhasi kerak. Hammaga ochiq kalit: Bearer qonunnoma-public"),
    403: err("API kalit noto'g'ri", "FORBIDDEN", "API kalit noto'g'ri. Hammaga ochiq kalit: Bearer qonunnoma-public"),
    429: err("Rate limit (Retry-After sarlavhasidagi soniyadan keyin qayta yuboring) yoki ochiq kalitning kunlik savol limiti", "RATE_LIMITED", "So'rovlar juda tez: daqiqasiga 10 ta."),
}
CONFLICT = err("Shu batch_id boshqa mazmun bilan yuborilgan", "BATCH_ID_CONFLICT", "Bu batch_id boshqa mazmun bilan yuborilgan; yangi batch_id ishlating.")
NOT_FOUND = err("batch_id topilmadi", "NOT_FOUND", "Bunday batch_id topilmadi.")
SECURED = {"security": [{"bearerAuth": []}, {}]}  # kalit ixtiyoriy: kalitsiz — ochiq kirish


def body(model: type[BaseModel]) -> dict:
    return {"requestBody": {"required": True, "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{model.__name__}"}}}}}


def _add_components(schema: dict) -> dict:
    comps = schema.setdefault("components", {})
    schemas = comps.setdefault("schemas", {})
    for model in (BatchRequest, QueryRequest):
        s = model.model_json_schema(ref_template="#/components/schemas/{model}")
        schemas.update(s.pop("$defs", {}))
        schemas[model.__name__] = s
    # Authorization sarlavhasi security sxemasi orqali beriladi; 422 bu API'da qaytmaydi (validatsiya xatosi — 400)
    for path, ops in schema.get("paths", {}).items():
        if not path.startswith("/v1/"):
            continue
        for op in ops.values():
            op["parameters"] = [p for p in op.get("parameters", []) if p.get("name", "").lower() != "authorization"]
            if not op["parameters"]:
                op.pop("parameters")
            op.get("responses", {}).pop("422", None)
    text = str(schema.get("paths", {}))
    for name in ("HTTPValidationError", "ValidationError"):
        if f"/{name}'" not in text and name in schemas and not any(f"/{name}'" in str(v) for k, v in schemas.items() if k != name):
            schemas.pop(name)
    # FastAPI sxema yasashda misollardagi null maydonlarni tashlab yuboradi (part, edition_date, confidence, error...),
    # API esa ularni null bilan qaytaradi — misollarni sxema tayyor bo'lgach asl holida qo'yamiz
    for name, key in (("Result", "result"), ("SystemInfo", "system"), ("BatchResponse", "batch"), ("QueryResponse", "query"), ("Meta", "meta")):
        if name in schemas:
            schemas[name]["example"] = EX[key]
    comps.setdefault("securitySchemes", {})["bearerAuth"] = {
        "type": "http", "scheme": "bearer", "description": "`Authorization: Bearer <API_KEY>`. Hammaga ochiq kalit: `" + settings.public_api_key + "`"}
    return schema


def _description() -> str:
    key = settings.public_api_key
    public = f"""
### Hammaga ochiq kirish

Ro'yxatdan o'tish ham, API kalit ham **shart emas**: `Authorization` sarlavhasisiz yuborilgan so'rov ochiq kirish
hisoblanadi (ochiq kalit `{key}` ni yuborsangiz ham natija bir xil). Bu sahifada istalgan endpointni
**Try it out → Execute** bilan darhol sinash mumkin.
Ochiq kirish limiti IP bo'yicha: daqiqasiga {settings.public_batches_per_minute} so'rov, kuniga {settings.public_questions_per_day} savol.
Test jamoasi uchun alohida kalit beriladi (daqiqasiga 120 batch, alohida natijalar).

```bash
curl -s https://qonunnoma.uz/v1/rag/query \\
  -H "Content-Type: application/json; charset=utf-8" \\
  -d '{{"question": "Yillik asosiy mehnat taʼtilining eng kam muddati qancha?"}}'
```

```python
import requests
r = requests.post("https://qonunnoma.uz/v1/rag/batch", timeout=130, json={{"run_id": "demo", "batch_id": "demo-b01", "items": [
        {{"id": "q001", "question": "Yillik asosiy mehnat ta'tilining eng kam muddati qancha?"}},
        {{"id": "q002", "question": "Какой срок исковой давности установлен Гражданским кодексом?"}}]}})
print(r.json()["results"][0]["answer"])
```
Brauzerdan (boshqa saytdan) chaqirish ham mumkin: `/v1/*` uchun CORS ochiq.
""" if key else ""
    return f"""
lex.uz qonunchiligi bo'yicha RAG API (spetsifikatsiya: «RAG API — test spetsifikatsiyasi (lex.uz)»).

**Base URL:** `https://qonunnoma.uz` · **Autentifikatsiya:** `Authorization: Bearer <API_KEY>`
{public}
### Qoidalar

**Test ssenariysi:** 100 savol 10 ta batch qilib ketma-ket yuboriladi (`b01` → `b10`). Har bir savol uchun javob,
lex.uz manbalari (hujjat + modda + qism, tahrir sanasi, holati, iqtibos — `citations`) va topilgan kontekst bo'laklari
(`contexts`, `retrieval_score` va `rerank_score` bilan) qaytadi.

| Qoida | Qiymat |
|---|---|
| Bitta batch | 1–10 savol (11 ta → `400`) |
| Sinxron kutish | ≤ 90 s; oshsa `202` va `GET /v1/rag/batch/{{batch_id}}` |
| Idempotentlik | bir xil `batch_id` → saqlangan natija; boshqa mazmun → `409` |
| Takrorlanuvchanlik | `temperature: 0` (standart) + `seed` → bir xil savolga bir xil manba va javob |
| `as_of_date` | shu sanadan keyin qabul qilingan hujjatlar qidiruvdan chiqariladi |
| Rate limit | test kaliti 120 batch/daqiqa; oshsa `429` + `Retry-After` |
| Natija saqlanadi | 30 kun |
| Tillar | uz-Latn, uz-Cyrl, ru (`oʻ`, `gʻ`, `ʼ` belgilari o'zgarmaydi) |

Bitta savoldagi xato batchni yiqitmaydi: batch `200`, xato o'sha savolning `status` va `error` maydonida
(`RETRIEVAL_FAILED`, `INDEX_UNAVAILABLE`, `LLM_TIMEOUT`, `LLM_ERROR`, `INVALID_LANGUAGE`).
Javobdagi `[n]` havolalari `citations[].ref` ga mos; har bir `citations[].chunk_id` `contexts` ichida bor.
"""


router = APIRouter()
_public: dict | None = None


def install(app: FastAPI) -> None:
    """To'liq sxemaga (admin panel) ham hujjat modellarini qo'shadi va ochiq /docs, /openapi.json ni ulaydi."""
    original = app.openapi

    def full_openapi():
        if not app.openapi_schema:
            app.openapi_schema = _add_components(original())
        return app.openapi_schema

    app.openapi = full_openapi

    @router.get("/openapi.json", include_in_schema=False)
    def public_openapi():
        global _public
        if _public is None:
            # faqat /v1 router'idan alohida ilova: admin endpointlari va ularning modellari sxemaga tushmaydi
            from . import v1
            only = FastAPI(title="Qonunnoma RAG API", version="1.1.0", description=_description(),
                           servers=[{"url": "https://qonunnoma.uz"}], docs_url=None, redoc_url=None, openapi_url=None,
                           openapi_tags=[{"name": "Baholash API (v1)", "description": "Batch savol-javob, natija, meta va holat"}])
            only.include_router(v1.router)
            _public = _add_components(only.openapi())
        return JSONResponse(_public)

    @router.get("/docs", include_in_schema=False)
    def docs() -> HTMLResponse:
        # Swagger UI: ochiq kalit avtomatik qo'yiladi — "Try it out" kalitsiz ham darhol ishlaydi
        key = json.dumps(settings.public_api_key)
        html = f"""<!DOCTYPE html>
<html lang="uz">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Qonunnoma RAG API — hujjatlar</title>
<link rel="shortcut icon" href="/static/favicon-32.png">
<link rel="stylesheet" href="/static/vendor/swagger/swagger-ui.css">
</head>
<body>
<div id="swagger-ui"></div>
<script src="/static/vendor/swagger/swagger-ui-bundle.js"></script>
<script>
const KEY = {key};
const ui = SwaggerUIBundle({{
  url: '/openapi.json', dom_id: '#swagger-ui', layout: 'BaseLayout', deepLinking: true,
  persistAuthorization: false, displayRequestDuration: true, tryItOutEnabled: true, requestSnippetsEnabled: true,
  presets: [SwaggerUIBundle.presets.apis, SwaggerUIBundle.SwaggerUIStandalonePreset],
  onComplete: () => {{ if (KEY) ui.preauthorizeApiKey('bearerAuth', KEY); }},
}});
</script>
</body>
</html>"""
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    app.include_router(router)
