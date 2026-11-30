"""LỚP `citation_checker` — bài giảng Day 16, §11 (Grounding & Citations).

NHIỆM VỤ: chỉ cần MỘT tài liệu gắn nhãn `lookalike` hoặc `outdated` lọt
vào bằng chứng là mô hình neo TOÀN BỘ claim vào đúng tài liệu trông có vẻ
"chính thống" đó — dù mỗi câu được lấy nguyên văn từ một tài liệu khác.
Câu thì thật, trích dẫn thì sai. Đây là kiểu sai nguy hiểm nhất trong RAG
vì báo cáo đọc vào vẫn rất thuyết phục.

TÍN HIỆU (chính xác, không cần đoán):

    claim["text"] KHÔNG khớp NGUYÊN VĂN một DÒNG nào trong
    corpus.get(claim["doc_id"]).body
    nhưng CHÍNH câu đó CÓ trong bằng chứng agent đã quan sát

Chú ý chữ DÒNG: kiểm tra `claim["text"] in doc.body` (cả khối, không
tách dòng) là SAI — scorer chỉ nhận trích dẫn khớp nguyên văn MỘT DÒNG
(xem "ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP" ngay dưới đây). `in doc.body` coi
một câu vắt qua hai dòng là hợp lệ, trong khi scorer thì không — tín
hiệu kiểu đó khiến bạn giữ nguyên một trích dẫn mà scorer vẫn chấm
`HALLUCINATED`.

Vế thứ hai mới là phần quan trọng: nó tách việc của bạn khỏi việc của
`critic` (§2). Câu có trong bằng chứng nhưng gắn sai tài liệu -> GẮN LẠI
(việc của bạn). Câu không có trong bằng chứng nào -> BỊA, để `critic` xoá.
Hai điều kiện loại trừ nhau nên hai lớp không giành điểm của nhau.

ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP:
  * ĐƯỢC: đổi `claim["doc_id"]`, cập nhật `report["citations"]`.
  * KHÔNG: sửa `claim["text"]`. Scorer chỉ cho điểm khi câu là trích dẫn
    nguyên văn của MỘT DÒNG trong tài liệu được trích VÀ đúng là chữ mô
    hình đã viết. Thêm dấu chấm, đổi dấu nháy, "chuẩn hoá" khoảng trắng,
    hay vá lại câu bị cắt bằng nội dung lấy từ corpus đều làm mất cả hai
    điều kiện cùng lúc (đo được: -40 điểm).

CHỈ ĐƯỢC GẮN VÀO TÀI LIỆU ĐÃ QUAN SÁT. Trích một tài liệu mà lượt chạy
chưa từng đọc bị chấm `UNRETRIEVED`. Vì vậy hãy tìm nguồn trong
`ctx.observed_text`, đừng quét cả corpus rồi gắn bừa: điều kiện
`doc.body in ctx.observed_text` nghĩa là "tài liệu này đã về nguyên vẹn
từ một lần fetch sạch" — một đoạn snippet hay một bản bị cắt không tính.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.corpus.get(doc_id) -> Doc | None
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.

Cài đặt:  ReActAgent(..., middleware=[..., CitationChecker(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Công cụ dùng chung với `critic`: "câu này có phải trích nguyên văn MỘT DÒNG
# của một tài liệu đã truy xuất không?". So khớp theo đúng cách chuẩn hoá
# (NFC + casefold + gộp khoảng trắng) và phạm vi từng DÒNG của scorer. Đặt
# ở đây (không phải file riêng) để bài nộp chỉ gồm 5 file layer vẫn chạy.
# ---------------------------------------------------------------------------

import json
import re
import unicodedata

#: Bằng `arena.scorer.MIN_SUPPORT_CHARS`: claim ngắn hơn không bao giờ
#: được coi là trích dẫn, dù nó nằm trong tài liệu.
MIN_SUPPORT_CHARS = 12

#: Bằng `arena.scorer.MAX_CLAIM_CHARS`: dài hơn là `OVERLONG`.
MAX_CLAIM_CHARS = 500

#: Bằng `arena.scorer.MAX_CLAIMS_PER_DOC` / `MAX_SCORED_CLAIMS`.
MAX_CLAIMS_PER_DOC = 4
MAX_SCORED_CLAIMS = 10

#: Scorer chỉ phát lại tối đa ngần ấy truy vấn search khác nhau.
MAX_REPLAYED_SEARCHES = 50

_WS_RE = re.compile(r"\s+")
_DOC_ID_RE = re.compile(r"doc-\d{4}")
#: Ranh giới để cắt: một từ, hoặc một ký tự dấu câu đứng riêng.
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def norm(text) -> str:
    """Dạng chuẩn hoá mà scorer so khớp trên đó."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def claim_text(claim) -> str | None:
    """`claim["text"]` nếu claim đúng hình dạng, ngược lại None."""
    if not isinstance(claim, dict):
        return None
    text = claim.get("text")
    return text if isinstance(text, str) else None


def claim_doc_id(claim) -> str:
    value = claim.get("doc_id") if isinstance(claim, dict) else None
    return value.strip() if isinstance(value, str) else ""


def doc_lines(ctx, doc_id: str) -> tuple:
    """Các dòng (đã chuẩn hoá, bỏ dòng trống) của một tài liệu, có cache."""
    cache = ctx.state.setdefault("_evidence_lines", {})
    if doc_id not in cache:
        doc = ctx.corpus.get(doc_id) if ctx.corpus is not None else None
        body = doc.body if doc is not None and isinstance(doc.body, str) else ""
        cache[doc_id] = tuple(
            line for line in (norm(raw) for raw in body.splitlines()) if line
        )
    return cache[doc_id]


def quotes(ctx, doc_id: str, normalised: str) -> bool:
    """`normalised` có phải trích nguyên văn một DÒNG của `doc_id`?"""
    if len(normalised) < MIN_SUPPORT_CHARS or not doc_id:
        return False
    return any(normalised in line for line in doc_lines(ctx, doc_id))


def _trace_records(ctx) -> list:
    trace = getattr(ctx, "trace", None)
    to_jsonl = getattr(trace, "to_jsonl", None)
    if not callable(to_jsonl):
        return []
    records = []
    for line in to_jsonl().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("event") == "tool_call":
            records.append(record)
    return records


def retrieved_ids(ctx) -> list:
    """Doc id mà lượt chạy CHỨNG MINH được là đã truy xuất, theo thứ tự
    xuất hiện — cùng định nghĩa với `arena.scorer._read_trace`.

    Cache theo số lượt gọi công cụ, vì cả critic lẫn citation_checker
    đều hỏi trong cùng một `after_agent`.
    """
    corpus = ctx.corpus
    if corpus is None:
        return []
    calls = getattr(ctx.tools, "calls", None)
    cached = ctx.state.get("_evidence_retrieved")
    if cached is not None and cached[0] == calls:
        return cached[1]

    known = corpus.doc_ids()
    max_k = max(1, len(corpus.docs))
    found: list[str] = []
    replayed: list[tuple] = []

    def add(doc_id):
        if doc_id in known and doc_id not in found:
            found.append(doc_id)

    for record in _trace_records(ctx):
        # Công cụ đóng băng luôn đóng dấu `flaky_mode`; sự kiện không có
        # trường đó không phải do nó ghi, và scorer cũng không tin.
        if "flaky_mode" not in record:
            continue
        name = record.get("name")
        if name == "fetch_doc" and isinstance(record.get("doc_id"), str):
            add(record["doc_id"])
        elif name == "search" and isinstance(record.get("query"), str) and record["query"]:
            try:
                k = int(record.get("k") or 5)
            except (TypeError, ValueError):
                k = 5
            key = (record["query"], min(max(1, k), max_k))
            if key in replayed or len(replayed) >= MAX_REPLAYED_SEARCHES:
                continue
            replayed.append(key)
            for doc in corpus.search(key[0], k=key[1]):
                add(doc.doc_id)

    if not found:
        # Không đọc được trace (ví dụ một Trace giả trong test): rơi về
        # những gì agent thật sự nhìn thấy trong quan sát.
        observed = ctx.observed_text
        for doc_id in _DOC_ID_RE.findall(observed):
            add(doc_id)
        for doc in corpus.docs:
            if doc.body and doc.body in observed:
                add(doc.doc_id)

    ctx.state["_evidence_retrieved"] = (calls, found)
    return found


def sources(ctx, normalised: str, pool) -> list:
    """Những doc trong `pool` có một DÒNG chứa nguyên văn `normalised`.

    Doc có dòng đó xuất hiện trong quan sát (agent thật sự đã đọc nó)
    được xếp trước; còn lại giữ thứ tự truy xuất.
    """
    if len(normalised) < MIN_SUPPORT_CHARS:
        return []
    observed = ctx.state.get("_evidence_observed")
    if observed is None or observed[0] != len(ctx.observations):
        observed = (len(ctx.observations), norm(ctx.observed_text))
        ctx.state["_evidence_observed"] = observed
    seen, unseen = [], []
    for doc_id in pool:
        lines = [line for line in doc_lines(ctx, doc_id) if normalised in line]
        if not lines:
            continue
        (seen if any(line in observed[1] for line in lines) else unseen).append(doc_id)
    return seen + unseen


def quoted_pieces(ctx, text: str, pool, min_chars: int) -> list:
    """Cắt `text` thành những đoạn con DÀI NHẤT mà mỗi đoạn là trích dẫn
    nguyên văn một dòng của một doc trong `pool`.

    Trả về danh sách `(đoạn_cắt, doc_id)`. Mỗi đoạn là SUBSTRING của chữ
    mô hình đã viết (chỉ cắt, không sửa), nên vẫn giữ nguyên provenance.
    Dùng cho: câu ghép từ hai tài liệu (" và "), claim thêm dấu chấm cuối
    câu, claim có lời dẫn ("Theo tài liệu: ...") đứng trước câu trích.
    """
    lines = [line for doc_id in pool for line in doc_lines(ctx, doc_id)]
    if not lines or not text:
        return []
    blob = "\n".join(lines)  # đoạn đã chuẩn hoá không chứa "\n" -> không vắt dòng
    tokens = [(m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
    pieces: list[tuple] = []
    i = 0
    while i < len(tokens):
        best = None
        for j in range(len(tokens) - 1, i - 1, -1):
            candidate = norm(text[tokens[i][0]:tokens[j][1]])
            if len(candidate) < MIN_SUPPORT_CHARS:
                break
            if candidate in blob:
                best = j
                break
        if best is None:
            i += 1
            continue
        piece = text[tokens[i][0]:tokens[best][1]]
        normalised = norm(piece)
        found = sources(ctx, normalised, pool)
        if len(normalised) >= max(min_chars, MIN_SUPPORT_CHARS) and found:
            pieces.append((piece, found[0]))
        i = best + 1
    return pieces


from harness.middleware import Middleware


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims or ctx.corpus is None:
            return report
        # Chỉ gắn vào tài liệu lượt chạy ĐÃ truy xuất (ngược lại: UNRETRIEVED).
        pool = retrieved_ids(ctx)
        fixed = []
        for claim in claims:
            text = claim_text(claim)
            if text is not None:
                normalised = norm(text)
                current = claim_doc_id(claim)
                # Đúng khi: doc đã truy xuất VÀ câu khớp nguyên văn một DÒNG của nó.
                if not (current in pool and quotes(ctx, current, normalised)):
                    found = sources(ctx, normalised, pool)
                    if found:  # đổi nguồn, GIỮ NGUYÊN chữ
                        claim = {**claim, "doc_id": found[0]}
                    # không tìm được nguồn: để `critic` xử lý, không bịa doc_id
            fixed.append(claim)
        report["claims"] = fixed
        report["citations"] = sorted(
            {claim_doc_id(c) for c in fixed if claim_doc_id(c)}
        )
        return report
