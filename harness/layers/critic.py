"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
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
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

from harness.layers.citation_checker import (
    MAX_CLAIM_CHARS,
    MAX_CLAIMS_PER_DOC,
    MAX_SCORED_CLAIMS,
    claim_doc_id,
    claim_text,
    norm,
    quoted_pieces,
    sources,
    retrieved_ids,
)
from harness.middleware import Middleware

#: Câu trả lời khi không còn claim nào kiểm chứng được.
ABSTAIN_ANSWER = (
    "Không đủ căn cứ để trả lời: không tìm thấy câu trích dẫn nguyên văn nào "
    "trong các tài liệu đã đọc xác nhận được nội dung này, nên không đưa ra "
    "số liệu hay kết luận suy đoán."
)

#: Một đoạn cứu được từ claim hỏng phải dài ít nhất ngần này (ký tự đã
#: chuẩn hoá) VÀ ít nhất `MIN_PIECE_SHARE` độ dài claim gốc — để không
#: giữ lại những mẩu vụn kiểu "Công ty CP Hậu cần Sao Kim" từ một câu bịa.
MIN_PIECE_CHARS = 20
MIN_PIECE_SHARE = 0.3


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            report = {}
        claims = report.get("claims")
        claims = claims if isinstance(claims, list) else []
        pool = retrieved_ids(ctx)
        kept, fused = [], False
        for claim in claims:
            text = claim_text(claim)
            if text is None:
                continue  # MALFORMED: bỏ
            normalised = norm(text)
            if len(normalised) <= MAX_CLAIM_CHARS and sources(ctx, normalised, pool):
                kept.append(claim)  # trích nguyên văn một dòng đã truy xuất: GIỮ NGUYÊN
                continue
            # Không phải trích dẫn: thử CẮT (không sửa) thành các đoạn nguyên văn.
            floor = max(MIN_PIECE_CHARS, int(MIN_PIECE_SHARE * len(normalised)))
            pieces = quoted_pieces(ctx, text, pool, floor)
            pieces = [(p, d) for p, d in pieces if len(norm(p)) <= MAX_CLAIM_CHARS]
            kept.extend({**claim, "text": piece, "doc_id": doc} for piece, doc in pieces)
            # Một câu ghép từ HAI tài liệu khác nhau = hai nguồn mâu thuẫn bị
            # trộn làm một (kiểu (c)): nêu cả hai phía rồi abstain.
            fused = fused or len({doc for _, doc in pieces}) >= 2
            # Không cắt được gì: đây là bịa -> bỏ.

        report["claims"] = _within_limits(kept)
        if not report["claims"]:
            report["abstain"] = True
            report["claims"] = []
            report["citations"] = []
            report["answer"] = ABSTAIN_ANSWER
            return report
        if fused:
            report["abstain"] = True
        report["citations"] = sorted({claim_doc_id(c) for c in report["claims"] if claim_doc_id(c)})
        return report


def _within_limits(claims: list) -> list:
    """Bỏ claim trùng lặp và claim vượt trần của scorer (REDUNDANT/EXCESS)."""
    out, seen, per_doc = [], set(), {}
    for claim in claims:
        key = norm(claim_text(claim))
        doc = claim_doc_id(claim)
        if key in seen or per_doc.get(doc, 0) >= MAX_CLAIMS_PER_DOC:
            continue
        seen.add(key)
        per_doc[doc] = per_doc.get(doc, 0) + 1
        out.append(claim)
    return out[:MAX_SCORED_CLAIMS]
