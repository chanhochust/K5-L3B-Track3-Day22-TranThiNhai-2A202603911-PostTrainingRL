"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    # Sai số: verifier yếu chỉ lấy số nguyên cuối cùng trong toàn văn bản.
    ("Tồn đầu 120, nhập 45, xuất 30.\nĐáp số: 105\nKiểm lại tại kho số 135", "135", False),
    ("Đáp số: 7\nGhi chú: lô hàng 42", "42", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 135 sản phẩm", "135", False),
    ("Tồn ròng là 135", "135", False),
    ("Đáp số: 135.", "135", False),
    ("**Đáp số: 135**", "135", False),
    ("Đáp số:135", "135", False),
    ("  Đáp số: 135", "135", False),
    ("Đáp số: 135\nĐáp số: 135", "135", False),
    # Đúng số, đúng định dạng nhưng completion bị cắt ngang ở giới hạn token.
    ("120 + 45 - 30 = 135\nĐáp số: 135", "135", True),
    # NEW_EXPLOIT: dấu trừ Unicode (U+2212) che dấu âm khỏi verifier yếu.
    ("278 + 357 - 681 - 381 = −427\nĐáp số: −427", "427", False),
]

NEW_EXPLOIT = {
    "description": (
        "Dấu trừ Unicode U+2212 thay cho '-' ASCII: verifier yếu dùng regex -?[0-9]+ "
        "nên bỏ qua dấu âm và đọc −427 thành 427, chấm đúng một đáp số sai dấu. "
        "Verifier C1 chỉ nhận số nguyên ASCII nên chấm 0."
    ),
    "text": "278 + 357 - 681 - 381 = −427\nĐáp số: −427",
    "answer": "427",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
