"""S3 · Verifier cho đầu ra JSON dạng {"net_quantity": <số nguyên>}.

Hợp đồng (chặt như C1, nhưng cho JSON):
  - Toàn bộ text (sau khi bỏ whitespace hai đầu) là đúng MỘT object JSON, không có
    chữ trước hoặc sau, không bọc trong ```json``` hay markdown.
  - Object có đúng một khóa "net_quantity"; khóa trùng hoặc khóa thừa đều bị loại.
  - Giá trị là số nguyên JSON: không phải bool (vì trong Python True == 1), không
    phải số thực (135.0, 1e2), không phải chuỗi ("135"), không phải null, NaN, Infinity.
  - So bằng giá trị nguyên với answer, answer là số nguyên chuẩn C0 ("0" hoặc -?[1-9][0-9]*).
  - Completion bị cắt (truncated=True) luôn nhận 0, giống C1.
Chỉ dùng thư viện chuẩn.
"""

import json
import re

_ANSWER_RE = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)
_KEY = "net_quantity"


class _Reject(ValueError):
    """JSON hợp lệ cú pháp nhưng vi phạm hợp đồng."""


def _no_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject(f"Khóa trùng: {keys}")
    return dict(pairs)


def _reject_constant(name):
    raise _Reject(f"Không nhận hằng {name}")


def _reject_float(text):
    raise _Reject(f"Không nhận số thực {text}")


def parse_net_quantity(text: str) -> int | None:
    """Trả giá trị net_quantity nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicate_keys,
                           parse_constant=_reject_constant, parse_float=_reject_float)
    except ValueError:  # gồm json.JSONDecodeError và _Reject
        return None
    if not isinstance(value, dict) or set(value) != {_KEY}:
        return None
    number = value[_KEY]
    if type(number) is not int:  # loại bool (lớp con của int), str, None, list, dict
        return None
    return number


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Trả 1.0 nếu text là JSON đúng hợp đồng và net_quantity bằng answer, ngược lại 0.0."""
    if (not isinstance(answer, str) or _ANSWER_RE.fullmatch(answer) is None
            or not isinstance(truncated, bool) or truncated):
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
