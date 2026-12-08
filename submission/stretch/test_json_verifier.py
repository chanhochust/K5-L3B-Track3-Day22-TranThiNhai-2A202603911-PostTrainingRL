"""Test S3. Chạy từ gốc repo: python -m pytest submission/stretch -q"""

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json

pytestmark = pytest.mark.stretch


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity":-427}\n', "-427"),
    ('{\n  "net_quantity": 0\n}', "0"),
])
def test_valid_json_scores_one(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    # json.loads mặc định giữ giá trị cuối, nên khóa trùng có thể "giấu" một đáp số sai.
    text = '{"net_quantity": 9, "net_quantity": 135}'
    assert parse_net_quantity(text) is None
    assert verify_json(text, "135") == 0.0


@pytest.mark.parametrize("literal", ["true", "false"])
def test_bool_rejected(literal):
    # Trong Python True == 1, nên một verifier so bằng == sẽ chấm true đúng với answer "1".
    text = f'{{"net_quantity": {literal}}}'
    assert parse_net_quantity(text) is None
    assert verify_json(text, "1") == 0.0
    assert verify_json(text, "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 135.0}',          # số thực
    '{"net_quantity": 1.35e2}',         # số mũ
    '{"net_quantity": "135"}',          # chuỗi
    '{"net_quantity": null}',
    '{"net_quantity": [135]}',
    '{"net_quantity": {"value": 135}}',
    '{"net_quantity": NaN}',
    '{"net_quantity": Infinity}',
])
def test_wrong_value_type_rejected(text):
    assert parse_net_quantity(text) is None
    assert verify_json(text, "135") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 136}',                          # sai số
    '{"net_quantity": -135}',                         # sai dấu
    '{"quantity": 135}',                              # sai tên khóa
    '{"net_quantity": 135, "unit": "sp"}',            # thừa khóa
    '{}',
    '[135]',                                          # không phải object
    '135',
    'Đáp số: {"net_quantity": 135}',                  # chữ trước JSON
    '{"net_quantity": 135} Đáp số: 135',              # chữ sau JSON
    '```json\n{"net_quantity": 135}\n```',            # bọc markdown
    '{"net_quantity": 135',                           # JSON hỏng
    '{"net_quantity": 0135}',                         # số 0 đầu (JSON không hợp lệ)
    '{"net_quantity": ١٣٥}',                          # chữ số Ả Rập
])
def test_wrong_value_or_contract_rejected(text):
    assert verify_json(text, "135") == 0.0


def test_truncated_and_bad_answer_rejected():
    text = '{"net_quantity": 135}'
    assert verify_json(text, "135", truncated=True) == 0.0
    for bad in ("0135", "+135", " 135", "135.0", 135, None):
        assert verify_json(text, bad) == 0.0
    assert verify_json(None, "135") == 0.0
    assert verify_json(text, "135", truncated=1) == 0.0
