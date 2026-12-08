"""Test S4: ví dụ tính tay GRPO, DAPO và Dr. GRPO. Chạy: python -m pytest submission/stretch -q

Ví dụ A (advantage). Nhóm G = 4, reward [1, 0, 0, 0]:
  mean = 0,25; std mẫu = sqrt((0,75² + 3·0,25²) / 3) = sqrt(0,25) = 0,5.
  GRPO  (eps = 0): A = (r - 0,25) / 0,5 = [1,5; -0,5; -0,5; -0,5].
  Dr.GRPO        : A =  r - 0,25        = [0,75; -0,25; -0,25; -0,25].
Nhóm chỉ khác nhau ở format, reward [0,1; 0; 0; 0]: mean 0,025, std 0,05.
  GRPO  : vẫn [1,5; -0,5; -0,5; -0,5], tức khác 0,1 điểm format bị khuếch đại thành
          tín hiệu mạnh y như khác 1 điểm correctness (GRPO bất biến theo thang reward).
  Dr.GRPO: [0,075; -0,025; -0,025; -0,025], tức nhỏ hơn 10 lần, đúng tỷ lệ reward.

Ví dụ B (gộp loss). Tại ratio = 1, token loss = -A. Hai completion:
  completion 1 đúng, A = 0,75, dài 2 token  -> token loss [-0,75, -0,75]
  completion 2 sai,  A = -0,25, dài 6 token -> token loss [0,25] * 6
  GRPO   : trung bình từng completion [-0,75; 0,25] rồi trung bình = -0,25.
  DAPO   : (2·(-0,75) + 6·0,25) / 8 = (-1,5 + 1,5) / 8 = 0.
  Dr.GRPO (max_len = 8): (-1,5 + 1,5) / (2·8) = 0.
  Trọng số mỗi token: GRPO 1/(2·2) = 0,25 cho token ngắn, 1/(2·6) ≈ 0,083 cho token dài;
  DAPO 1/8 cho mọi token; Dr.GRPO 1/16 cho mọi token. Ở GRPO mỗi token của completion sai
  mà dài bị phạt nhẹ hơn 3 lần, đó là thiên lệch độ dài.
"""

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss, token_weights

pytestmark = pytest.mark.stretch


def test_example_a_advantages_by_hand():
    grpo, _ = group_advantages([1, 0, 0, 0], 4, eps=0.0)
    assert grpo == pytest.approx([1.5, -0.5, -0.5, -0.5])
    assert dr_grpo_advantages([1, 0, 0, 0], 4) == pytest.approx([0.75, -0.25, -0.25, -0.25])


def test_grpo_scale_invariant_dr_grpo_not():
    grpo_small, _ = group_advantages([0.1, 0, 0, 0], 4, eps=0.0)
    assert grpo_small == pytest.approx([1.5, -0.5, -0.5, -0.5]), "GRPO khuếch đại chênh 0,1 điểm format."
    assert dr_grpo_advantages([0.1, 0, 0, 0], 4) == pytest.approx([0.075, -0.025, -0.025, -0.025])


def test_zero_std_group_still_zero():
    assert dr_grpo_advantages([1, 1, 1, 1], 4) == [0.0] * 4, "Nhóm đồng điểm vẫn không có tín hiệu."


def test_example_b_aggregation_by_hand():
    tokens = [[clipped_token_loss(1.0, 0.75)] * 2, [clipped_token_loss(1.0, -0.25)] * 6]
    assert tokens == [[-0.75, -0.75], [0.25] * 6]
    mask = [[1, 1], [1] * 6]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(-0.25)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.0)
    assert dr_grpo_loss(tokens, mask, max_len=8) == pytest.approx(0.0)


def test_example_b_token_weights():
    assert token_weights([2, 6], "grpo") == pytest.approx([0.25, 1 / 12])
    assert token_weights([2, 6], "dapo") == pytest.approx([0.125, 0.125])
    assert token_weights([2, 6], "dr_grpo", max_len=8) == pytest.approx([1 / 16, 1 / 16])


def test_dr_grpo_weight_independent_of_length():
    # Thêm token vào completion sai: GRPO giảm phạt mỗi token, Dr. GRPO giữ nguyên.
    short, long = token_weights([2, 6], "grpo"), token_weights([2, 12], "grpo")
    assert long[1] < short[1]
    assert token_weights([2, 12], "dr_grpo", max_len=16) == token_weights([2, 6], "dr_grpo", max_len=16)


def test_dr_grpo_loss_mask_and_errors():
    assert dr_grpo_loss([[3, 5], [1]], [[1, 0], [1]], max_len=4) == pytest.approx((3 + 1) / 8)
    assert dr_grpo_loss([], [], max_len=4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1, 2, 3]], [[1, 1, 1]], max_len=2)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [[1]], max_len=0)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [[2]], max_len=4)
