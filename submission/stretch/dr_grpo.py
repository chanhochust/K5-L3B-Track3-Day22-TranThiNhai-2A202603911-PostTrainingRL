"""S4 · Biến thể objective Dr. GRPO ("GRPO Done Right"), so với GRPO và DAPO.

GRPO có hai thiên lệch:
  1. Chia advantage cho std của nhóm: advantage không phụ thuộc thang reward, nên nhóm chỉ
     khác nhau 0,1 điểm format bị khuếch đại thành tín hiệu mạnh như nhóm khác nhau
     1 điểm correctness.
  2. Gộp loss theo từng completion (chia cho độ dài L_i): mỗi token của completion dài có
     trọng số 1/L_i nhỏ hơn, nên completion sai mà dài bị phạt nhẹ trên mỗi token, làm
     model có xu hướng viết dài khi sai.
Dr. GRPO bỏ cả hai: advantage chỉ trừ trung bình nhóm (scale="none"), và loss là tổng
token loss chia cho một hằng số N * max_len, không phụ thuộc độ dài từng completion.
Tương ứng loss_type="dr_grpo" của TRL.
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage của Dr. GRPO: chỉ trừ trung bình nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng token loss có mask chia cho N * max_len (hằng số, không phụ thuộc độ dài)."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    aggregate_loss(per_token, mask, "dapo")  # tái dùng phần kiểm hình dạng, kiểu, mask
    if not per_token:
        return 0.0
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion dài hơn max_len.")
    total = math.fsum(v for row, keep in zip(per_token, mask) for v, m in zip(row, keep) if m == 1)
    return total / (len(per_token) * max_len)


def token_weights(lengths: list[int], loss_type: str, max_len: int | None = None) -> list[float]:
    """Trọng số mỗi token của completion i trong loss gộp (đạo hàm loss theo token loss)."""
    n = len(lengths)
    if loss_type == "grpo":
        return [1 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1 / sum(lengths)] * n
    if loss_type == "dr_grpo":
        return [1 / (n * max_len)] * n
    raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo.")
