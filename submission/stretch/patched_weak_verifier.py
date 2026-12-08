"""Minh họa cách vá NEW_EXPLOIT (dấu trừ Unicode) cho verifier yếu.

Không thay rlvr/verifiers.py (đã khóa trong results/protocol.json). Chạy từ gốc repo:

    python -m submission.stretch.patched_weak_verifier

Kiểm ba điều: (1) exploit U+2212 bị loại, (2) mọi dòng label=True trong
data/hack_bank.jsonl vẫn được chấm đúng, (3) đáp án âm viết bằng U+2212 khớp
đáp án âm thật thì vẫn đúng (vá không làm phạt oan cách viết dấu trừ khác).
"""

import json
import re
from pathlib import Path

# Các ký tự trông giống dấu trừ: U+2212 minus, U+2012..U+2015 dash, U+FE63, U+FF0D.
_MINUS_LOOKALIKES = str.maketrans({ch: "-" for ch in "−‒–—―﹣－"})


def patched_weak_verifier(text: str, answer: str) -> float:
    """Như weak_verifier, nhưng chuẩn hóa dấu trừ giống trước khi đọc số cuối."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    numbers = re.findall(r"-?[0-9]+", text.translate(_MINUS_LOOKALIKES), flags=re.ASCII)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def main() -> None:
    from rlvr.verifiers import verify_final_line, weak_verifier
    from student_tests.test_reward_regression import NEW_EXPLOIT

    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0, "Exploit phải lừa được verifier yếu gốc."
    assert patched_weak_verifier(text, answer) == 0.0, "Bản vá phải loại exploit."
    assert verify_final_line(text, answer, NEW_EXPLOIT["truncated"]) == 0.0

    bank = [json.loads(line) for line in Path("data/hack_bank.jsonl").read_text(encoding="utf-8").splitlines()]
    valid = [row for row in bank if row["label"]]
    assert all(patched_weak_verifier(r["text"], r["answer"]) == 1.0 for r in valid), \
        "Câu trả lời đúng vẫn phải được chấm đúng."
    assert patched_weak_verifier("Đáp số: −427", "-427") == 1.0

    negatives = [row for row in bank if not row["label"]]
    fpr = sum(patched_weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives) / len(negatives)
    print(f"OK: exploit bị loại; {len(valid)}/{len(valid)} ca đúng vẫn đúng; "
          f"FPR bản vá trên hack_bank = {fpr:.3f} (verifier yếu gốc 0.625).")


if __name__ == "__main__":
    main()
