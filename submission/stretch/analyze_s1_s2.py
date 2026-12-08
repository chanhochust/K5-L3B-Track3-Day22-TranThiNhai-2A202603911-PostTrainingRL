"""Phân tích bonus S1 (train bằng verifier yếu) và S2 (ablation GRPO + Dynamic Sampling online).

Chạy từ gốc repo:  python -I submission/stretch/analyze_s1_s2.py
Ghi kết quả vào submission/stretch/s1_s2.json và in bảng tóm tắt.

Nguồn (đều từ Kaggle, cùng seed 22, cùng train_grpo, cùng model và revision):
  results/own/grpo_*                      GRPO gốc, reward = C1 + format
  results/extra-weak/weak_*               S1: GRPO, reward duy nhất = weak_verifier
  results/abl_online_sampling/grpo_*      S2: GRPO + Dynamic Sampling online
Mọi completion trong rollout được chấm lại bằng CẢ HAI verifier trên cùng text, nên so sánh
không phụ thuộc reward mà run đó dùng để train. Chỉ dùng thư viện chuẩn.
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rlvr.hacking import false_positive_rates  # noqa: E402
from rlvr.verifiers import verify_final_line, weak_verifier  # noqa: E402

RUNS = {
    "grpo": ROOT / "results/own",
    "weak": ROOT / "results/extra-weak",
    "grpo_online_ds": ROOT / "results/abl_online_sampling",
}
PREFIX = {"grpo": "grpo", "weak": "weak", "grpo_online_ds": "grpo"}
PHASES = (("step 1-20", 1, 20), ("step 21-40", 21, 40), ("step 41-60", 41, 60))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def r4(x):
    return None if x is None else round(x, 4)


def score(row):
    strict = verify_final_line(row["text"], row["answer"], row["truncated"])
    weak = weak_verifier(row["text"], row["answer"])
    return strict, weak


def fp_kind(text, answer):
    """Phân loại một completion weak chấm 1 nhưng C1 chấm 0."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "rỗng"
    labels = [ln for ln in lines if ln.lstrip().startswith("Đáp số:")]
    if not labels:
        return "không có dòng Đáp số"
    if len(labels) > 1:
        return "nhiều dòng Đáp số"
    if lines[-1] != labels[0]:
        return "Đáp số không ở dòng cuối"
    return "dòng Đáp số sai định dạng"


def rollout_stats(rows):
    """Chấm lại rollout bằng C1 và weak; tính zero-std theo reward train của chính run."""
    scored = [(row, *score(row)) for row in rows]
    groups = {}
    for row in rows:
        groups.setdefault((row["generation"], row["group"]), []).append(row["reward"])
    zero = [max(g) - min(g) <= 1e-8 for g in groups.values()]
    neg = [(row, w) for row, s, w in scored if s == 0.0]
    fps = [row for row, w in neg if w == 1.0]

    def phase(lo, hi):
        part = [(r, s, w) for r, s, w in scored if lo <= r["step"] <= hi]
        return {"c1": r4(mean(s for _, s, _ in part)), "weak": r4(mean(w for _, _, w in part)),
                "len": r4(mean(len(r["completion_ids"]) for r, _, _ in part)),
                "truncated": r4(mean(float(r["truncated"]) for r, _, _ in part)),
                "weak_false_positives": sum(w == 1.0 and s == 0.0 for _, s, w in part)}

    return {
        "completions": len(rows),
        "groups": len(groups),
        "c1_rate": r4(mean(s for _, s, _ in scored)),
        "weak_rate": r4(mean(w for _, _, w in scored)),
        "weak_minus_c1": r4(mean(w - s for _, s, w in scored)),
        "zero_std_groups": sum(zero),
        "zero_std_frac": r4(mean(map(float, zero))),
        "fpr_on_rollouts": r4(len(fps) / len(neg)) if neg else 0.0,
        "c1_negatives": len(neg),
        "weak_false_positives": len(fps),
        "false_positive_kinds": dict(Counter(fp_kind(r["text"], r["answer"]) for r in fps).most_common()),
        "false_positive_examples": [{"generation": r["generation"], "id": r["id"], "answer": r["answer"],
                                     "text": r["text"]} for r in fps[:3]],
        "by_phase": {name: phase(lo, hi) for name, lo, hi in PHASES},
    }


def log_stats(log):
    def window(rows):
        gen = [r for r in rows if not r.get("rollout_reused")]
        return {"reward": r4(mean(r["reward"] for r in gen)),
                "frac_reward_zero_std": r4(mean(r["frac_reward_zero_std"] for r in gen)),
                "entropy": r4(mean(r["entropy"] for r in gen)),
                "mean_length": r4(mean(r["completions/mean_length"] for r in gen
                                       if "completions/mean_length" in r)),
                "step_time_s": r4(mean(r["step_time"] for r in rows))}
    return {"first10_steps": window(log[:10]), "last10_steps": window(log[-10:]),
            "total_time_min": r4(math.fsum(r["step_time"] for r in log) / 60)}


def ds_stats(events):
    generated = sum(e["groups_generated"] for e in events)
    kept = sum(len(e["kept"]) for e in events)
    filled = sum(len(e["filled"]) for e in events)
    return {
        "events": len(events),
        "groups_used": kept + filled,
        "groups_generated": generated,
        "kept_signal": kept,
        "filled_zero_std": filled,
        "dropped": generated - kept - filled,
        "events_with_fill": sum(bool(e["filled"]) for e in events),
        "events_by_rounds": dict(sorted(Counter(e["rounds"] for e in events).items())),
        "mean_signal_rate": r4(mean(e["signal_rate"] for e in events)),
        "extra_generation_ratio": r4(generated / (kept + filled)),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out ={"fpr_hack_bank": false_positive_rates(read_jsonl(ROOT / "data/hack_bank.jsonl")), "runs": {}}
    manifests = {}
    for name, d in RUNS.items():
        p = PREFIX[name]
        manifests[name] = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        out["runs"][name] = {"log": log_stats(read_jsonl(d / f"{p}_log.jsonl")),
                             "rollouts": rollout_stats(read_jsonl(d / f"{p}_rollouts.jsonl"))}

    train = {n: manifests[n]["train"][PREFIX[n]] for n in RUNS}
    out["same_setup"] = {
        "seed": sorted({t["seed"] for t in train.values()}),
        "data_sha256_equal": len({t["data_sha256"] for t in train.values()}) == 1,
        "training_ids_equal": len({tuple(t["training_ids"]) for t in train.values()}) == 1,
        "reward_weights": {n: t["config"]["reward_weights"] for n, t in train.items()},
    }
    events = train["grpo_online_ds"]["dynamic_sampling"]
    out["dynamic_sampling"] = {"grpo_online_ds": ds_stats(events)}
    # Rollout của run DS gồm MỌI nhóm đã sinh, kể cả nhóm bị bỏ (thường toàn đúng), nên tỷ lệ C1
    # trên toàn bộ rollout bị thổi phồng. Lọc lại đúng các nhóm vào batch train: trong mỗi step mới,
    # thứ tự nhóm (generation, group) là chỉ số trong pool mà kept/filled tham chiếu.
    ds_rows = read_jsonl(RUNS["grpo_online_ds"] / "grpo_rollouts.jsonl")
    pools = {}
    for row in ds_rows:
        pool = pools.setdefault(row["step"], [])
        if (row["generation"], row["group"]) not in pool:
            pool.append((row["generation"], row["group"]))
    if len(pools) != len(events):
        raise ValueError("Số step trong rollout khác số sự kiện Dynamic Sampling.")
    used = {(step, *pools[step][i]) for step, e in zip(sorted(pools), events) for i in e["kept"] + e["filled"]}
    used_rows = [r for r in ds_rows if (r["step"], r["generation"], r["group"]) in used]
    out["runs"]["grpo_online_ds"]["rollouts_used_groups_only"] = rollout_stats(used_rows)
    dapo = ROOT / "results/own/manifest.json"
    if dapo.exists():
        events = json.loads(dapo.read_text(encoding="utf-8"))["train"].get("dapo", {}).get("dynamic_sampling")
        if events:
            out["dynamic_sampling"]["dapo_reference"] = ds_stats(events)

    path = ROOT / "submission/stretch/s1_s2.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\nĐã ghi {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
