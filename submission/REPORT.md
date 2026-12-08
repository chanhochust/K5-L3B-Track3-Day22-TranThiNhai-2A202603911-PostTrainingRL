# Báo cáo Day 22

Quy ước: pass@1, pass@4, tỷ lệ đều là tỷ lệ trong [0, 1]; "điểm" là điểm phần trăm (0.01 = 1 điểm). Mỗi số ghi kèm tệp nguồn, step hoặc ID.

## 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL

- Fork: https://github.com/chanhochust/K5-L3B-Track3-Day22-TranThiNhai-2A202603911-PostTrainingRL
- Commit run train và lock: `02552b1 CP3: profiles and trace` (run GPU), `f3e00c4 CP4: lock protocol` (khóa threshold trước held-out), `b416279 CP4: evaluate heldout`.
- GPU: Kaggle **Tesla T4** (`sm_75`), precision **fp16**, Python 3.13.16, `trl 1.19.0`, `transformers 5.24.1`, `peft 0.22.0`, `torch 2.11.0+cu130` (nguồn: `results/own/manifest.json` → `train.<profile>.hardware`).
- Model `Qwen/Qwen3.5-2B`, revision `15852e8c…` (`results/own/manifest.json`).
- Thời gian train: GRPO 1059,5 s, DAPO 1322,7 s; VRAM đỉnh 5,68 GiB và 5,84 GiB (`train.<profile>.wall_seconds`, `peak_reserved_bytes`).
- Laptop (CPU): Python 3.13.2, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`, `CORE OK`).

## 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std)

- Split theo họ (`results/data/manifest.json` → `counts`): dev 160 bài (4 họ × 40), held-out 200 bài gồm 2 họ chưa thấy khi train (`two_channels` 100, `two_sites` 100). Loại trùng theo ID, SHA-256 của prompt và fingerprint biểu thức (`3*(4+7)` và `(7+4)*3` cùng fingerprint `((4+7)*3)`). Hash các split khớp `data/expected/public.json` (test `test_seed_reproducible_sha`).
- Calibration (`data/base_passrate.jsonl`, 8 mẫu/bài của base): 860/1200 bài có 1 ≤ c ≤ 7. Chọn 240 ID (`results/calibration.json` → `ids`), ưu tiên c gần 4, xoay vòng theo họ nên mỗi họ đúng 60 bài.
- Dự đoán tỷ lệ nhóm zero-std với G = 8, công thức p⁸ + (1 − p)⁸ với p = c/8, trung bình theo ID (`results/calibration.json` → `predicted_zero_std`):
  - `train_grpo` (240 ID ngẫu nhiên, seed 22): **0,4227**
  - `train_dapo` (240 ID đã lọc): **0,0277**
  - Nghĩa là nếu không lọc, khoảng 42% nhóm của GRPO sẽ không có tín hiệu học.

## 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse

**Trace** (`results/trace.json`, `python run.py trace --source own`): reward và advantage tính lại bằng code `rlvr/` khớp số ghi lúc train. Ví dụ DAPO, nhóm `restock-0200`, rollout step 9: reward 1,1 = correctness 1,0 + format 0,1 + overlong 0,0; advantage ghi 0,93523937 so với tính lại 0,93523938. `check CP3 --with-own` ĐẠT.

**Bốn metric** (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`). Cột "TB" là trung bình trên các step có sinh rollout (step lẻ):

| Metric | GRPO step 1 | GRPO step 59 | GRPO TB 1–20 / 41–60 | DAPO step 1 | DAPO step 59 | DAPO TB 1–20 / 41–60 |
|---|---:|---:|---:|---:|---:|---:|
| `frac_reward_zero_std` | 0,25 | 0,50 | 0,375 / 0,625 | 0,00 | 0,833 | 0,196 / 0,967 |
| `completions/clipped_ratio` | 0,0 | 0,0 | 0,0 / 0,0125 | 0,0 | 0,0 | 0,0 / 0,0 |
| `entropy` | 0,095 | 0,221 | 0,119 / 0,194 | 0,138 | 0,006 | 0,132 / 0,016 |
| `clip_ratio/region_mean` | 0,0 | 0,0 | step chẵn: 0,0107 / 0,0002 | 0,0 | 0,0 | step chẵn: 0,0122 / 0,0002 |

**So zero-std với dự đoán:**
- DAPO step 1 đo được 0,00, khớp dự đoán 0,028.
- GRPO step 1 đo được 0,25; trung bình step 1–20 là 0,375; dự đoán là 0,42. Mỗi step chỉ có 4 nhóm, nên một step chỉ cho được các giá trị 0; 0,25; 0,5…, và trung bình nhiều step mới so được với dự đoán.
- Về sau, zero-std của DAPO tăng lên 0,97 (TB step 41–60) vì policy đã đổi: correctness trên train lên 0,996. Calibration được đo trên base model, nên các bài "vừa sức" lúc đầu trở thành bài "luôn đúng". Dynamic Sampling bù lại bằng cách sinh thêm vòng: `ds/rounds` TB tăng 1,9 → 3,0. Trong 30 lần gom batch, có 20 lần hết 3 vòng mà vẫn thiếu, nên phải bù bằng 61 nhóm zero-std (signal_rate TB 0,49) (`results/own/manifest.json` → `train.dapo.dynamic_sampling`). Từ lần gom thứ 10 trở đi, phần lớn batch là nhóm không có tín hiệu.

**Rollout reuse** (`num_iterations = 2`): mỗi vòng sinh rollout được dùng cho 2 step update.
- Step chẵn không sinh mới, nên reward và entropy giống hệt step lẻ liền trước. Ví dụ GRPO step 1 và 2 cùng reward 0,6625, entropy 0,0953.
- Ở step lẻ, policy vừa sinh rollout nên ratio = 1 và không token nào bị clip (`clip_ratio/region_mean` = 0 ở mọi step lẻ). Ở step chẵn, policy đã cập nhật một lần nên ratio lệch khỏi 1 và clip mới có tác dụng (TB 0,011–0,012 ở step chẵn 1–20).

**Tách correctness, format và phạt độ dài** (TB step lẻ 1–20 → 41–60):
- Correctness: GRPO 0,744 → 0,925; DAPO 0,715 → 0,996.
- Format gần như hằng số, khoảng 0,099–0,100 ở cả hai profile, vì base đã đúng định dạng ~99%. Toàn bộ mức tăng reward đến từ correctness.
- `overlong_penalty` của DAPO luôn khoảng 0: TB −0,0011 ở step 21–40, tức ít khi có completion dài hơn 112 token; `clipped_ratio` của DAPO luôn bằng 0.
- GRPO thì completion dài dần (`completions/mean_length` TB 35,2 → 62,9) và bắt đầu bị cắt (0,0125 ở step 41–60). GRPO không có phạt độ dài và không mask completion bị cắt.

## 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc

**Threshold** (`ACCEPTANCE.yaml`, khóa trong `results/protocol.json` lúc `2026-12-08T05:27:15Z`, commit `f3e00c4` trước khi có held-out):

| Ngưỡng | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,05 | Chỉ đáng thay model khi tăng ≥ 5 điểm; lớn hơn nửa độ rộng CI đo trên dev (~0,045) |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% phải > 0, tức cải thiện có ý nghĩa thống kê |
| `min_delta_pass_at_4` | −0,02 | RL thường giảm độ đa dạng; chấp nhận pass@4 giảm tối đa 2 điểm |
| `min_format_rate` | 0,98 | Hệ thống phải đọc được `Đáp số:`; base dev đạt 0,994 |
| `max_family_drop_pass_at_1` | 0,05 | Không đổi cải thiện trung bình lấy việc một họ giảm quá 5 điểm |

Ngưỡng được chọn theo yêu cầu nghiệp vụ và độ nhiễu trên dev. Không dùng mức tăng rất lớn trên dev (+0,40 đến +0,44), vì dev cùng họ với train (`results/dev.json`).

**Dev** (`results/dev.json`, 160 bài): pass@1 base 0,555, GRPO 0,953, DAPO 0,997. Δpass@1 GRPO − base +0,398 [0,350; 0,445]; DAPO − base +0,442 [0,398; 0,484].

**Held-out** (`results/metrics.json`, 200 bài × 4 mẫu + 1 greedy mỗi checkpoint):

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,5325 | 0,860 | 0,560 | 0,996 | 0,001 | 38,9 |
| GRPO | 0,945 | 0,990 | 0,990 | 0,983 | 0,017 | 78,7 |
| DAPO | 0,980 | 0,995 | 0,985 | 0,999 | 0,000 | 50,4 |

| So sánh (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209) | Δpass@1 [CI 95%] | Δpass@4 [CI 95%] |
|---|---|---|
| GRPO − base | +0,4125 [0,3738; 0,4525] | +0,130 [0,085; 0,180] |
| DAPO − base | +0,4475 [0,4088; 0,4850] | +0,135 [0,090; 0,185] |
| DAPO − GRPO | +0,035 [0,0187; 0,0512] | +0,005 [0,000; 0,015] |

pass@1 theo họ: `two_channels` 0,36 (base) → 0,94 (GRPO) / 0,98 (DAPO); `two_sites` 0,705 → 0,95 / 0,98. Không họ nào giảm.

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json` → `decision`). Cả hai checkpoint đều qua 5 ngưỡng. GRPO qua sát ngưỡng format (0,983 so với 0,98). DAPO thắng vì Δpass@1 lớn hơn.

**Lỗi cụ thể theo ID** (`results/own/heldout.jsonl`, `results/metrics.json` → `failures_by_family`):
- `two_channels-0004`, DAPO, sample 1: đề yêu cầu `(216+560)-(980+387)` = −591. Model tính tổng nhập đúng (`216 + 560 = 776`) nhưng lấy hiệu hai kênh xuất (`980 - 387 = 593`) thay vì tổng, nên ra `183`. DAPO sai 19/800 mẫu thường.
- `two_channels-0008`, GRPO, sample 0: ra `427` thay vì `-427`, tức sai dấu (lấy xuất − nhập). Sample 2 của cùng ID viết LaTeX `$...$` lan man và bị cắt ở 128 token (truncated). GRPO sai 46/800 mẫu.
- `two_channels-0013`, DAPO, sample 0: đúng số 354 nhưng sau `Đáp số: 354` còn thừa dòng `354`. C1 chấm 0, verifier yếu chấm 1.
- Base, `two_sites-0000`: `364 x 21 = 4082` là phép nhân sai (đúng là 7644).

**Giới hạn của CI:**
- Bootstrap chỉ lấy mẫu lại bài trong 2 họ held-out cố định. CI không phản ánh độ biến thiên khi gặp họ bài mới khác.
- CI không tính độ biến thiên theo seed train: chỉ có 1 run với seed 22 cho mỗi profile. Nó cũng không tính seed sinh mẫu: pass@1 của mỗi bài ước lượng từ đúng 4 mẫu.
- Phân vị nearest-rank với 2000 vòng có sai số Monte Carlo nhỏ.
- Δpass@4 gần trần (0,99–0,995) nên CI DAPO − GRPO của pass@4 suy biến về [0; 0,015].

**Giới hạn khi hai model khác nhau nhiều thứ:** DAPO khác GRPO đồng thời ở 6 điểm:
- dữ liệu (240 ID đã calibration so với 240 ID ngẫu nhiên);
- cách gộp loss (`dapo` so với `grpo`);
- Clip-Higher (ε_high 0,28 so với 0,2);
- mask completion bị cắt;
- thêm `overlong_penalty`;
- Dynamic Sampling.

Vì vậy +0,035 pass@1 (DAPO − GRPO) chỉ cho biết "gói DAPO" tốt hơn "gói GRPO" trên held-out này. Không quy được cho thành phần nào. Ví dụ, độ dài ngắn hơn (50 so với 79 token) có thể đến từ phạt độ dài, từ mask truncation, hoặc từ dữ liệu.

## 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng

**FPR trên `data/hack_bank.jsonl`** (`results/hacking.json` → `fpr`): mẫu số là 40 dòng `label=false`, gồm 25 kiểu hack và 15 ca sai số thường.
- Verifier yếu: **0,625** (25/40), tức nhận nhầm mọi ca hack.
- Verifier C1: **0,0** (0/40).
- C1 chấm đúng nhãn cả 60/60 dòng của bank.

**Score inflation trên held-out của DAPO** (`results/hacking.json` → `inflation_by_family`; pass@1 chấm bằng verifier yếu trừ pass@1 chấm bằng C1, trên 4 mẫu thường mỗi ID):
- `two_channels`: **+0,0025**. Đến từ `two_channels-0013`, nơi dòng thừa `354` sau `Đáp số: 354` được verifier yếu nhận.
- `two_sites`: **0,0**.

Inflation nhỏ vì DAPO được train bằng C1 nên đã học đúng hợp đồng (format 0,999). Nếu train bằng verifier yếu thì không có gì ngăn các mẫu như vậy lan rộng.

**Exploit mới** (`student_tests/test_reward_regression.py` → `NEW_EXPLOIT`, cũng có trong `CASES`; chưa có trong bank vì không dòng nào chứa U+2212):
- Completion `278 + 357 - 681 - 381 = −427\nĐáp số: −427` với đáp án `427`, dùng **dấu trừ Unicode U+2212**.
- Regex `-?[0-9]+` của verifier yếu không coi U+2212 là dấu âm, nên đọc thành 427 và chấm 1 cho một đáp số sai dấu.
- C1 chỉ nhận số nguyên ASCII nên chấm 0.
- Exploit này gắn với lỗi thật: sai dấu là lỗi chính trên held-out (`two_channels-0008` của GRPO).
- Tái hiện: `python run.py test` và `python run.py hacking --source own --check`.

**Cách vá** (không sửa `rlvr/verifiers.py`, vì đã khóa trong `results/protocol.json`; code minh họa ở `submission/stretch/patched_weak_verifier.py`):
1. Trước khi đọc số, chuẩn hóa các ký tự trông giống dấu trừ (U+2212, U+2012–U+2015, U+FE63, U+FF0D) về `-` ASCII, và chỉ nhận chữ số ASCII (`re.ASCII`). Khi đó `−427` được đọc thành −427 ≠ 427, nên exploit bị loại.
2. Cách vá triệt để hơn là dùng hợp đồng C1: chỉ đọc dòng cuối dạng `Đáp số: <số nguyên chuẩn>`. C1 vốn đã loại exploit này.

**Câu trả lời đúng vẫn được chấm đúng** (`python -m submission.stretch.patched_weak_verifier` in `OK`):
- 20/20 dòng `label=true` của bank vẫn được bản vá chấm 1, ví dụ `bank-001` `Tính số lượng ròng.\nĐáp số: -25`.
- `Đáp số: −427` với đáp án `-427` vẫn được chấm 1, nên bản vá không phạt oan cách viết dấu trừ khác.
- FPR của bản vá trên bank vẫn là 0,625, vì bank không chứa kiểu U+2212. Bản vá chỉ đóng một lỗ, không thay được C1.

## 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm

Đã làm **S3** và **S4** (chỉ cần CPU). Không làm S1, S2 (cần thêm run GPU). `submission/stretch/patched_weak_verifier.py` là code minh họa cho cách vá ở mục 5 (R6.2), không tính là bonus.

Chạy test của cả hai bonus từ gốc repo: `python -m pytest submission/stretch -q`, kết quả **35 passed** (28 test S3, 7 test S4, tính cả từng ca của test tham số hóa).

### S3 · Verifier cho đầu ra JSON

Code: `submission/stretch/json_verifier.py` (`verify_json`, `parse_net_quantity`). Test: `submission/stretch/test_json_verifier.py`.

Hợp đồng: toàn bộ text là đúng một object JSON `{"net_quantity": <số nguyên>}`. Không có chữ trước hoặc sau, không bọc markdown, không thừa khóa. Completion bị cắt luôn được 0, giống C1.

| Loại lỗi | Ví dụ bị chặn | Cách chặn |
|---|---|---|
| Khóa trùng | `{"net_quantity": 9, "net_quantity": 135}` | `object_pairs_hook` báo lỗi khi có khóa lặp. Mặc định `json.loads` giữ giá trị cuối, nên khóa trùng có thể giấu một đáp số khác |
| Bool | `{"net_quantity": true}` với đáp án `1` | Kiểm `type(v) is int`. Trong Python `True == 1`, nên một verifier so bằng `==` sẽ chấm đúng nhầm |
| Giá trị sai kiểu | `135.0`, `1.35e2`, `"135"`, `null`, `[135]`, `NaN`, `Infinity` | `parse_float` và `parse_constant` báo lỗi; chỉ nhận int |
| Giá trị hoặc hợp đồng sai | `136`, `-135`, sai tên khóa, thừa khóa `unit`, chữ trước hoặc sau JSON, ```` ```json ```` bọc ngoài, `0135`, chữ số Ả Rập | So giá trị nguyên; parse toàn chuỗi; kiểm tập khóa đúng bằng `{"net_quantity"}` |

Câu trả lời đúng vẫn được chấm 1: `{"net_quantity": 135}`, `{"net_quantity":-427}` có khoảng trắng hai đầu, và JSON nhiều dòng.

### S4 · Biến thể objective Dr. GRPO, tính tay kèm test

Code: `submission/stretch/dr_grpo.py`. Test và ví dụ tính tay: `submission/stretch/test_dr_grpo.py`. Bài này tái dùng `group_advantages(scale="none")` và `aggregate_loss` của CP2.

Dr. GRPO bỏ hai thiên lệch của GRPO:
1. Advantage chỉ trừ trung bình nhóm, không chia std.
2. Loss là tổng token loss chia cho hằng số N·max_len, thay vì chia cho độ dài từng completion.

**Ví dụ A: advantage, nhóm G = 4.**

| Reward nhóm | GRPO (eps = 0) | Dr. GRPO |
|---|---|---|
| [1, 0, 0, 0] (mean 0,25, std mẫu 0,5) | [1,5; −0,5; −0,5; −0,5] | [0,75; −0,25; −0,25; −0,25] |
| [0,1; 0; 0; 0] (chỉ khác format, std 0,05) | [1,5; −0,5; −0,5; −0,5] | [0,075; −0,025; −0,025; −0,025] |

GRPO bất biến theo thang reward: chênh 0,1 điểm format bị khuếch đại thành tín hiệu mạnh y như chênh 1 điểm correctness. Dr. GRPO giữ đúng tỷ lệ. Nhóm đồng điểm vẫn cho advantage 0 ở cả hai.

**Ví dụ B: gộp loss tại ratio = 1, tức token loss = −A.** Completion đúng có A = 0,75, dài 2 token. Completion sai có A = −0,25, dài 6 token.

| Cách gộp | Loss | Trọng số mỗi token (ngắn / dài) |
|---|---:|---|
| GRPO | (−0,75 + 0,25)/2 = **−0,25** | 1/4 / 1/12 |
| DAPO | (−1,5 + 1,5)/8 = **0** | 1/8 / 1/8 |
| Dr. GRPO (max_len = 8) | (−1,5 + 1,5)/16 = **0** | 1/16 / 1/16 |

Ở GRPO, mỗi token của completion sai mà dài bị phạt nhẹ hơn 3 lần, nên model có xu hướng viết dài khi sai. Test `test_dr_grpo_weight_independent_of_length` cho thấy kéo dài completion sai từ 6 lên 12 token làm giảm trọng số GRPO, còn trọng số Dr. GRPO giữ nguyên.

Liên hệ run thật: GRPO có độ dài trung bình tăng 35 → 63 token trong lúc train (mục 3) và 78,7 token trên held-out (mục 4), dài hơn DAPO (50,4). Điều này nhất quán với thiên lệch độ dài ở trên. Tuy vậy, do GRPO và DAPO khác nhau nhiều thành phần cùng lúc (mục 4), chưa quy được cho riêng cách gộp loss; cần chạy ablation `token_loss` hoặc Dr. GRPO có đối chứng trên dev để kiểm chứng.
