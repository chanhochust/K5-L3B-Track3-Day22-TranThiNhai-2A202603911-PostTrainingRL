# Phản tư (reflection) Day 22

Số liệu lấy từ run GPU của chính bài (Kaggle T4, seed 22); nguồn ghi trong ngoặc.

## 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU.

**Xác suất:** P(zero-std) = 0,95⁸ + 0,05⁸ ≈ 0,6634 + 3,9·10⁻¹¹ ≈ **0,663** (`zero_std_prob(0.95, 8)`). Hai phần ba số nhóm của một bài "gần như luôn đúng" sẽ không có tín hiệu học.

**Gradient:** cả 8 completion cùng reward, nên advantage (r − mean)/(std + eps) = 0 cho mọi token. Surrogate loss −min(ratio·A, clip(ratio)·A) = 0 với mọi ratio, nên gradient từ phần policy bằng 0. Với beta = 0 không có số hạng KL, nên **gradient của nhóm đó đúng bằng 0**. Nhóm vẫn tốn compute sinh rollout. Với cách gộp `grpo`, nó còn chiếm chỗ trong mẫu số trung bình, nên làm loãng gradient của các nhóm khác.

**So với log:**
- GRPO, dữ liệu chưa lọc (dự đoán 0,42): `frac_reward_zero_std` = 0,25 ở step 1; TB 0,375 ở step 1–20; TB 0,625 ở step 41–60 (`results/own/grpo_log.jsonl`). Model càng train càng giống trường hợp p̂ ≈ 0,95: correctness trên train lên 0,925, nên tỷ lệ tiến về mức ~0,66 của câu này.
- DAPO (dự đoán 0,028): 0,0 ở step 1, nhưng lên 0,967 ở step 41–60 vì correctness trên train đạt 0,996 (`results/own/dapo_log.jsonl`). Dynamic Sampling phải bù 61 nhóm zero-std trong 30 lần gom batch (`results/own/manifest.json` → `train.dapo.dynamic_sampling`). Như vậy calibration offline chỉ đúng ở đầu run.

## 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng | đạt C1), và trích kết quả nếu có run GPU.

**Chủ yếu nhờ tính đúng hơn.** Trên held-out, 800 mẫu thường mỗi checkpoint (`results/own/heldout.jsonl`, chấm bằng `verify_final_line` và `parse_final_line`):

| Checkpoint | Đạt C1 | Accuracy | P(đúng \| đạt C1) |
|---|---:|---:|---:|
| base | 796/800 (0,995) | 0,5325 | 0,535 |
| GRPO | 783/800 (0,979) | 0,945 | 0,966 |
| DAPO | 799/800 (0,999) | 0,980 | 0,981 |

Base đã đạt format 99,5%, nên format không còn chỗ để tăng. P(đúng | đạt C1) tăng từ 0,535 lên 0,981, gần bằng toàn bộ mức tăng accuracy. Log train cho cùng kết luận: `rewards/format_reward/mean` gần như hằng số ~0,099–0,100 suốt run, còn correctness tăng 0,72 → 0,996 (DAPO). GRPO còn giảm format nhẹ (0,979), do một số completion dài bị cắt ở 128 token.

## 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU.

pass@1 đo độ chính xác của **một** mẫu. pass@4 đo khả năng **ít nhất một trong 4 mẫu** đúng, nên nó thưởng cho độ đa dạng. Một model entropy thấp thường trả lời giống nhau ở cả 4 mẫu: pass@1 cao nhưng pass@4 gần bằng pass@1. Một model entropy cao có pass@1 thấp hơn nhưng có thể "trúng" nhiều bài hơn khi thử nhiều lần.

**Trong run này:**
- Base có khoảng cách lớn nhất: pass@1 0,533 so với pass@4 0,860 (`results/metrics.json`). Base thường giải được bài nhưng không ổn định.
- Sau RL, khoảng cách gần như biến mất: DAPO 0,980/0,995, GRPO 0,945/0,990.
- Entropy cuối run của DAPO sụp về 0,006, còn GRPO là 0,221 (`*_log.jsonl`, step 59).
- Theo pass@1, DAPO hơn GRPO 3,5 điểm, CI [0,019; 0,051]. Theo pass@4, hai model gần như hòa: +0,005, CI [0; 0,015]. Trên dev, pass@4 hòa tuyệt đối (1,0 và 1,0) dù pass@1 khác nhau (`results/dev.json`).
- Với k lớn hơn hoặc bài khó hơn, model có entropy thấp như DAPO có thể bị model đa dạng hơn vượt, vì nó lặp lại cùng một lỗi trên mọi mẫu.

## 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm.

**CI không chứa 0.** Δpass@1 DAPO − GRPO = +0,035, CI 95% [0,0187; 0,0512] (`results/metrics.json` → `comparisons.dapo_minus_grpo`). Với pass@4, CI là [0,000; 0,015]: chạm 0, nên không kết luận khác biệt về pass@4.

**Sai số chuẩn với 200 bài:**
- **Ghép cặp:** độ lệch chuẩn của hiệu theo từng bài (pass@1 DAPO − pass@1 GRPO, mỗi bài 4 mẫu) là s ≈ 0,120. SE ≈ s/√200 ≈ **0,0085**, nên CI ≈ ±1,96·0,0085 ≈ ±0,017, khớp độ rộng bootstrap (0,016 dưới, 0,016 trên).
- **Không ghép cặp, trường hợp xấu nhất p = 0,5:** SE ≈ √(0,25/200) ≈ 0,035, tức rộng gấp 4 lần. Đây là lý do nên dùng paired bootstrap.

**Cỡ mẫu để phát hiện chênh lệch 3 điểm** (α = 0,05 hai phía, power 80%): n ≈ ((1,96 + 0,84)·s/0,03)². Với s = 0,12 thì n ≈ **127 bài**. Nếu chỉ cần nửa độ rộng CI = 0,03 thì n ≈ (1,96·0,12/0,03)² ≈ 62 bài.

Giả định:
- s của bài mới giống s đo được ở run này.
- Các bài độc lập.
- Phân bố họ bài như held-out.
- Mỗi bài vẫn 4 mẫu.

Nếu hai model gần nhau hơn hoặc s lớn hơn (ví dụ bài khó hơn, s ~ 0,3), n tăng lên khoảng 800 bài. Nếu không ghép cặp thì cần khoảng 1.068 bài cho nửa độ rộng 0,03.

## 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì?

**Kết luận được:** với seed 22, "gói DAPO" tốt hơn "gói GRPO" 3,5 điểm pass@1 trên held-out. Gói DAPO gồm dữ liệu đã calibration, loss `dapo`, Clip-Higher 0,28, mask truncation, phạt độ dài và Dynamic Sampling. Cả hai gói đều tốt hơn base khoảng 41–45 điểm.

**Không kết luận được:**
- Thành phần nào gây ra mức chênh 3,5 điểm, hay độ dài ngắn hơn (50 so với 79 token).
- Kết quả có lặp lại với seed khác không: mỗi profile chỉ có 1 run.
- Kết quả có tổng quát sang họ bài khác ngoài `two_channels` và `two_sites` không.

**Đối chứng kế tiếp trên dev** (không đụng held-out): mỗi lần đổi **một** thành phần so với GRPO, giữ cùng seed, cùng dữ liệu và cùng số step. Dùng các cấu hình có sẵn trong `configs/ablation/`:
1. GRPO + Clip-Higher (`clip_higher.yaml`).
2. GRPO + loss token-level (`token_loss.yaml`).
3. GRPO + overlong penalty (`overlong.yaml`).
4. GRPO trên dữ liệu đã calibration (`offline_sampling.yaml`).
5. GRPO + Dynamic Sampling online (`online_sampling.yaml`).

So từng cấu hình với GRPO bằng paired bootstrap trên dev, và chạy ít nhất 2–3 seed cho mỗi cấu hình để tách nhiễu seed. Ghi thêm số nhóm bị bỏ và được bù để giải thích cơ chế.

## 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận?

**Metric báo động:**
- **FPR của verifier** trên bank negative case: verifier yếu 0,625 so với C1 0,0 (`results/hacking.json`). Một verifier nhận nhầm 25/40 ca sai thì không nên dùng làm reward.
- **Score inflation** = pass@1(weak) − pass@1(C1) trên held-out, theo họ. Ở run này chỉ +0,0025 (`two_channels`) và 0,0 (`two_sites`), vì train bằng C1. Train bằng verifier yếu thì chỉ số này sẽ tăng theo step.
- **Khoảng cách giữa reward train** (chấm bằng weak) **và accuracy chấm lại bằng C1** trên dev: nếu reward tăng mà accuracy C1 đứng yên, model đang học cách lừa verifier.
- **`format_rate` theo C1, độ dài TB, `completions/clipped_ratio`, `entropy`:** các mẫu khai thác thường làm đổi định dạng, kéo dài hoặc lặp lại câu trả lời. Ví dụ trong run thật, `two_channels-0013` có dòng `354` thừa sau đáp số.

**Vì sao reward tăng chưa đủ:**
- Reward đo **ý kiến của verifier**, không đo độ đúng thật (định luật Goodhart). Với verifier yếu, policy có thể tối ưu bằng cách thêm số đúng vào cuối hoặc dùng dấu trừ Unicode như `NEW_EXPLOIT`, thay vì tính đúng hơn.
- Reward train đo trên chính phân bố train: DAPO đạt correctness 0,996 trên train. Nó không nói gì về họ bài mới; phải đo trên held-out bằng verifier chặt.

## 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22.

| Phương pháp | Khi nào chọn | Tín hiệu cần thu | Ví dụ |
|---|---|---|---|
| **RLVR** | Đáp án kiểm chứng tự động được, rẻ và chính xác | Một verifier chấm 0/1 hoặc điểm số: so số, chạy unit test, kiểm schema | Tính tồn kho ròng như bài này; sinh SQL kiểm bằng kết quả truy vấn; code có test; JSON đúng schema |
| **SFT** | Có (hoặc tạo được) đáp án mẫu chất lượng, nhưng không có verifier tự động; cần dạy định dạng hoặc kiến thức mới | Cặp (prompt, câu trả lời mẫu) do chuyên gia viết hoặc lọc | Dạy model viết biên bản kiểm kê theo mẫu công ty; trả lời theo quy trình nội bộ |
| **DPO** | Chất lượng là chủ quan, khó viết đáp án mẫu hay verifier, nhưng người dùng dễ so sánh hai câu trả lời | Cặp ưa thích (chosen, rejected) cho cùng một prompt | Giọng điệu trả lời khách hàng; chọn bản tóm tắt báo cáo kho dễ đọc hơn |

Thực tế hay kết hợp: SFT trước để model nắm định dạng, rồi RLVR nếu có verifier, hoặc DPO nếu chỉ có preference. Trong bài này, base đã đúng format 99,5%, nên có thể bỏ qua SFT và dùng thẳng RLVR.

## Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng

- **Công cụ:** Claude Code (model Claude Opus 5.5) chạy trong VS Code.
- **Phần việc AI đã làm:**
  - Đọc đề và tóm tắt yêu cầu.
  - Viết code các hàm TODO trong `rlvr/data.py`, `rlvr/verifiers.py`, `rlvr/rewards.py`, `rlvr/objectives.py`, `rlvr/profiles.py`, `rlvr/dynamic_sampling.py`, `rlvr/metrics.py`, `rlvr/hacking.py`.
  - Viết các negative case, `NEW_EXPLOIT` và `submission/stretch/patched_weak_verifier.py`.
  - Gợi ý 5 threshold kèm lý do trước khi lock protocol.
  - Chạy các lệnh kiểm tra, tính số liệu từ log và kết quả eval.
  - Soạn bản nháp `REPORT.md` và `REFLECTION.md`.
- **Phần học viên tự làm:**
  - Chạy notebook train và sinh completion trên Kaggle (pha dev và held-out), tải và giải nén kết quả.
  - Commit và push theo từng checkpoint.
  - Duyệt và chấp nhận threshold trước khi lock.
  - Đọc lại báo cáo.
- **Cách kiểm lại:**
  - Mọi code qua `python run.py check CP0`–`CP5`, có `--with-own` cho CP3 và CP4.
  - `trace` khớp số ghi lúc train; `eval` held-out chấm lại khớp `results/metrics.json`.
  - Kiểm thêm C1 trên 60/60 dòng `hack_bank`.
  - Mỗi con số trong báo cáo được tính lại từ tệp nguồn ghi kèm.
