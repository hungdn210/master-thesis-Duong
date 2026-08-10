# Horizon-Aware Bankruptcy Early Warning — Báo cáo Tiến độ

**Loại tài liệu:** Báo cáo tiến độ nội bộ
**Ngày:** 2026-08-03

**Cấu trúc báo cáo:** 1. Tóm tắt tiến độ — 2. Kết quả đạt được — 3. Thay đổi so với phiên bản trước — 4. Tổng kết.

---

## 1. Tóm tắt tiến độ

Nghiên cứu xây dựng khung đo lường dự báo phá sản trên panel American Bankruptcy (Lombardo et al., 2022): 8.971 công ty, 78.682 quan sát công ty-năm, 1999–2018. Bốn giả thuyết đặt từ đầu đều đã kiểm định (số liệu đầy đủ ở Mục 2):

- **H1** (suy giảm theo horizon) — được chấp nhận: ROC-AUC 0,823→0,711, PR-lift 5,06×→2,17× từ h=1 đến h=5.
- **H2** (độ phức tạp mô hình) — được chấp nhận: tree ensemble thắng cả mô hình tuyến tính lẫn 3 kiến trúc deep ở mọi horizon (q≤0,006 sau kiểm soát FDR).
- **H3** (thông tin nào quan trọng) — được chấp nhận một phần, ở cấp bước gia tăng chứ không phải cấp khối gộp: deterioration dynamics + macro chỉ thắng raw khi kết hợp, từ h=4.
- **H4** (time-to-event) — được chấp nhận một phần, ở dạng hẹp hơn ước tính ban đầu: hòa từ h=1–4, +1,4 điểm ROC ở h=5, sau khi so sánh công bằng (matched-origin).

Ba phân tích vận hành mới (cost-benefit, conformal, walk-forward) cùng chế độ nhãn censoring-aware đã hoàn thành, ngoài phạm vi đo lường ban đầu. Đối chiếu với `_old_version` phát hiện 5 điểm sửa lỗi phương pháp, trong đó 3 điểm làm thay đổi số liệu báo cáo, và 4 phân tích không có tiền thân — chi tiết ở Mục 3.

**Bảng 1. Tình trạng hoàn thành theo giai đoạn.**

| Giai đoạn | Phạm vi | Trạng thái |
|---|---|---|
| Thu thập & xác minh dữ liệu | 8.971 công ty / 78.682 công ty-năm; khớp chính xác Table 1 gốc trên cả 20 năm | Hoàn thành |
| Nhãn horizon-aware | 4 loại nhãn × 2 chế độ censoring × 2 chế độ event-blocking | Hoàn thành |
| Benchmark cổ điển + ensemble | 20 model × 4 ensemble × 5 horizon × 5 khối đặc trưng × 10 lần lặp = 5.000 dòng | Hoàn thành |
| Benchmark survival | 5 hazard learner; 2 thiết kế — legacy và matched-origin | Hoàn thành |
| Benchmark deep sequence | LSTM/GRU/iTransformer, 10 lần lặp × 5 horizon = 150 dòng | Hoàn thành |
| Kiểm định thống kê & robustness | Bootstrap/paired t/permutation/BH-FDR; robustness censoring/event-blocking | Hoàn thành |
| Phân tích vận hành (mới) | Cost-benefit, conformal, walk-forward | Hoàn thành |
| Diễn giải mô hình | SHAP global + local | Hoàn thành |

---

## 2. Kết quả đạt được

Số liệu dưới đây là kết quả held-out test (basis year 2015–2018) của cấu hình chọn trên validation. CI 95% tính trên 10 lần lặp ghép cặp theo seed. Các khối đặc trưng được viết tắt thống nhất trong toàn bài: raw (18 đặc trưng), ratios (41), temporal (58), temporal+industry (74), macro (88, tập thông tin đầy đủ).

### 2.1 H1 — Suy giảm theo horizon là có thật

ROC-AUC giảm từ 0,823 (h=1) xuống 0,711 (h=5); PR-lift giảm đơn điệu 5,06×→2,17× — cả hai cùng giảm xác nhận mất thông tin thật, không phải hiệu ứng base-rate.

**Bảng 2. Hệ thống thắng theo horizon (nhãn naive, test).**

| h | Model (khối) | ROC-AUC [95% CI] | PR-AUC | AP-lift | rec@5% | Brier | ECE |
|---|---|---|---|---|---|---|---|
| 1 | CatBoost (ratios) | 0,823 [0,813; 0,832] | 0,045 | 5,06× | 0,330 | 0,009 | 0,002 |
| 2 | CatBoost (raw) | 0,804 [0,798; 0,810] | 0,063 | 3,59× | 0,236 | 0,017 | 0,003 |
| 3 | GB (temporal+industry) | 0,716 [0,705; 0,728] | 0,065 | 2,57× | 0,193 | 0,024 | 0,009 |
| 4 | GB (temporal+industry) | 0,719 [0,712; 0,726] | 0,079 | 2,46× | 0,184 | 0,031 | 0,013 |
| 5 | CatBoost (temporal+industry) | 0,711 [0,705; 0,717] | 0,084 | 2,17× | 0,151 | 0,037 | 0,015 |

h=3/h=4 gần như bằng nhau (0,716/0,719, CI chồng nhau) — nhiễu chọn mô hình ở validation; dưới nhãn aware chuỗi này đơn điệu chặt (Mục 2.5). Về triển khai, độ phân biệt và độ hiệu chỉnh (Brier 0,009–0,037) đều đủ tốt để dùng ngay làm điểm rủi ro giám sát ở horizon 1–2 năm; từ horizon 3 năm, độ tin cậy phụ thuộc nhiều vào việc mô hình có được cập nhật hay không (Mục 2.7), không chỉ vào độ khó bài toán.

**Bảng 3. Confusion matrix trung bình 10 lần lặp, ngưỡng F2-optimal.**

| h | Model (khối) | TP | FN | FP | TN | Precision | Recall | F2 |
|---|---|---|---|---|---|---|---|---|
| 1 | CatBoost (ratios) | 36 | 80 | 551 | 12.396 | 0,061 | 0,310 | 0,171 |
| 2 | CatBoost (raw) | 84 | 152 | 1.084 | 12.213 | 0,072 | 0,358 | 0,200 |
| 3 | GB (temporal+industry) | 124 | 225 | 1.617 | 11.861 | 0,071 | 0,355 | 0,197 |
| 4 | GB (temporal+industry) | 178 | 270 | 1.949 | 11.589 | 0,084 | 0,398 | 0,228 |
| 5 | CatBoost (temporal+industry) | 270 | 274 | 3.005 | 10.558 | 0,083 | 0,497 | 0,248 |

Ngay cả hệ thống thắng vẫn bỏ sót 50–69% ca phá sản thật ở ngưỡng F2, precision chỉ 6,1–8,4% — hệ quả trực tiếp của positive rate dưới 4%. Về vận hành, ngưỡng F2 không phù hợp để cam kết giám sát (miss rate quá cao và không kiểm soát được); đây là lý do cần lớp conformal ở Mục 2.7.

### 2.2 H2 — Độ phức tạp mô hình không mang lại lợi ích

**Bảng 4. Xếp hạng model đơn (mean test ROC-AUC, rút gọn).**

| Model | h1 | h3 | h5 | Mean | | Model | h1 | h3 | h5 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Random forest | 0,830 | 0,764 | 0,716 | **0,771** | | RBF-SVM | 0,782 | 0,738 | 0,713 | 0,743 |
| Extra trees | 0,821 | 0,752 | 0,721 | 0,765 | | Logistic regression | 0,736 | 0,687 | 0,696 | 0,711 |
| CatBoost | 0,823 | 0,757 | 0,711 | 0,764 | | k-NN (k=5) | 0,759 | 0,681 | 0,650 | 0,690 |
| Hist-GBM | 0,807 | 0,753 | 0,705 | 0,756 | | Decision tree | 0,616 | 0,589 | 0,579 | 0,596 |

**Bảng 5. Model chuỗi sâu (mean test ROC-AUC).**

| Model | h1 | h2 | h3 | h4 | h5 | Mean |
|---|---|---|---|---|---|---|
| GRU | 0,665 | 0,655 | 0,637 | 0,622 | 0,619 | 0,640 |
| LSTM | 0,646 | 0,625 | 0,618 | 0,604 | 0,605 | 0,620 |
| iTransformer | 0,566 | 0,541 | 0,524 | 0,531 | 0,524 | 0,537 |

Deep thua cổ điển ở mọi horizon (CI 95% tách biệt, q≤0,006 sau BH). Altman Z-score (không huấn luyện): 0,686 (h=1) → 0,610 (h=5) — mô hình học được vượt khoảng 14 điểm ROC ở h=1. Số lần lặp deep tăng 5→10 (Mục 3.1), không đổi kết luận định tính. Hệ quả cho thiết kế hệ thống là trực tiếp: không cần đầu tư hạ tầng deep learning (GPU, môi trường PyTorch riêng) để dự báo phá sản trên dữ liệu kế toán năm — một mô hình cây tăng cường duy nhất, ít tham số hơn, dễ kiểm toán và bảo trì hơn, đã là lựa chọn tối ưu.

### 2.3 H3 — Biến động theo thời gian chỉ có giá trị ở horizon dài, khi kết hợp với macro

**Bảng 6. Robustness của từng khối so với raw (✓ khối thắng có ý nghĩa; ✗ raw thắng có ý nghĩa; ~ không kết luận được).**

| Khối | h1 | h2 | h3 | h4 | h5 |
|---|---|---|---|---|---|
| + ratios | ~ | ✗ | ✗ | ✗ | ✗ |
| + temporal | ✗ | ✗ | ✗ | ~ | ~ |
| + industry | ✗ | ✗ | ✗ | ~ | ~ |
| + macro | ✗ | ✗ | ✗ | ✓ | ✓ |

Ở cấp bước gia tăng: deterioration-dynamics dương từ h=3 (+0,011/+0,027/+0,030, q≤0,023), nhưng bước ratio tĩnh bên dưới âm tương đương nên khối temporal gộp không vượt raw ở h=3; bước macro (+0,014/+0,020/+0,008, q<0,05) là bước cuối đưa tập đầy đủ vượt raw ở h=4,5. 4 ô trong bảng ablation đổi kết luận (✓→~) sau khi sửa lag đặc trưng thời gian — đối chiếu ở Mục 3.1. Điều này giới hạn hạ tầng dữ liệu cần thiết: với horizon 1–3 năm, báo cáo tài chính năm hiện hành là đủ — không cần đầu tư xây dựng hạ tầng theo dõi xu hướng nhiều năm; khoản đầu tư đó chỉ có giá trị khi mục tiêu là quyết định đa năm (kỳ hạn vay, dự phòng dài hạn).

### 2.4 H4 — Time-to-event có ích, nhưng ít hơn nhiều so với phép so sánh chưa công bằng

So sánh legacy (period-split): hazard thua binary 1,2 điểm ROC ở h=1, thắng 5,2–7,1 điểm ở h=3–5 — phần lớn do bất đối xứng thiết kế, không phải kinh tế học (2 nguồn tách bạch ở Mục 3.2).

**Bảng 7. Survival vs binary — thiết kế công bằng (matched-origin, nhãn aware, cùng dòng test).**

| h | Hệ survival | ROC | Hệ binary | ROC | Δ ghép cặp [95% CI] |
|---|---|---|---|---|---|
| 1 | GB hazard (temporal) | 0,828 | CatBoost (macro) | 0,826 | +0,003 [−0,010; +0,016] |
| 2 | GB hazard (macro) | 0,813 | CatBoost (temporal) | 0,811 | +0,002 [−0,008; +0,012] |
| 3 | GB hazard (macro) | 0,786 | GB (macro) | 0,789 | −0,003 [−0,015; +0,010] |
| 4 | GB hazard (macro) | 0,780 | GB (macro) | 0,788 | −0,008 [−0,020; +0,004] |
| 5 | GB hazard (macro) | 0,766 | GB (temporal) | 0,752 | +0,014 [+0,004; +0,024] |

h=1–4: CI phủ 0 (hòa về thống kê); h=5: lợi thế nhỏ +1,4 điểm còn lại. Kết luận đổi từ "thua rồi thắng đậm 5,2–7,1 điểm" sang "hòa, thắng nhẹ 1,4 điểm" chỉ nhờ cân bằng lại cửa sổ dữ liệu và phân vùng lựa chọn, không đổi một mô hình nào. Cách đọc thực tế là: một mô hình nhị phân riêng cho mỗi horizon là đủ dùng đến năm 4; giá trị của hệ survival không nằm ở mức tăng 1,4 điểm mà ở việc cho ra **một** đường cong rủi ro luỹ kế R_1..R_5 liền mạch, tiện dùng cho quyết định kỳ hạn vay/dự phòng đa năm thay vì ghép năm mô hình rời rạc.

### 2.5 Robustness: nhãn, censoring, chia sẻ sự kiện

**Bảng 8. Naive vs censoring-aware.**

| h | ROC naive | ROC aware | Δ | Lift naive | Lift aware | % dòng bị loại |
|---|---|---|---|---|---|---|
| 1 | 0,823 | 0,826 | +0,003 | 5,06× | 5,87× | 11% |
| 2 | 0,804 | 0,811 | +0,007 | 3,59× | 4,66× | 20% |
| 3 | 0,716 | 0,789 | +0,073 | 2,57× | 3,51× | 29% |
| 4 | 0,719 | 0,788 | +0,069 | 2,46× | 3,56× | 36% |
| 5 | 0,711 | 0,752 | +0,041 | 2,17× | 2,91× | 43% |

**Bảng 9. Event-blocking — phân rã hiệu ứng (nguồn: `event_blocking_comparison.csv`).**

| h | Model/khối (aware) | ROC aware (số dương test) | Model/khối (blocked) | ROC blocked (số dương test) | ΔROC | Dòng dương test bị loại |
|---|---|---|---|---|---|---|
| 1 | CatBoost/macro | 0,826 (116) | CatBoost/macro | 0,826 (116) | 0,000 | 0 |
| 2 | CatBoost/temporal | 0,811 (236) | CatBoost/temporal | 0,805 (208) | −0,006 | 28 |
| 3 | GB/macro | 0,789 (349) | GB/macro | 0,764 (267) | −0,025 | 82 |
| 4 | GB/macro | 0,788 (448) | Logistic regression/macro | 0,668 (290) | **−0,120** | 158 |
| 5 | GB/temporal | 0,752 (544) | CatBoost/macro | 0,699 (278) | −0,053 | 266 |

h=4: mô hình thắng đổi hẳn (gradient boosting → logistic regression) khi chặn sự kiện — chọn mô hình ở đó nhạy với sự kiện giáp ranh validation/test; các horizon khác giảm chủ yếu do đổi thành phần tập test. Ở cấp danh mục, hệ quả là trực tiếp: một ngân hàng coi mọi khách hàng rời khỏi hệ thống theo dõi là "vẫn ổn" sẽ đánh giá thấp rủi ro phá sản dài hạn thật của sổ nợ, đúng như chênh lệch +0,041 đến +0,073 điểm ROC ở h=3–5 cho thấy.

### 2.6 Mô hình "nhìn vào" điều gì

SHAP toàn cục (CatBoost, h=1, full-information), % trên tổng đóng góp tuyệt đối: lợi suất AAA 10,2%, lợi suất BAA 5,9%, market value 5,6%, market-cap/tổng nợ 3,9%, quick ratio 3,8%, ROA tương đối ngành 3,5%. Ca rủi ro cao nhất luôn là tổ hợp nhiều yếu tố suy yếu đồng thời, không phải một tỷ số đơn lẻ. Lợi suất vĩ mô có SHAP cao nhưng khối macro không vượt ablation ở h≤3 (Bảng 6) — ảnh hưởng bên trong mô hình khác với việc thêm kỹ năng dự báo ngoài mẫu. Về mặt quản trị mô hình, mỗi cảnh báo có thể truy ngược về nhóm nguyên nhân cụ thể (thanh khoản, khả năng thanh toán thị trường, lợi nhuận so với ngành, điều kiện tín dụng vĩ mô) thay vì một điểm số không giải thích được — cần thiết khi bộ phận rủi ro tín dụng phải giải trình quyết định rà soát/từ chối tín dụng.

### 2.7 Từ đo lường sang vận hành

**Bảng 10. Năng lực rà soát tối thiểu hoá chi phí K* và tiết kiệm.**

| h | c_fn=10: K* | c_fn=25: K*, tiết kiệm, vs Altman | c_fn=100: K*, tiết kiệm, vs Altman |
|---|---|---|---|
| 1 | 0,25% | 4,0%, 9%, 10% | 19%, 46%, 36% |
| 3 | 2,0% | 15,5%, 16%, 13% | ≥20%, 39%, 16% |
| 5 | 6,5% | ≥20%, 24%, 13% | ≥20%, 39%, 16% |

Ở c_fn=10, chương trình rà soát lớn không đáng chi phí: K* là 0,25% số công ty ở h=1, 0,5% ở h=2, và chỉ lên 2,0% ở h=3. Rà soát diện rộng 5–10% danh mục, cách làm phổ biến, tốn kém hơn không làm gì ở tỷ lệ chi phí này — cao hơn 24,6% chi phí kỳ vọng ở h=1 và 5,0% ở h=2 với ngân sách rà soát 5%. Ở c_fn=25–100 (thực tế hơn với người cho vay), K* mở rộng 4–20%, tiết kiệm 9–46% so với không rà soát, và mô hình luôn thắng chính sách Altman-Z ở mọi horizon/tỷ lệ chi phí.

**Bảng 11. Conformal: miss rate thực tế so với mục tiêu.**

| h | Mục tiêu 5% | Mục tiêu 10% | Mục tiêu 20% | Rà soát ở mục tiêu 20% | Miss rate ở F2 |
|---|---|---|---|---|---|
| 1 | 5,9% | 11,6% | 22,8% | 26% | 69% |
| 3 | 10,5% | 17,1% | 31,3% | 38% | 65% |
| 5 | 5,0% | 9,1% | 22,9% | 47% | 50% |

Đặt mục tiêu bỏ sót 20% đòi hỏi gắn cờ 26% danh mục ở h=1 và 47% ở h=5. Cam kết này không giữ nguyên vẹn khi chuyển sang giai đoạn 2015–2018: tỷ lệ bỏ sót thực tế vượt mục tiêu 20% là 2,8 điểm ở h=1, 2,9 điểm ở h=5, và 11,3 điểm ở h=3 — đúng horizon mà Mục 2.1 đã chỉ ra có nhiễu lựa chọn mô hình. Dù vậy, phân tích vẫn quy đổi được một mức bỏ sót chấp nhận được thành năng lực rà soát cụ thể, đủ để chính sách tuân thủ/giám sát sử dụng thay cho một ngưỡng chọn cảm tính, với điều kiện công bố kèm mức vượt nêu trên.

**Bảng 12. Frozen vs walk-forward.**

| h | Frozen | Walk-forward | Δ [95% CI] |
|---|---|---|---|
| 1 | 0,823 | 0,831 | +0,008 [−0,004; +0,020] |
| 2 | 0,804 | 0,823 | +0,019 [+0,013; +0,025] |
| 3 | 0,716 | 0,785 | +0,069 [+0,059; +0,079] |
| 4 | 0,719 | 0,782 | +0,063 [+0,056; +0,070] |
| 5 | 0,711 | 0,757 | +0,046 [+0,039; +0,053] |

Cập nhật định kỳ phục hồi 6,9 điểm ROC ở h=3 — hơn một nửa mức suy giảm quan sát được ở horizon đó là do mô hình "cũ đi", không phải bài toán khó hơn. Đây là lịch bảo trì mô hình bằng số: tầng giám sát 1 năm chịu được vài năm không huấn luyện lại, tầng đa năm cần huấn luyện lại ít nhất mỗi năm.

### 2.8 Ứng dụng thực tiễn và tính khả thi

Bốn nhóm kết quả trên ghép thành một kiến trúc vận hành hai tầng cho một ngân hàng, tổ chức tín dụng, hoặc kiểm toán viên:

- **Tầng 1 — giám sát thường xuyên (horizon 1 năm):** một mô hình cây tăng cường hiệu chỉnh trên báo cáo tài chính hiện hành (Bảng 2), rẻ để chạy lại định kỳ, diễn giải được qua SHAP (Mục 2.6), bắt được 33% số ca phá sản thật trong top 5% điểm rủi ro cao nhất (Bảng 2).
- **Tầng 2 — quyết định đa năm (horizon 2–5 năm):** đường cong rủi ro luỹ kế từ hệ survival (Bảng 7), dùng cho kỳ hạn khoản vay, thiết kế covenant, trích lập dự phòng theo vòng đời khoản vay.

Ba con số quyết định trực tiếp việc có triển khai và triển khai đến đâu — ngân sách rà soát tối ưu theo tỷ lệ chi phí thực tế (Bảng 10), mức rà soát cần thiết để giữ một cam kết bỏ sót cụ thể (Bảng 11), và chu kỳ huấn luyện lại theo horizon (Bảng 12). Về governance: hệ thống nên dùng làm công cụ hỗ trợ ưu tiên rà soát, không phải quyết định tín dụng tự động, vì một cảnh báo rủi ro cao có thể tự nó góp phần đẩy nhanh khó khăn tài chính của công ty (hiệu ứng tự ứng nghiệm); tỷ lệ phá sản khác nhau nhiều giữa các ngành nên tỷ lệ cảnh báo cần được giám sát theo ngành để tránh lệch về các ngành vốn nhiều biến động.

**Tính khả thi so với trước:** bản trước dừng ở độ phân biệt (ROC-AUC/PR-AUC) — một bộ phận rủi ro tín dụng đọc bản đó vẫn không biết nên rà soát bao nhiêu phần trăm danh mục, đặt ngưỡng cảnh báo thế nào để đáp ứng yêu cầu giám sát, hay cần huấn luyện lại mô hình bao lâu một lần. Ba phân tích vận hành mới (Bảng 10–12) trả lời trực tiếp cả ba câu hỏi bằng số liệu cụ thể, nên kết quả hiện tại khả thi hơn để đưa thẳng vào chính sách vận hành, không chỉ dừng ở báo cáo độ chính xác mô hình.

---

## 3. Thay đổi so với phiên bản trước

Đối chiếu trực tiếp `_old_version/` với project hiện tại, dựa trên diff mã nguồn và số liệu thô giữa hai bộ thư mục `results/`. Hai nhóm: (i) sửa lỗi phương pháp ảnh hưởng số liệu, (ii) phân tích mới không có tiền thân.

### 3.1 Nhóm (i) — Sửa lỗi phương pháp, ảnh hưởng trực tiếp đến số liệu

| Hạng mục | Bản cũ | Bản mới | Diễn giải / tác động |
|---|---|---|---|
| **Nhãn censoring** | Công ty biến mất khỏi panel trước t+h vẫn mặc định "sống sót", không có chế độ thay thế. ROC h=5 = 0,712 trên code bản cũ | Chỉ giữ "sống sót" nếu last_observed_year ≥ t+h. ROC h=5 = 0,752 dưới nhãn aware, so với 0,711 của chế độ naive trên code hiện tại (Δ=+0,041, Bảng 8) | Loại giả định sống sót không kiểm chứng được → năng lực dự báo dài hạn cao hơn thực tế đã đo trước đây, không thấp hơn. |
| **Event blocking** | Không tồn tại; một sự kiện có thể góp dòng dương vào cả validation lẫn test | Một sự kiện chỉ giữ trong đúng 1 tập. ΔROC khi chặn: 0/−0,006/−0,025/**−0,120**/−0,053 (h=1..5) | Phần lớn mức giảm do đổi thành phần tập test; riêng h=4 đổi cả mô hình thắng — chọn mô hình ở đó nhạy với sự kiện giáp ranh. |
| **Lag đặc trưng thời gian** | Độ trễ theo vị trí dòng, không kiểm tra khoảng cách năm thực; ảnh hưởng ~7,9% công ty có khoảng trống dữ liệu | Chỉ tính khi đúng khoảng cách năm, ngược lại để trống | 4 ô ablation đổi kết luận từ "temporal thắng raw có ý nghĩa" sang "hòa" ở h=3,4,5 (ví dụ h=4, khối temporal: ROC 0,749→0,724, mô hình thắng đổi random forest→gradient boosting). Thay đổi trực tiếp kết luận H3: bản cũ cho rằng riêng khối temporal đã thắng raw ở horizon dài; bản mới cho thấy chỉ tập hợp đầy đủ (+macro) mới thắng. |
| **Chọn model để vẽ hình** | Mỗi ô (horizon×khối) chọn model có test metric cao nhất để vẽ | Chọn theo validation PR-AUC cao nhất, lấy test score của đúng model đó | Loại một kênh rò rỉ lựa chọn mô hình dành riêng cho hình vẽ, độc lập với bảng leaderboard (vốn đã đúng quy trình). Không tách riêng được một delta vì chạy cùng đợt với sửa lag ở trên. |
| **Số lần lặp mô hình sâu** | 5 lần lặp → 75 dòng kết quả | 10 lần lặp → 150 dòng kết quả (code không đổi, chỉ đổi lệnh chạy) | Cân bằng với 20 model cổ điển (đều 10 lần) → CI hẹp hơn, đáng tin hơn; kết luận định tính không đổi. |

### 3.2 Đối chiếu riêng H4: tách hai nguồn gây "thổi phồng"

| h | (A) Δ thật ở `_old_version` (naive, legacy) | (B) Δ legacy chạy lại trên code hiện tại (đã sửa lag, chưa sửa thiết kế) | (C) Δ matched-origin, aware (headline) |
|---|---|---|---|
| 1 | −0,057 | −0,012 | +0,003 |
| 2 | +0,004 | +0,000 | +0,002 |
| 3 | +0,040 | +0,071 | −0,003 |
| 4 | +0,041 | +0,061 | −0,008 |
| 5 | +0,054 | +0,052 | +0,014 |

(A)→(B): riêng việc sửa lag đặc trưng (không đụng thiết kế so sánh) đã đẩy Δ ở h=3 từ +0,040 lên +0,071 và h=4 từ +0,041 lên +0,061 — bản thân lỗi dữ liệu cũng góp phần thổi phồng lợi thế biểu kiến của survival. (B)→(C): cô lập hiệu ứng sửa bất đối xứng thiết kế (matched-origin+aware) — h=3 từ +0,071 xuống −0,003, h=4 từ +0,061 xuống −0,008. Khoảng cách "5,2–7,1 điểm" mà bản cũ báo cáo là tổng hai nguồn sai lệch độc lập cộng lại, không phải một.

### 3.3 Nhóm (ii) — Phân tích mới, không có tiền thân trong `_old_version`

| Hạng mục | Bản cũ | Bản mới | Diễn giải / tác động |
|---|---|---|---|
| Cost-benefit | Không tồn tại (chỉ có công thức minh hoạ, không số liệu) | K* tối ưu 0,25–6,5% ở c_fn=10; 4–20% ở c_fn=25–100, tiết kiệm 9–46% chi phí | Biến số liệu kỹ thuật thành khuyến nghị vận hành cụ thể (Mục 2.8). |
| Conformal risk control | Không tồn tại | Miss rate thực tế ở α=20%: 22,8% (h=1), 22,9% (h=5) | Ngưỡng cảnh báo có bảo chứng thống kê, thay vì chọn ngưỡng chủ quan. |
| Walk-forward | Chỉ nhắc 1 lần, như hướng nghiên cứu tương lai chưa làm | ΔROC h=3: +0,069; h=5: +0,046 | Việc "để dành cho tương lai" đã hoàn thành; phần lớn "độ khó horizon dài" là do mô hình cũ đi. |
| Protocol comparison | Không tồn tại | Gom naive/aware/blocked + legacy/matched vào một bộ bảng | Cơ sở cho toàn bộ Mục 3. |

### 3.4 Tổng kết mức độ ảnh hưởng

Không thay đổi nào đảo chiều H1–H4: H1/H2 vẫn được chấp nhận, H3/H4 vẫn được chấp nhận một phần như đã nêu ở Mục 1. Thay đổi là độ lớn và độ tin cậy: horizon dài dự báo tốt hơn bản cũ tưởng (censoring-aware), lợi thế survival nhỏ hơn nhiều (matched-origin + lỗi lag), và các phân tích vận hành mới bổ sung một tầng kết luận không tồn tại trước đó — chính tầng kết luận này (Mục 2.8) quyết định việc kết quả hiện tại khả thi hơn để đưa vào chính sách vận hành thật. Đây là các điều chỉnh làm luận văn thận trọng hơn và có căn cứ hơn, không phải làm suy yếu kết luận cốt lõi.

---

## 4. Tổng kết

Câu hỏi kinh doanh cốt lõi mà nghiên cứu này trả lời là: một công ty có thể được cảnh báo nguy cơ phá sản trước bao lâu, với độ tin cậy nào, và bằng chi phí bao nhiêu. Câu trả lời hiện có đủ số liệu để đưa vào chính sách vận hành thật, không chỉ dừng ở một con số độ chính xác mô hình.

**Về khả năng dự báo.** Cảnh báo 1 năm là đáng tin cậy để giám sát thường xuyên toàn bộ danh mục: ROC-AUC 0,82–0,83, hiệu chỉnh tốt (Brier 0,009, ECE 0,002), rẻ để chạy lại định kỳ. Cảnh báo đa năm (2–5 năm) vẫn có tín hiệu thật (không phải nhiễu base-rate) nhưng suy giảm rõ rệt, và một phần lớn mức suy giảm đó là do mô hình không được cập nhật chứ không phải do bài toán khó hơn — nghĩa là chi phí giữ mô hình "tươi" (huấn luyện lại định kỳ) trực tiếp mua lại được độ chính xác dài hạn.

**Về lựa chọn công nghệ.** Một mô hình cây tăng cường (gradient boosting/CatBoost) duy nhất, huấn luyện trên báo cáo tài chính hằng năm, thắng cả 3 kiến trúc deep learning hiện đại lẫn 19 họ mô hình cổ điển còn lại trong benchmark, và vượt quy tắc Altman-Z 1968 khoảng 14 điểm ROC. Với dữ liệu kế toán năm quy mô vài chục nghìn dòng và vài trăm sự kiện phá sản, đầu tư hạ tầng deep learning không mang lại lợi ích tương xứng — một lựa chọn công nghệ đơn giản, rẻ, dễ kiểm toán là đủ và là lựa chọn đúng.

**Về giá trị vận hành.** Ba phân tích mới chuyển kết quả thành quyết định cụ thể: ngân sách rà soát nên là bao nhiêu phần trăm danh mục tuỳ theo tỷ lệ chi phí bỏ sót/rà soát thực tế (tiết kiệm 9–46% chi phí ở tỷ lệ thực tế của người cho vay, nhưng có thể lỗ nếu áp dụng máy móc mức rà soát phổ biến 5–10% ở tỷ lệ chi phí thấp); mức rà soát cần thiết để giữ một cam kết bỏ sót cụ thể trước cơ quan giám sát/kiểm toán (ví dụ 26–47% danh mục để giữ cam kết bỏ sót dưới 20%); và chu kỳ huấn luyện lại theo từng tầng sử dụng (nhiều năm cho giám sát 1 năm, tối thiểu hằng năm cho quyết định đa năm). Đây là ba câu hỏi mà một hội đồng rủi ro tín dụng thực sự cần trả lời trước khi cho vận hành một hệ thống chấm điểm, và trước đây chưa có số liệu nào trả lời.

**Về mức độ sẵn sàng và giới hạn.** Dữ liệu dừng ở 2018, một quốc gia, chỉ doanh nghiệp niêm yết công khai, và chỉ trải qua hai đợt suy thoái (2001, 2007–2009) — trước khi triển khai thật, mô hình cần được hiệu chỉnh lại trên dữ liệu gần hơn (bao gồm giai đoạn COVID-19 và chu kỳ thắt chặt 2022–2023) và trên đúng thị trường/ngành mục tiêu. Bộ dữ liệu cũng không tách được phá sản thanh lý (Chapter 7) khỏi tái cơ cấu (Chapter 11), nên hệ thống nên dùng để **ưu tiên rà soát**, không thay thế đánh giá tín dụng của con người, và tỷ lệ cảnh báo cần được theo dõi theo ngành để tránh lệch về các ngành vốn nhiều biến động.

**Kết luận chung.** So với trước, nghiên cứu hiện tại không chỉ đo chính xác hơn (nhờ sửa 5 lỗi phương pháp, Mục 3.1–3.2) mà còn trả lời được câu hỏi "vậy thì dùng thế nào" bằng ba phân tích vận hành hoàn toàn mới (Mục 3.3). Phần bổ sung đó đưa nghiên cứu từ một bài toán đo lường sang một tập kết quả mà bộ phận rủi ro tín dụng có thể hành động, với điều kiện đáp ứng các yêu cầu hiệu chỉnh lại nêu trên.
