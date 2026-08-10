# So sánh chi tiết: bản cũ (master_dissertation) và bản cập nhật 26/07 (master_dissertation_current_26_07)

*Tài liệu này giải thích tất cả những gì đã thay đổi giữa hai bản, viết cho người không rành code, kèm giải thích vì sao mỗi thay đổi có ích cho luận văn.*

## Tóm tắt trong 3 câu

Bản 26/07 không đổi đề tài hay kết luận chính của luận văn (vẫn là dự báo phá sản doanh nghiệp theo nhiều mốc thời gian 1–5 năm). Nhưng bạn (hoặc Claude trong phiên làm việc trước) đã: (1) **tìm ra và sửa 5 lỗi phương pháp nghiên cứu** có thể khiến kết quả bị sai lệch hoặc bị đánh giá là thiếu chặt chẽ khi phản biện, (2) **bổ sung 4 phân tích hoàn toàn mới** biến luận văn từ "đo được mô hình tốt" thành "đo được mô hình tốt VÀ biết cách dùng nó trong thực tế", và (3) **dọn dẹp, tổ chức lại toàn bộ project** cho gọn gàng, chuyên nghiệp, dễ tái lập. Nhìn chung đây là một bước nâng cấp chất lượng học thuật rất đáng kể, không phải chỉnh sửa nhỏ.

---

## PHẦN 1 — Những lỗi nghiên cứu quan trọng đã được phát hiện và sửa

Đây là phần quan trọng nhất. Đây không phải là "dọn code cho đẹp" mà là những lỗi có thể ảnh hưởng đến việc kết quả luận văn có đáng tin hay không. Hội đồng phản biện luận văn thạc sĩ ngành Data/Business Analytics rất hay soi vào đúng những lỗi kiểu này.

### 1.1. Lỗi "công ty biến mất khỏi dữ liệu = công ty vẫn sống" (Censoring-aware labels)

**Vấn đề trước đây:** Dữ liệu công ty theo dõi từ 1999–2018. Nếu một công ty không phá sản nhưng cũng biến mất khỏi dữ liệu giữa chừng (ví dụ bị công ty khác mua lại, hoặc đơn giản là không còn được thu thập dữ liệu nữa), bản cũ **mặc định coi công ty đó là "còn sống"** ở mọi năm sau đó — kể cả những năm mà thực tế không ai biết công ty còn tồn tại hay không.

**Đã sửa:** Bản mới thêm một chế độ "censoring-aware" (nhận biết dữ liệu bị cắt cụt) — chỉ tính một công ty là "sống sót đã được xác nhận" nếu nó thực sự còn xuất hiện trong dữ liệu ở năm cần dự báo. Nếu không, dòng dữ liệu đó bị loại ra thay vì đoán bừa là "sống".

**Vì sao có ích:** Đây là lỗi thống kê kinh điển trong các nghiên cứu về "thời gian đến sự kiện" (giống như trong y khoa, nếu một bệnh nhân bỏ theo dõi giữa nghiên cứu, ta không thể mặc định là họ khỏe mạnh). Việc sửa lỗi này khiến kết quả đáng tin hơn — và thú vị là khi chạy lại, kết quả dự báo 5 năm **còn tốt hơn** bản cũ (AUC tăng từ 0.711 lên 0.752), vì trước đây các dòng dữ liệu "sống giả định" mơ hồ đã làm nhiễu tín hiệu thật.

### 1.2. Một vụ phá sản bị "lọt" vào cả 2 tập dữ liệu khác nhau (Event blocking)

**Vấn đề trước đây:** Mô hình được huấn luyện trên dữ liệu cũ, "hiệu chỉnh/chọn mô hình tốt nhất" trên một tập dữ liệu giữa, rồi mới "chấm điểm thật" trên tập dữ liệu mới nhất (giống thi thử rồi mới thi thật). Nhưng vì một công ty có thể tạo ra nhiều dòng dữ liệu trước khi phá sản (ví dụ báo cáo tài chính của 3 năm trước khi phá sản), đôi khi các dòng dữ liệu của CÙNG MỘT vụ phá sản lại bị chia vào cả tập "chọn mô hình" lẫn tập "thi thật" — giống như biết trước một phần đáp án của bài thi thật.

**Đã sửa:** Thêm chế độ "event blocking" — đảm bảo mọi dòng dữ liệu liên quan đến CÙNG MỘT vụ phá sản chỉ nằm trong đúng một tập (train/hiệu chỉnh/thi thật), không bị rải ra nhiều tập.

**Vì sao có ích:** Loại bỏ khả năng mô hình "nhìn trộm" đáp án, giúp con số hiệu năng báo cáo trong luận văn là con số thật, chịu được chất vấn khi bảo vệ.

### 1.3. Lỗi tính đặc trưng khi công ty bị thiếu năm dữ liệu (ảnh hưởng ~7.9% công ty)

**Vấn đề trước đây:** Một số đặc trưng dùng để dự báo là "xu hướng thay đổi" (ví dụ nợ tăng bao nhiêu so với năm trước, lợi nhuận có đang giảm không, độ biến động 3 năm gần nhất). Nếu một công ty có dữ liệu bị "đứt quãng" (ví dụ có dữ liệu năm 2003 rồi nhảy thẳng sang 2006, thiếu 2004–2005), code cũ vẫn lấy "dòng ngay phía trên" để so sánh — dù dòng đó thực ra cách nhau tận 3 năm chứ không phải 1 năm. Điều này khiến các đặc trưng "xu hướng" bị tính sai cho khoảng 7.9% số công ty.

**Đã sửa:** Bản mới kiểm tra đúng khoảng cách năm thực tế trước khi tính; nếu không đúng 1 năm (hoặc 2 năm, hoặc 3 năm tùy đặc trưng) liền kề, sẽ để trống (NaN) thay vì tính nhầm.

**Vì sao có ích:** Đây là lỗi chất lượng dữ liệu (data integrity), không phải lỗi rò rỉ — nhưng vẫn quan trọng không kém, vì nó ảnh hưởng trực tiếp đến độ chính xác của các đặc trưng "cảnh báo sớm" — đúng thứ luận văn đang muốn đo lường.

### 1.4. Phát hiện: kết luận "mô hình dự báo thời gian sống sót thắng mô hình phân loại nhị phân" từng bị thổi phồng

**Vấn đề trước đây:** Luận văn so sánh 2 cách tiếp cận: (a) mô hình phân loại nhị phân thông thường ("có phá sản trong X năm hay không") và (b) mô hình "phân tích sống sót" (survival analysis, dự báo cả đường cong rủi ro theo thời gian). Bản cũ kết luận mô hình (b) thắng rõ rệt ở các mốc thời gian trung và dài hạn. Nhưng khi kiểm tra lại kỹ, bạn phát hiện ra 2 mô hình này **không được so sánh công bằng**: mô hình sống sót được huấn luyện trên khoảng dữ liệu khác, và có thể "nhìn thấy" một phần dữ liệu hiệu chỉnh/kiểm tra mà mô hình còn lại không được thấy.

**Đã sửa:** Bản mới xây dựng lại cách so sánh "cùng gốc xuất phát" (matched-origin) — cả hai mô hình dùng đúng cùng dữ liệu huấn luyện, đúng cùng dòng dữ liệu để kiểm tra, đúng cùng cách chia tập. Kết quả công bằng cho thấy: hai cách tiếp cận **gần như ngang nhau** ở năm 1–4, mô hình sống sót chỉ nhỉnh hơn một chút (+1.4 điểm AUC) ở năm thứ 5.

**Vì sao có ích:** Đây là điểm nổi bật nhất về mặt học thuật của bản cập nhật — thay vì giữ một kết luận "đẹp nhưng có thể sai", bạn tự phát hiện và công khai sửa lỗi trong chính phát hiện trước đó của mình. Đây chính xác là điều một hội đồng phản biện đánh giá cao: tinh thần tự kiểm tra (self-audit) nghiêm túc, thay vì chọn giữ con số ấn tượng hơn.

### 1.5. Biểu đồ báo cáo trước đây từng "nhìn trộm" đáp án khi chọn mô hình để vẽ

**Vấn đề trước đây:** Khi vẽ biểu đồ so sánh các mô hình (ví dụ biểu đồ AUC theo từng mốc thời gian), bản cũ chọn — cho mỗi ô biểu đồ — mô hình nào **đạt điểm cao nhất trên chính tập dữ liệu "thi thật"** để vẽ lên. Điều này giống như thi xong rồi mới chọn bài làm tốt nhất để nộp — biểu đồ trông đẹp hơn thực tế.

**Đã sửa:** Bản mới chọn mô hình để vẽ dựa trên điểm số ở tập "hiệu chỉnh" (validation) — đúng quy trình chọn mô hình chuẩn — rồi mới lấy điểm "thi thật" của đúng mô hình đó để vẽ, không được chọn lại sau khi biết đáp án.

**Vì sao có ích:** Bảng số liệu (leaderboard) trong bản cũ vốn đã làm đúng quy trình này, nhưng các **biểu đồ** — thứ hay được đưa thẳng vào bài luận văn — thì chưa. Đây là lỗi tinh vi, dễ bị bỏ sót, nhưng sửa nó khiến các hình minh họa trong luận văn phản ánh đúng những gì một nhà nghiên cứu tuân thủ quy trình sẽ thực sự thấy được.

### 1.6. Đặt sai tên đặc trưng (ghi "2 năm" nhưng thực chất tính theo 1 năm)

Hai đặc trưng "nợ tăng trong 2 năm" và "lợi nhuận giảm trong 2 năm" thực ra trong code luôn được tính theo khoảng 1 năm. Bản mới đổi tên đúng thành "...1 năm" ở mọi nơi liên quan. Việc này tránh cho luận văn ghi sai thời gian đo lường của một đặc trưng — chi tiết nhỏ nhưng nếu hội đồng kiểm tra chéo số liệu với mô tả sẽ lộ ra ngay.

### 1.7. Cân bằng số lần chạy giữa mô hình học sâu (deep learning) và mô hình cổ điển

Trước đây mô hình học sâu (GRU/LSTM…) chỉ chạy lặp lại 5 lần trong khi mô hình cổ điển chạy 10 lần — khiến các kiểm định thống kê so sánh 2 nhóm mô hình bị mất cân bằng, làm khoảng tin cậy kém chính xác hơn. Bản mới chạy đều 10 lần cho cả hai, giúp các phép kiểm định ý nghĩa thống kê (statistical significance test) đáng tin cậy hơn.

---

## PHẦN 2 — Các phân tích hoàn toàn mới, nâng luận văn từ "đo mô hình" lên "ứng dụng thực tế"

Đây là 4 phân tích mới không hề tồn tại ở bản cũ — chiếm phần lớn khối lượng công việc mới, và là điểm cộng lớn cho một luận văn ngành Business Analytics (kết nối kỹ thuật với giá trị kinh doanh).

### 2.1. Conformal prediction — cam kết bằng thống kê về tỷ lệ "bỏ sót"

Đây là một kỹ thuật thống kê cho phép đưa ra **cam kết có căn cứ toán học** kiểu: "Chúng tôi đảm bảo hệ thống này bỏ sót không quá 20% số công ty thực sự sẽ phá sản." Script mới kiểm tra xem lời cam kết này có thực sự đúng khi áp dụng cho dữ liệu ở giai đoạn sau (2015–2018, một giai đoạn kinh tế khác với lúc huấn luyện) hay không, và cho biết: muốn giữ cam kết "bỏ sót dưới 20%" thì cần rà soát bao nhiêu phần trăm công ty (ví dụ ~25% ở mốc 1 năm, ~47% ở mốc 5 năm).

**Vì sao có ích:** Thay vì chọn ngưỡng cảnh báo một cách chủ quan, đây là cách đặt ngưỡng có bằng chứng thống kê đi kèm — rất phù hợp với luận văn về quản trị rủi ro, và theo agent nghiên cứu, đây có thể là lần đầu kỹ thuật này được áp dụng cho bài toán cảnh báo sớm phá sản doanh nghiệp.

### 2.2. Phân tích chi phí – lợi ích (Cost-benefit analysis)

Script này chuyển các con số kỹ thuật trừu tượng (AUC, độ chính xác…) thành ngôn ngữ mà một bộ phận quản trị rủi ro tín dụng thực sự dùng để ra quyết định: nếu bỏ sót một vụ phá sản tốn kém gấp 10 hay 25 lần chi phí rà soát một hồ sơ, thì nên rà soát bao nhiêu phần trăm công ty là tối ưu? Nó còn so sánh mô hình học máy với cách làm truyền thống (chỉ số Altman Z-score, ra đời từ 1968) và cho ra một phát hiện khá bất ngờ: ở mức chi phí thực tế, việc rà soát "top 5–10%" công ty rủi ro nhất — cách làm phổ biến — đôi khi lại **tốn kém hơn** cả việc không rà soát ai, trừ khi chi phí bỏ sót đủ lớn (khoảng 25 lần trở lên).

**Vì sao có ích:** Biến kết quả mô hình thành lập luận kinh doanh cụ thể, có số liệu, thay vì chỉ dừng ở "mô hình có AUC cao" — đúng tinh thần một luận văn Business Analytics.

### 2.3. Walk-forward analysis — mô hình có bị "hết hạn sử dụng" theo thời gian không?

Luận văn ban đầu huấn luyện mô hình một lần rồi đem test trên nhiều năm sau đó (gọi là mô hình "đông cứng" — frozen). Script mới so sánh cách này với việc huấn luyện lại định kỳ mỗi khi có dữ liệu mới (giống cách một ngân hàng thực sự vận hành mô hình). Kết quả: với dự báo 1 năm, việc "không cập nhật mô hình" gần như không ảnh hưởng gì; nhưng với dự báo 3–5 năm, mô hình đông cứng mất tới 4.5–7 điểm AUC so với mô hình được cập nhật — nghĩa là một phần lớn "độ khó dự báo dài hạn" tưởng là do bài toán khó, thực ra là do mô hình bị cũ đi theo thời gian.

**Vì sao có ích:** Đây là câu hỏi triển khai thực tế cực kỳ quan trọng mà nhiều luận văn học thuật bỏ qua — "mô hình này có còn dùng được sau vài năm không, hay phải huấn luyện lại?".

### 2.4. Protocol comparison — bản tổng hợp "kiểm tra chéo" mọi thay đổi ở Phần 1

Script này gom tất cả các so sánh "trước sửa lỗi vs sau sửa lỗi" (mục 1.1, 1.2, 1.4 ở trên) vào một chỗ, định lượng chính xác bao nhiêu phần trăm của kết luận cũ là do lỗi phương pháp, bao nhiêu là năng lực thật của mô hình.

**Vì sao có ích:** Đây chính là "lá chắn" cho luận văn trước các câu hỏi phản biện dạng "làm sao biết kết quả của bạn không bị rò rỉ dữ liệu/thiên lệch?" — bạn đã tự hỏi và tự trả lời trước.

### 2.5. Bộ 10 biểu đồ luận văn mới + script tự tạo báo cáo Word

Một script mới (`make_dissertation_figures.py`) tự động tạo ra đúng 10 biểu đồ dùng xuyên suốt luận văn (phân bố phá sản theo năm, độ suy giảm dự báo theo thời gian, biểu đồ hiệu chỉnh xác suất, so sánh các họ mô hình, đóng góp từng nhóm đặc trưng, minh họa phát hiện ở mục 1.4, biểu đồ SHAP giải thích mô hình, biểu đồ chi phí-năng lực rà soát, biểu đồ cam kết conformal, biểu đồ walk-forward) — mỗi biểu đồ đều có bản PNG và bản PDF chất lượng cao, cùng một phong cách hình ảnh nhất quán. Ngoài ra còn có script tự động chuyển bài viết Markdown thành file Word hoàn chỉnh (`make_report_docx.py`), giữ được bảng biểu, công thức toán, chú thích hình.

**Vì sao có ích:** Đảm bảo mọi biểu đồ trong luận văn luôn khớp với số liệu mới nhất (chỉ cần chạy lại 1 lệnh là toàn bộ hình ảnh được cập nhật đồng bộ), tránh tình trạng hình trong bài bị "lệch" so với số liệu thực tế sau khi sửa lỗi.

---

## PHẦN 3 — Tổ chức lại project gọn gàng, chuyên nghiệp hơn

- **Thư mục `docs/` mới:** gom toàn bộ tài liệu nộp (đề cương, hướng dẫn đạo đức nghiên cứu, kế hoạch Gantt, slide thuyết trình, báo cáo nghiên cứu, và 10 hình mới) vào một chỗ thay vì nằm rải rác ở thư mục gốc.
- **Thư mục `_private/` mới:** tách riêng các file cá nhân (ví dụ log chat) sang một chỗ rõ ràng "không nộp, không public" — giúp phân biệt rạch ròi giữa nội dung nộp và nội dung riêng tư.
- **Dọn sạch thư mục `results/`:** bản cũ có 22 thư mục kết quả, phần lớn là các lần "chạy thử nhanh" (smoke test) trong lúc phát triển. Bản mới chỉ giữ lại 8 thư mục thật sự phục vụ luận văn, thêm 3 thư mục kết quả mới (ứng với các phân tích ở Phần 1) và 1 thư mục `logs/` ghi lại lịch sử chạy.
- **File `README.md` hoàn toàn mới:** đóng vai trò "cửa vào" của cả project — giới thiệu ngắn gọn đây là luận văn thạc sĩ Business Analytics tại Queen's University Belfast (2026), có bảng chỉ dẫn "muốn xem gì thì mở file nào", và quy trình 16 bước để tái tạo lại toàn bộ kết quả từ đầu.
- **Ghi chú môi trường kỹ thuật rõ ràng hơn:** giải thích cần 2 môi trường Python riêng biệt (một cho pipeline chính, một cho mô hình học sâu) và ghi chú việc môi trường từng phải cài lại ngày 26/07/2026.

**Vì sao có ích:** Một project tổ chức tốt giúp giảng viên hướng dẫn, hội đồng, hoặc chính bạn sau này dễ dàng kiểm tra và tái lập kết quả — đây cũng là một tiêu chí đánh giá luận văn (reproducibility).

---

## PHẦN 4 — Tài liệu viết được bổ sung, mở rộng đáng kể

| File | Trước | Sau | Thay đổi chính |
|---|---|---|---|
| `PAPER.md` (bài viết chính) | 889 dòng | 1039 dòng | Thêm 3 phần hoàn toàn mới (8.5, 8.6, 8.7 tương ứng Phần 2 ở trên), viết lại phần 7.4 (kết luận survival vs binary), viết lại phần kinh tế học 9.2, tài liệu tham khảo tăng gần gấp đôi (từ ~31 lên ~55 nguồn, thêm các trích dẫn nền tảng cho conformal prediction, phân tích chi phí, các mô hình machine learning) |
| `PROJECT_STRUCTURE.md` | 47 dòng | 124 dòng | Từ chỉ mô tả code, mở rộng thành bản đồ đầy đủ toàn bộ project, kèm mục "những điều cần lưu ý" ghi rõ minh bạch việc đã sửa lỗi và chạy lại kết quả ngày 26–27/07 |
| `README_RESEARCH.md` | 377 dòng | 463 dòng | Thêm hướng dẫn sử dụng cho toàn bộ 4 phân tích mới ở Phần 2 |
| `README_REPRODUCE.md` | 165 dòng | 168 dòng | Cập nhật hướng dẫn cài đặt môi trường (thay đổi nhỏ, mang tính kỹ thuật vận hành) |

**Đặc biệt đáng chú ý:** trong `configs/research_final.json`, dòng mô tả được cập nhật để ghi rõ ràng: cấu hình "nặng" nhất (100 lần lặp) trong file này **chưa từng được chạy thật**, toàn bộ số liệu luận văn đến từ cấu hình 10 lần lặp thực tế đã chạy. Đây là một ghi chú nhỏ nhưng thể hiện sự trung thực học thuật — tránh gây hiểu lầm cho người đọc config sau này.

---

## PHẦN 5 — Vì sao tổng thể những thay đổi này có ích cho luận văn của bạn

Đặt tất cả các thay đổi trên vào bối cảnh luận văn thạc sĩ, lợi ích chính là:

1. **Tăng độ tin cậy khoa học:** 5 lỗi phương pháp được tìm ra và sửa (Phần 1) đều là những lỗi mà một hội đồng phản biện có kinh nghiệm rất dễ hỏi tới. Việc bạn đã tự phát hiện và sửa trước, thay vì bị hỏi ngược trong buổi bảo vệ, là một lợi thế rất lớn.
2. **Tăng khả năng bảo vệ luận văn:** Phần "protocol comparison" (mục 2.4) đóng vai trò như một bộ câu trả lời sẵn cho các câu hỏi khó nhất ("làm sao biết kết quả không bị rò rỉ dữ liệu?", "so sánh mô hình có công bằng không?").
3. **Gắn kết với ứng dụng kinh doanh thực tế:** Phần chi phí-lợi ích và conformal prediction (mục 2.1, 2.2) là điểm rất phù hợp với một luận văn ngành Business Analytics — không chỉ dừng ở "mô hình chính xác bao nhiêu %" mà trả lời được "vậy thì nên dùng nó thế nào trong thực tế, tốn/tiết kiệm bao nhiêu".
4. **Trung thực và minh bạch học thuật:** Việc công khai sửa một kết luận từng có lợi hơn cho luận văn (mục 1.4) — thay vì giữ nguyên vì nó "đẹp" — là điều được đánh giá rất cao trong nghiên cứu khoa học nghiêm túc.
5. **Dễ tái lập, dễ trình bày:** Cấu trúc project gọn gàng, 10 biểu đồ đồng bộ, script tự tạo file Word giúp việc hoàn thiện bản nộp cuối cùng nhanh và ít sai sót hơn.

---

*Tài liệu này được tổng hợp từ việc đọc và đối chiếu trực tiếp toàn bộ mã nguồn, tài liệu, và cấu hình giữa hai thư mục `master_dissertation` và `master_dissertation_current_26_07`.*
