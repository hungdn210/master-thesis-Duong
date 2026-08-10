# Giải thích các mô hình dùng trong bài — dành cho người không chuyên kỹ thuật

Bài nghiên cứu này thử tổng cộng khoảng 32 "công cụ dự đoán" khác nhau, chia làm 4 nhóm lớn: (1) 20 mô hình cổ điển (classical), (2) 4 cách kết hợp nhiều mô hình lại (ensemble), (3) 5 mô hình sống-sót (survival/hazard), và (4) 3 mô hình học sâu (deep learning). Tất cả đều làm cùng một việc: nhìn vào các chỉ số tài chính của một công ty trong một năm (nợ, tài sản, lợi nhuận, dòng tiền...) và trả lời câu hỏi "công ty này có khả năng phá sản trong 1–5 năm tới không, xác suất bao nhiêu?". Cái khác nhau là *cách mỗi mô hình "suy luận"* từ các con số đó.

Để dễ hình dung, coi mỗi công ty như một bệnh nhân, các chỉ số tài chính (tỷ lệ nợ/tài sản, dòng tiền, lợi nhuận...) là các chỉ số xét nghiệm máu, và "phá sản" là một loại bệnh. Mỗi mô hình là một kiểu bác sĩ có cách chẩn đoán khác nhau.

---

## Nhóm 1: Mô hình tuyến tính (Linear / Generalised-linear) — 4 mô hình

**Ý tưởng chung:** Bác sĩ này cộng điểm. Mỗi chỉ số tài chính được nhân với một "trọng số" (quan trọng hay không), cộng tất cả lại thành một điểm số duy nhất, điểm càng cao thì rủi ro càng lớn. Đơn giản, dễ giải thích, nhưng giả định mối quan hệ giữa các chỉ số và rủi ro là "thẳng" (tăng nợ 10% thì rủi ro tăng đúng một lượng cố định, bất kể công ty lớn hay nhỏ).

- **Logistic regression** — mô hình cơ bản nhất: cộng điểm rủi ro rồi "nén" về một xác suất từ 0% đến 100% bằng một hàm số toán học. Ví dụ: nếu tỷ lệ nợ/tài sản cao và lợi nhuận âm, điểm cộng dồn cao → xác suất phá sản được dự đoán, ví dụ, là 35%.
- **Elastic-net logistic** — giống hệt logistic regression, nhưng có thêm một "cơ chế tự giác": nếu một chỉ số tài chính không thực sự giúp ích cho dự đoán, mô hình tự động đưa trọng số của nó về gần 0 (bỏ qua). Hữu ích khi có hàng chục chỉ số và nhiều chỉ số trùng lặp thông tin với nhau (ví dụ hai tỷ lệ nợ khác nhau nhưng đo cùng một thứ).
- **Ridge classifier** — họ hàng gần của elastic-net, nhưng thay vì loại bỏ hẳn chỉ số kém quan trọng, nó chỉ "giảm nhẹ" trọng số của mọi chỉ số một cách đều đặn để tránh mô hình bị "quá tự tin" vào vài chỉ số cụ thể.
- **SGD (log loss)** — về bản chất là logistic regression, nhưng học theo kiểu "từng bước nhỏ một" (cập nhật trọng số dần dần khi nhìn từng công ty một) thay vì tính toán một lần cho tất cả — một cách huấn luyện khác, kết quả tương tự.

---

## Nhóm 2: Mô hình dựa trên biên phân tách (Margin-based) — 2 mô hình

**Ý tưởng chung:** Thay vì cộng điểm, nhóm này cố vẽ một "đường ranh giới" tách các công ty an toàn và các công ty rủi ro sao cho khoảng cách từ đường ranh giới đến các công ty gần nhất (ở cả hai phía) là lớn nhất có thể — giống như vẽ một con đường rộng nhất có thể giữa hai khu dân cư để tránh nhầm lẫn.

- **Linear SVM** — đường ranh giới là một đường thẳng (hoặc mặt phẳng trong không gian nhiều chiều).
- **RBF-kernel SVM** — đường ranh giới có thể uốn cong linh hoạt, cho phép phân tách các nhóm công ty có hình dạng rủi ro phức tạp hơn (ví dụ: rủi ro cao không chỉ khi nợ cao *hoặc* lợi nhuận thấp, mà chỉ khi *cả hai cùng lúc* xảy ra theo một tỷ lệ nhất định).

---

## Nhóm 3: Mô hình dựa trên láng giềng (Instance-based) — 1 mô hình

- **k-Nearest Neighbours (k=5)** — không "học" quy tắc gì cả. Khi cần dự đoán một công ty mới, nó tìm 5 công ty trong lịch sử có chỉ số tài chính *giống nhất* với công ty này, rồi nhìn xem trong 5 công ty đó có bao nhiêu công ty đã phá sản. Giống việc bác sĩ so sánh bệnh nhân mới với 5 hồ sơ bệnh án gần giống nhất nhất để đoán bệnh.

---

## Nhóm 4: Mô hình xác suất (Probabilistic) — 2 mô hình

- **Gaussian naïve Bayes** — giả định mỗi chỉ số tài chính (nợ, lợi nhuận...) độc lập với nhau và phân bố theo hình chuông (phần lớn công ty ở giữa, ít công ty ở hai cực), rồi tính xác suất phá sản dựa trên việc "chỉ số này thường thấy ở công ty phá sản hay công ty sống sót hơn". Đơn giản và nhanh, nhưng giả định "độc lập" thường không đúng trong thực tế tài chính (nợ cao và dòng tiền âm thường đi cùng nhau).
- **Linear discriminant analysis (LDA)** — một phương pháp cổ điển từ thập niên 1930-1960, tương tự Altman Z-score (chính công thức Z-score nổi tiếng cũng dùng nguyên lý này). Nó tìm cách kết hợp các chỉ số tài chính thành một điểm số duy nhất để phân tách hai nhóm công ty (sống/phá sản) tối ưu nhất, giả định mỗi nhóm có phân bố hình chuông riêng.

---

## Nhóm 5: Cây quyết định đơn (Single tree) — 1 mô hình

- **Decision tree** — giống hệt một sơ đồ hỏi-đáp: "Tỷ lệ nợ/tài sản > 70%? → Nếu có, hỏi tiếp: lợi nhuận âm 2 năm liên tiếp? → Nếu có, dự đoán rủi ro cao." Dễ hiểu, dễ vẽ ra giấy, nhưng một cây đơn lẻ dễ "học vẹt" các trường hợp đặc biệt trong dữ liệu huấn luyện và dự đoán kém với công ty mới — đây là mô hình yếu nhất trong toàn bộ 20 mô hình cổ điển của bài (ROC trung bình chỉ 0.603, gần mức đoán ngẫu nhiên là 0.5).

---

## Nhóm 6: Rừng cây kết hợp (Bagging ensembles) — 3 mô hình

**Ý tưởng chung:** Một cây quyết định đơn dễ sai. Vậy hãy trồng *hàng trăm* cây, mỗi cây học từ một tập con dữ liệu khác nhau (chọn ngẫu nhiên có lặp), rồi để tất cả các cây "bỏ phiếu" — công ty bị đa số cây gắn nhãn rủi ro thì được coi là rủi ro. Giống việc hỏi ý kiến 100 bác sĩ độc lập thay vì tin một bác sĩ duy nhất.

- **Random forest** — 100 cây quyết định, mỗi cây còn được giới hạn chỉ nhìn thấy một tập con *ngẫu nhiên* các chỉ số tài chính tại mỗi lần chia nhánh, để các cây không quá giống nhau. Đây là mô hình có ROC trung bình cao nhất trong toàn bộ nghiên cứu (0.775).
- **Extra trees** — gần giống random forest, nhưng khi chia nhánh, thay vì tìm ngưỡng chia "tối ưu nhất" (ví dụ nợ/tài sản > 68.3%), nó chọn ngưỡng *ngẫu nhiên hơn nữa*. Nhanh hơn để huấn luyện, và đôi khi tổng quát hoá tốt hơn vì bớt "cầu toàn" với dữ liệu huấn luyện.
- **Bagging tree** — phiên bản đơn giản hơn random forest: cũng trồng nhiều cây từ các tập con dữ liệu khác nhau, nhưng không giới hạn ngẫu nhiên chỉ số tại mỗi lần chia nhánh (mỗi cây được nhìn toàn bộ chỉ số).

---

## Nhóm 7: Cây tăng cường tuần tự (Boosting ensembles) — 6 mô hình

**Ý tưởng chung:** Khác với bagging (các cây độc lập, bỏ phiếu song song), boosting xây cây *tuần tự*: cây thứ nhất dự đoán, nhìn xem nó sai ở đâu (ví dụ đoán nhầm một loạt công ty ngành bán lẻ có tỷ lệ nợ cao nhưng thực ra vẫn sống sót), rồi cây thứ hai được huấn luyện *tập trung sửa đúng những lỗi đó*, cây thứ ba sửa lỗi còn lại của cây thứ hai, và cứ thế. Đây là nhóm mô hình mạnh nhất trong bài — 5 trên 6 vị trí đầu bảng xếp hạng đều là boosting hoặc bagging.

- **AdaBoost** — phiên bản boosting cổ điển nhất (1990s): sau mỗi vòng, các công ty bị đoán sai được "tăng trọng số" để vòng cây tiếp theo chú ý hơn.
- **Gradient boosting** — phiên bản hiện đại hơn: thay vì tăng trọng số công ty sai, mỗi cây mới học cách dự đoán *phần sai số còn lại* của tất cả các cây trước đó cộng lại, giống việc sửa bài nhiều lần, mỗi lần chỉ sửa phần còn thiếu.
- **Histogram gradient boosting (Hist-GBM)** — về nguyên lý giống gradient boosting, nhưng để tăng tốc, nó "làm tròn" các chỉ số tài chính liên tục (ví dụ tỷ lệ nợ) thành các khoảng (bucket) trước khi tìm điểm chia nhánh, thay vì xét từng giá trị chính xác. Nhanh hơn nhiều, độ chính xác gần như không đổi. Đây là mô hình được chọn nhiều nhất cho các khung dự đoán trung-dài hạn (3-4 năm) trong bài.
- **XGBoost** — một phiên bản gradient boosting được tối ưu hoá kỹ thuật rất nhiều (thêm cơ chế phạt để tránh học quá khớp, xử lý dữ liệu thiếu thông minh hơn), rất phổ biến trong các cuộc thi khoa học dữ liệu.
- **LightGBM** — tương tự XGBoost nhưng cách trồng cây khác (ưu tiên mở rộng nhánh có lợi nhất trước thay vì mở đều theo tầng), thường nhanh hơn trên dữ liệu lớn.
- **CatBoost** — cũng là gradient boosting, nhưng xử lý đặc biệt tốt các chỉ số phân loại (ví dụ ngành nghề — Manufacturing, Retail...) và có cơ chế chống học vẹt riêng. Đây là mô hình **thắng nhiều nhất** trong bài — được chọn là hệ thống tốt nhất ở cả 2 khung hạn ngắn nhất (1 và 2 năm), với ROC cao nhất toàn bài (0.823 ở 1 năm).

---

## Nhóm 8: Mạng nơ-ron đơn giản (Neural, không phải chuỗi thời gian) — 1 mô hình

- **Multilayer perceptron (MLP)** — một mạng nơ-ron "cổ điển", không có trí nhớ theo thời gian (khác với LSTM/GRU ở dưới). Nó nhận toàn bộ chỉ số tài chính của một công ty trong một năm, đưa qua vài lớp "nơ-ron" xử lý phi tuyến tính (mỗi lớp tự tổ hợp các chỉ số theo cách phức tạp hơn lớp trước), rồi ra một xác suất phá sản. Trong bài, MLP cạnh tranh được với mô hình tuyến tính nhưng thua xa các mô hình cây (bagging/boosting) — minh chứng rằng trên dữ liệu dạng bảng (tabular) như báo cáo tài chính, mạng nơ-ron không có lợi thế tự nhiên.

---

## Nhóm 9: Kết hợp nhiều mô hình lại (Ensembles) — 4 cách

Sau khi có 20 "bác sĩ" (mô hình) riêng lẻ, bài thử thêm 4 cách để họ *hội chẩn* cùng nhau:

- **Weighted soft voting** — mỗi mô hình đưa ra một xác suất, sau đó tính trung bình có trọng số (mô hình nào chính xác hơn trên tập kiểm định thì được "nói to hơn" trong kết quả cuối).
- **Stacking-logistic** — thay vì trung bình đơn giản, dùng một mô hình logistic regression *nhỏ* để học cách kết hợp tối ưu các dự đoán của các mô hình gốc — giống một "bác sĩ trưởng" đọc ý kiến của các bác sĩ khác rồi tự đưa ra kết luận cuối cùng, biết ai đáng tin hơn trong tình huống nào.
- **Rank averaging** — thay vì dùng xác suất thô, mỗi mô hình chỉ xếp hạng các công ty từ rủi ro nhất đến an toàn nhất, rồi lấy trung bình các thứ hạng đó. Tránh việc một mô hình "quá tự tin" (ra xác suất cực đoan) làm lệch kết quả trung bình.
- **All-20 soft voting** — đơn giản nhất: gộp cả 20 mô hình, trung bình đều (không trọng số).

Kết quả trong bài: các cách hội chẩn này chỉ nhỉnh hơn CatBoost đơn lẻ ở một vài khung hạn, không đủ để bù chi phí vận hành phức tạp hơn — đây là một trong các phát hiện chính của bài (complexity không mua được hiệu năng).

---

## Nhóm 10: Mô hình sống sót / nguy cơ theo thời gian (Discrete-time survival / hazard) — 5 mô hình

**Ý tưởng chung — khác hẳn tất cả các mô hình trên:** Thay vì hỏi thẳng "công ty này phá sản trong 5 năm tới hay không" (một câu hỏi có/không), nhóm này chia nhỏ thành 5 câu hỏi liên tiếp: "công ty có phá sản *trong năm nay* không (giả sử nó còn sống đến đầu năm)?" rồi "nếu sống qua năm nay, có phá sản *năm sau* không?"... Mỗi câu hỏi nhỏ này gọi là "hazard" (nguy cơ theo từng giai đoạn). Sau đó nhân dồn các xác suất sống sót từng năm lại để ra rủi ro tích luỹ 5 năm.

Ví dụ cụ thể (đúng như bài tính trong Appendix E): nếu nguy cơ phá sản mỗi năm của một công ty là 2%, 3%, 4%, 5%, 6% (năm 1 đến năm 5), thì xác suất *sống sót* qua cả 5 năm là 0.98 × 0.97 × 0.96 × 0.95 × 0.94 ≈ 81.5%, tức rủi ro phá sản tích luỹ 5 năm là khoảng 18.5% — cao hơn nhiều so với việc chỉ nhìn nguy cơ năm đầu (2%).

Cách tiếp cận này giống hệt cách công ty bảo hiểm tính xác suất một người sẽ chết trong vòng 5 năm tới: không dự đoán thẳng "sống hay chết trong 5 năm", mà tính nguy cơ tử vong *từng năm một* dựa trên tuổi hiện tại, rồi nhân dồn.

5 mô hình hazard trong bài chính là 5 "công cụ" ở trên (logistic regression, elastic-net logistic, gradient boosting, Hist-GBM, random forest) nhưng được huấn luyện lại theo kiểu "mỗi năm một câu hỏi nhỏ" thay vì "một câu hỏi lớn 5 năm". Trong bài, cách này *thua* mô hình phân loại thông thường ở khung 1 năm (vì chia nhỏ một câu hỏi vốn đã đơn giản thành nhiều bước chỉ tạo thêm nhiễu), nhưng *thắng* rõ rệt ở khung 3-5 năm (vì nắm bắt được cấu trúc "khi nào" phá sản tốt hơn một mô hình chỉ đoán có/không một lần).

---

## Nhóm 11: Mô hình học sâu theo chuỗi thời gian (Deep sequence models) — 3 mô hình

**Ý tưởng chung:** Thay vì chỉ nhìn báo cáo tài chính của *một năm*, nhóm này nhìn *toàn bộ lịch sử 5 năm gần nhất* của công ty như một chuỗi liên tiếp, cố "học" xu hướng diễn biến (công ty đang xấu đi dần, hay đang phục hồi) — giống bác sĩ xem biểu đồ huyết áp của bệnh nhân qua 5 lần khám gần nhất thay vì chỉ xem kết quả khám hôm nay.

- **LSTM (Long Short-Term Memory)** — một mạng nơ-ron có "bộ nhớ" đi qua từng năm một, với 3 "cổng" kiểm soát: cổng quên (bỏ bớt thông tin cũ không còn liên quan), cổng nhớ (thêm thông tin mới quan trọng), cổng xuất (quyết định đưa gì ra làm dự đoán). Thiết kế để nắm bắt xu hướng dài hạn tốt hơn các mạng nơ-ron chuỗi cũ.
- **GRU (Gated Recurrent Unit)** — phiên bản đơn giản hoá của LSTM, chỉ có 2 cổng thay vì 3, ít tham số hơn khoảng một phần ba. Trong bài, GRU thắng LSTM (0.649 so với 0.632 ROC trung bình) — lý do được giải thích là vì dữ liệu quá ít (chỉ vài trăm công ty phá sản sau khi cân bằng lớp), nên mô hình *ít tham số hơn* (GRU) khái quát hoá tốt hơn, còn LSTM "thừa công suất" mà không có đủ dữ liệu để tận dụng.
- **iTransformer** — mô hình "attention" hiện đại nhất trong bài (họ hàng với công nghệ đứng sau ChatGPT), thay vì đọc tuần tự từng năm, nó nhìn toàn bộ chuỗi 5 năm cùng lúc và tự học xem năm nào quan trọng nhất cho dự đoán, cho mỗi chỉ số tài chính riêng biệt. Đây lại là mô hình **kém nhất trong toàn bộ 32 mô hình** của bài (ROC chỉ 0.534, gần với đoán bừa 0.5). Lý do: kiến trúc attention được thiết kế cho chuỗi *dài và dày dữ liệu* (hàng trăm bước thời gian, hàng triệu mẫu) — ở đây chuỗi chỉ có 5 bước và cực kỳ ít sự kiện dương (công ty phá sản), nên attention "chết đói dữ liệu" và không phát huy được lợi thế.

---

## Tóm tắt bức tranh lớn — ai thắng, ai thua, và tại sao

Phát hiện cốt lõi của cả bài: **các mô hình cây kết hợp (bagging/boosting — nhóm 6 và 7) luôn thắng**, dù đơn giản hơn nhiều so với mạng nơ-ron/deep learning. Lý do sâu xa: báo cáo tài chính là dữ liệu dạng bảng (một hàng = một công ty-năm, các cột là tỷ lệ tài chính đã tính sẵn — như nợ/tài sản, lợi nhuận/doanh thu), *không phải* dạng ảnh, văn bản, hay âm thanh mà deep learning vốn được thiết kế để xử lý tốt. Với dữ liệu bảng và ít mẫu dương (chỉ khoảng 600 sự kiện phá sản trong 20 năm), một khu rừng các luật "nếu-thì" đơn giản (cây quyết định) lại nắm bắt được các ngưỡng rủi ro rõ ràng (ví dụ "nợ/tài sản vượt 70% VÀ lợi nhuận âm 2 năm liền" — một quy tắc mà cây có thể học trực tiếp) tốt hơn nhiều so với việc bắt một mạng nơ-ron phải *tự khám phá* ra quy tắc tương tự từ dữ liệu quá khan hiếm.
