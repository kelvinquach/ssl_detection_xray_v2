# B3 SSL+VLM trên VinDr-CXR
## Phương pháp nghiên cứu và workflow — v0.3 với amendment thêm box đã duyệt

**Cách dùng tài liệu.** [Mục 0](#0-amendment-đã-duyệt--thêm-box-u-có-giới-hạn-trên-val_dev) ghi đặc tả hiện hành cho thử nghiệm thêm box và trạng thái của cả U và H. Các đoạn mô tả v0.3 bên dưới là hồ sơ thiết kế đổi box và căn cứ cho các phần còn áp dụng.

**Đề xuất** — đưa VLM đóng băng vào bước chọn pseudo-label của B2. VLM chỉ giúp đổi ứng viên trong số slot B2 đã cấp cho cùng lớp. Chạy DEV để tìm một cấu hình, khóa toàn bộ cấu hình và luật đánh giá, rồi xác nhận một lần trên tập độc lập với quá trình thiết kế B3. GO offline chỉ xác nhận đủ lý do xem xét huấn luyện. Kết luận khoa học đến từ chênh lệch **Student detector** sau huấn luyện, với B3−B2 là phép so sánh chính.

### Câu hỏi nghiên cứu

**Câu hỏi chính.** Việc bổ sung VLM vào quá trình lựa chọn hoặc phục hồi pseudo-label có cải thiện hiệu năng phát hiện bất thường của Student detector so với SSOD gốc và một phương pháp refinement phi VLM trong cùng giao thức kiểm soát trên X-quang ngực hay không? **B3−B2** là phép chính. **B3−B1** trả lời phần so với SSOD gốc và là đối chiếu phụ trọng điểm.

- **SQ1 — Giá trị bổ sung.** B3 khác B1, B0 và B2 bao nhiêu về bbox mAP? Báo ước lượng ghép cặp, CI và độ nhạy theo budget/kiến trúc.
- **SQ2 — Độ tin cậy pseudo-label.** VLM thay đổi retained TP, rejected FP, recovered TP và newly accepted FP ra sao? Báo theo candidate, lớp, IoU, độ phủ và supervision Student thực sự dùng, đặc biệt ở lớp ít hỗ trợ.
- **SQ3 — Phụ thuộc vùng ảnh và điểm vận hành.** Can thiệp vùng ảnh có thay đổi quyết định VLM và Student có giữ được cải thiện recall khi kiểm soát FP/ảnh hay không? Báo đối chứng ảnh, so sánh recall/FP và giới hạn.

## 0. Amendment đã duyệt — Thêm box U có giới hạn trên VAL_DEV

**Ngày phê duyệt 02/12/2026.** Quyết định của người dùng: **DUYỆT AMENDMENT B3 THÊM BOX — LUẬT CAN THIỆP, TIÊU CHÍ DEV VÀ NGÂN SÁCH**. Mục này là đặc tả hiện hành cho cơ chế thêm box trên VAL_DEV. Các mục v0.3 bên dưới ghi lại thiết kế đổi box, phép đối chứng lịch sử và những yêu cầu nghiên cứu còn áp dụng. Khi mục v0.3 nêu cặp incumbent–challenger, slot M2, 80 run hoặc ablation đổi box, đọc các mục đó trong phạm vi thiết kế v0.3. Ma trận Student và ablation của cơ chế thêm box sẽ được trình duyệt riêng sau khi có bằng chứng offline.

**Câu hỏi chính giữ nguyên:** Student detector của B3 có cải thiện so với **B2 SSL+REF** trên VinDr-CXR sau huấn luyện hay không. Phép so sánh chính là **B3−B2** trên bbox mAP@[0.50:0.95]. B0 SUP, B1 SSL gốc và B2 được giữ theo giao thức đối chứng đã có. B3−B1 và B3−B0 là đối chiếu bổ trợ. Audit này phục vụ quyết định khả thi và SQ2/SQ3. Hiệu quả Student theo câu hỏi chính và SQ1 chưa được đo.

### 0.1. Quyết định và bằng chứng của U và H

| Hướng | Bằng chứng trên VAL_DEV | Trạng thái |
|---|---|---|
| **U đổi box theo v0.3** | Tạo lại candidate từ 16 B1 LAST EMA Teacher trên roster 180 ảnh, dùng 0 candidate cũ. ALL-OFF tái hiện lựa chọn B2 trên 720 lượt snapshot × batch. Trần tốt nhất là **19/720**, hụt ngưỡng **36/720**. | **HOLD** trước inference. |
| **U mở rộng shortlist để đổi box** | Trên sáu ô, trần **35/540** vượt mức gộp **27/540**. R50 ở 5% và 20% chỉ **1/90** mỗi ô, hụt mức **2/90**. Audit này dùng 0 lượt VLM và không đọc GT. | **HOLD**. |
| **H giảm trọng số** | Kết quả hai ngưỡng dùng chung qua các run giảm trọng số đúng **4/24 FP**, hụt mức **8/24**, hơn Teacher **1 FP** ở cùng mức can thiệp. Các lượt khác ghi nhận sai hại TP hoặc thiếu lợi thế so với Teacher. | **Đã đóng thử nghiệm DEV, H OFF**. Mã thực nghiệm lưu trong `scripts/research/b3_h_val_dev/` tại commit `27c9fa9`. |
| **U thêm box giới hạn** | **532/540** batch có ít nhất một box hợp lệ bị B2 bỏ qua. Oracle tìm được TP mới ở tối đa **503/540** batch trên toàn pool và **500/540** trên shortlist 4 box. Điểm đồng thời đạt các điều kiện audit của shortlist có **77 TP mới** so với **0** của Teacher cùng số lượt thêm, trên **34 ảnh duy nhất có lợi thế**. **65/77** lượt thêm ở batch không có M2. | **Qua audit trần và đã duyệt amendment DEV**. Chưa đo hiệu quả VLM. |

Oracle dùng GT để chọn batch, lớp và box, đồng thời ưu tiên các trường hợp có lợi thế so với Teacher. Kết quả **77–0** là trần lạc quan trên tập do oracle chọn. Tỷ lệ thực nghiệm của Teacher và VLM trên toàn DEV cần đo bằng luật chọn không dùng GT. Audit oracle dùng **0 lượt gọi VLM**.

### 0.2. Phạm vi và luật can thiệp hiện hành

- **Phạm vi quyết định DEV** gồm **R50-FPN và Swin-T-FPN × budget 5%, 10%, 20%**, trên roster **180 ảnh**, S01 và S02, **12 snapshot và 540 lượt snapshot × batch**. Mỗi ô có **90 lượt batch**. Hai ô **1%** báo mô tả riêng, ngoài mẫu số 540. Đây là phạm vi đánh giá offline trên panel đã khóa. Mẫu số ghép cặp Student sẽ được khóa trong giao thức huấn luyện riêng.
- Chạy selector B2 để thu tập box đã chọn. Giữ toàn bộ box B2, lớp, tọa độ và các quy tắc H, M2, Z2. Can thiệp VLM lên H vẫn **OFF**.
- Từ pool Teacher của batch, xét các box **`score > 0.50`** mà B2 bỏ qua, kể cả batch không có slot M2. Xếp score Teacher giảm dần rồi candidate ID tăng dần. Khóa **tối đa 4 box đầu** vào shortlist trước inference.
- Chỉ thêm box khi phản hồi hợp lệ xác nhận có bằng chứng **đúng lớp và đúng vùng**. Nếu nhiều box được xác nhận, chọn box có score Teacher cao nhất rồi phá hòa bằng candidate ID. Thêm **tối đa 1 box mỗi batch**, giữ lớp và tọa độ Teacher. Nếu không có phản hồi đạt, dùng đúng tập box B2.
- **B2** là đối chứng chính cho lợi ích và sai hại tổng thể. **Teacher-only** chọn theo score cao nhất rồi candidate ID tăng dần trong **cùng shortlist, cùng batch × lớp, cùng số box thêm** với B3. Teacher-only dùng lịch thêm của B3 để đối sánh. Chênh lệch phản ánh khả năng chọn box ở cùng mức can thiệp và phạm vi đó.
- **ALL-OFF** phải tái hiện lựa chọn B2 và có 0 box thêm. Trước khi xét huấn luyện, pilot online cần được duyệt riêng để xác minh box thêm có thực sự tạo supervision, kể cả hiệu ứng lên gán RoI, trọng số, RPN, hồi quy, caps và normalizer. Amendment DEV chưa khóa phép thay đổi loss hoặc cấp quyền huấn luyện.

### 0.3. Hai pha, visual reliance và cách tính chỉ số

**Phase A.** Khóa revision MedGemma, prompt, renderer, schema, shortlist, quy tắc xác nhận và phá hòa, cùng manifest request, trước inference. Khóa raw response, bản parse, trạng thái lỗi và quyết định bằng hash trước chấm. Đối chứng ảnh dùng cùng prompt với ảnh gốc, ảnh che đúng vùng mục tiêu và ảnh che vùng đối chứng cùng kích thước. Ghép các điều kiện theo candidate và xác minh hình học mặt nạ trước khi chạy. Cặp đối chứng phải được khóa trước khi dùng GT để chấm. Cách vẽ, prompt chính xác, cách lấy cặp và hành vi parser sẽ được ghi trong preflight trước inference.

**Phase B.** Ghép box B2 trước theo ảnh và lớp, một–một tại **IoU ≥0,50**, theo score Teacher giảm dần rồi candidate ID tăng dần. Giữ cố định GT B2 đã ghép. Box thêm được tính là TP mới khi ghép với GT cùng lớp còn trống. Box trùng GT đã ghép tính vào FP phát sinh. Báo riêng `ignore/crowd`. Nối kết quả về cùng ID batch và candidate cho B2, B3 và Teacher-only.

| Tiêu chí đề cử cấu hình DEV đã duyệt | Điều kiện và báo cáo |
|---|---|
| **Độ phủ có ích** | **≥27/540 batch có TP mới**, đồng thời **≥2/90 ở từng ô**. Báo cả số batch có cơ hội, batch đã thêm, batch có TP mới và số ảnh duy nhất. Số lượt snapshot × batch dùng lại ảnh, vì vậy cần ghi riêng số ảnh duy nhất. |
| **Giá trị riêng của VLM** | **≥5 TP mới hơn Teacher trên 100 box thêm**, đối sánh theo batch × lớp và cùng số box thêm. Báo `TP_mới(B3) − TP_mới(Teacher-only)`, số box thêm làm mẫu số và kết quả từng lớp. |
| **Sai hại** | **≤20 FP phát sinh trên 100 box thêm** và tăng **≤0,05 FP/ảnh No Finding** so với B2. Báo FP trùng, `ignore/crowd`, tổng số lượt ảnh và số ảnh No Finding duy nhất. Nếu thiếu **30 ảnh No Finding duy nhất**, tiêu chí này ở **HOLD**. |
| **Phụ thuộc vùng ảnh** | Trên ứng viên TP thuộc các cặp đã khóa, tỷ lệ xác nhận đúng vùng với ảnh **che ngoài mục tiêu** phải cao hơn ảnh **che mục tiêu ≥10 điểm phần trăm**. Báo tỷ lệ theo cặp, số cặp hợp lệ, hỗ trợ theo lớp và giới hạn do mặt nạ hoặc thiếu hỗ trợ. |
| **Kỹ thuật** | ALL-OFF tái hiện B2, cap và hash PASS. Tỷ lệ parser/timeout chưa xử lý **≤2%**. Lỗi hoặc không chắc chắn giữ lựa chọn B2. Ghi rõ mẫu số lỗi và toàn bộ kết quả retry. |

Báo SQ2 bằng số TP B2 được giữ, TP mới khôi phục, FP mới, box trùng, độ phủ, lớp và IoU. Supervision Student thực dùng thuộc pilot và huấn luyện được duyệt riêng. SQ3 báo đối chứng vùng theo cặp và giới hạn. Recall tại FP/ảnh chung cùng các kết quả detector thuộc giao thức đánh giá Student sau huấn luyện.

### 0.4. Thứ tự thử, cache, chi phí và dừng

| Trường hợp | Hành động đã duyệt |
|---|---|
| **Cấu hình đầu** | Ảnh toàn cảnh có đánh dấu đúng box. |
| **Vượt trần FP** | Thử xác nhận đồng thuận giữa ảnh toàn cảnh và crop. |
| **Hụt visual reliance** | Thử prompt theo rubric đúng vùng. Khóa câu chữ chính xác trước khi chạy. |
| **Lỗi kỹ thuật** | Sửa trên đúng cấu hình, ghi lỗi và sử dụng lại evidence còn hợp lệ. Chỉ chạy lại request bị ảnh hưởng. |
| **Thiếu bằng chứng hoặc cần đổi tiêu chí** | Giữ **HOLD** khi hết phạm vi hoặc ngân sách. Nếu cần đổi tiêu chí, mở rộng dữ liệu hoặc thử ngoài phạm vi, trình giao thức mới để duyệt trước lần xác nhận độc lập. |

**Trần DEV đã duyệt:** tối đa **3 cấu hình**, **6.000 lượt gọi mới**, **3 giờ GPU** hoặc **10 USD**, dừng ở giới hạn chạm trước. Ghi cả lượt gọi kiểm tra và lượt gọi lại vào ngân sách. Với mỗi lượt, ghi config và diff, tiêu chí đạt hoặc hụt, lý do chọn lượt kế tiếp, hash, thời gian GPU, chi phí và trạng thái. Giữ các lượt thất bại trong hồ sơ. Khi có nhiều nguyên nhân, xử lý kỹ thuật và tính toàn vẹn trước, rồi ưu tiên sai hại trước visual reliance như thứ tự chẩn đoán của v0.3.

Dùng lại raw response khi model/revision, tokenizer/processor, ảnh và thứ tự ảnh, prompt, renderer và cấu hình giải mã còn tương thích. Nếu chỉ đổi cách chấm trên cùng phản hồi thì chấm lại từ cache trong phạm vi đã duyệt. Đổi đầu vào thì chỉ gọi lại request chịu ảnh hưởng.

- **Đạt DEV:** khóa hình học, prompt, model, cap, luật chọn, tiêu chí và mã. Trình kế hoạch `VAL_GATE` độc lập trước khi mở, gồm cỡ mẫu, mức hỗ trợ và cận tin cậy cho lợi ích, sai hại và visual reliance.
- **GO offline:** chỉ sau khi xác nhận độc lập đạt tiêu chí đã khóa. Nếu xác nhận hụt và cần đổi cấu hình hoặc tiêu chí, quay lại DEV và cần bằng chứng xác nhận độc lập mới cho bản sửa.
- **HOLD:** hết cấu hình, chạm trần, hụt điều kiện hoặc thiếu bằng chứng theo workflow. Báo cấu hình tốt nhất quan sát được khi có đủ support, tiêu chí còn thiếu và tổng chi phí.
- **STOP:** vi phạm phân vai dữ liệu. Ghi biên bản sự cố và khóa phiên bản liên quan.

**Quyền thực thi hiện tại:** đã duyệt amendment DEV và ngân sách. Bước kế tiếp là commit đặc tả vào `B3_SSL_VLM` và chuẩn bị preflight **không gọi VLM**. Sau khi preflight xác minh đầu vào, hash, budget và đối chứng, mới thực hiện DEV trong phạm vi đã duyệt. `VAL_GATE`, pilot online, training Student, ablation và final test cần quyền riêng. Final test firewall **CLOSED**.

### 0.5. Truy vết và handoff triển khai

| Hiện vật đã kiểm tra | Vị trí hoặc SHA-256 |
|---|---|
| Roster 180 ảnh VAL_DEV | `val_dev_roster_v0_3.json` · `0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5` |
| Candidate mới | `dev_u_restart_v1/candidate_restart_manifest.json` · `f4a256a7bb2dadcb11d8413d96f2d4eecea7cb1c8405e587e515298bdc6f3eaf` |
| ALL-OFF và độ phủ U v0.3 | `dev_u_restart_v1/u_restart_replay_coverage.json` · `26e92e0df756bff773f4d7e1c2f5696bf2937209c0cbb5fbfb1350c4c9deaae2` |
| U mở rộng để đổi box | `dev_u_expanded_v1/expanded_review_plan.json` · `7af22899f9a915a0299ef4f23684b52d0fff133a98180e2094cce17056ea5dc7` |
| Danh sách oracle trước GT | `dev_u_oracle_v1/oracle_candidate_plan.json` · `fe25801c5f9399afdba23f4e20b839ebe5f37543f205c86d47600056fdf87116` |
| GT 180 ảnh, 14 lớp | `dev_u_oracle_v1/dev180_gt_14_classes.json` · `62e1a8086f446c3a135407ee6ca86982f5ec3ae65880150d533b9e37371a70ec` |
| Báo cáo oracle | `dev_u_oracle_v1/oracle_score_report.json` · `e641f13b2eadd3a6ea25e12565f8333bf5ff814ed708b6bed7162229d8ccf2ea` |
| Mã khóa danh sách và scorer | Git `B3_SSL_VLM`. Khóa danh sách commit `1d451e88b609beb052328beadd54cfbd934ae9a1`, scorer commit `95017dc24e7c7ec889c5f96e7086b06da87c2ef4`. Trên Vast, mã nằm dưới `/workspace/ssod/staging/b3_ssl_vlm/u_restart_code/<commit>/`. |

Các đường dẫn hiện vật tương đối trong bảng tính từ `/workspace/ssod/staging/b3_ssl_vlm/`. Repo Windows là `D:\ssl_detection_xray_v2`, nhánh `B3_SSL_VLM`. Với mỗi bước mới, đưa file vào Git, commit, chuyển phiên bản đã commit sang Vast, đối chiếu SHA-256 trước khi chạy và audit nguyên output. Khi sửa, sửa cùng file trong repo và tạo commit mới. Khi thao tác qua Windows/Vast, mỗi lượt chỉ đưa một lệnh rồi chờ output để audit. Trước GO, đối chiếu mã thực chạy, hash và manifest với commit trên nhánh chính thức. Handoff kết thúc bước nêu quyết định, hiện vật, phần chưa xác minh và quyền mở bước tiếp theo.

### 0.6. Dashboard 11 module tại thời điểm duyệt

| Module | PASS kỹ thuật, đóng bước và trạng thái thực nghiệm |
|---|---|
| 1. Dataset và roster | PASS kỹ thuật, 180 ảnh VAL_DEV đã khóa. |
| 2. Replay B2 và ALL-OFF | Đã đóng parity lựa chọn offline trên 720 batch. Parity loss online chưa xác minh. |
| 3. Renderer và payload | Luật thêm box và đối chứng ảnh đã duyệt. Preflight payload chưa chạy. |
| 4. Runtime và MedGemma | Runtime đã PASS. Audit oracle dùng 0 lượt VLM. |
| 5. Parser và schema | Chờ preflight với cơ chế thêm box. |
| 6. Cache và truy vết | PASS hash pool, kế hoạch khóa, GT, báo cáo oracle và mã scorer. |
| 7. U | Đổi box HOLD. Thêm box qua audit trần, chưa đo hiệu quả VLM. |
| 8. H | Đã đóng thử nghiệm VAL_DEV. Can thiệp H OFF. |
| 9. Phase A và cách ly | Audit oracle đã đóng danh sách trước GT. Phase A VLM của amendment chưa chạy. |
| 10. Đối chứng và Phase B | Đã đóng chấm oracle–Teacher. Tiêu chí thực nghiệm DEV đã duyệt, chưa có kết quả. |
| 11. Khả thi thực nghiệm | **REVIEW_AMENDMENT — đã duyệt DEV, chưa GO offline**. Hiệu quả Student chưa đo. Final test CLOSED. |


## 1. Kiểm kê đối chứng và sức mạnh bằng chứng

| Budget | Kiến trúc | B0/B1 ghép khớp CSV | B1−B0, test lịch sử (điểm AP) | B2 trên Drive | BEST EMA B2, S01 validation (điểm AP) |
|---|---|---:|---:|---:|---:|
| 1% | R50-FPN | 10/10 | −1,47 | 10 thư mục | 1,1 |
| 5% | R50-FPN | 10/10 | −0,58 | 10 thư mục | 3,7 |
| 10% | R50-FPN | 10/10 | −0,99 | 10 thư mục | 3,5 |
| 20% | R50-FPN | 10/10 | −1,57 | 10 thư mục | 3,5 |
| 1% | Swin-T-FPN | 10/10 | −0,95 | 10 thư mục | 1,6 |
| 5% | Swin-T-FPN | 10/10 | −0,65 | 10 thư mục | 3,8 |
| 10% | Swin-T-FPN | 10/10 | −1,10 | 10 thư mục | 4,6 |
| 20% | Swin-T-FPN | 10/10 | −1,59 | 10 thư mục | 4,8 |

- **B0/B1.** Hai CSV người dùng cung cấp khớp 80/80 cặp điểm test theo budget × kiến trúc × chỉ số seed × training seed. Cả 80 cặp có chuỗi SHA-256 checkpoint ở bảng nguồn. Trung bình chênh lệch lịch sử −1,11 điểm AP, CI 95% [−1,18; −1,05] trên 10 trung bình theo seed. Có thêm 20 run SUP 100% ngoài ma trận chính. Hash hiện diện ở CSV chưa xác minh bytes checkpoint hay manifest đánh giá. Các số test này chỉ mô tả nghiên cứu trước và bị loại khỏi đầu vào chọn cấu hình/tiêu chí B3. [CSV kết quả](https://chatgpt.com/library?file_id=libfile_c84136ec8a5c8191901882753de7c1b0&account_id=personal) · [CSV ghép cặp](https://chatgpt.com/library?file_id=libfile_b17ed99c918c81919953f200def38da6&account_id=personal)
- **B2.** Drive có đủ tên thư mục cho S01–S10 ở cả 8 ô. Đọc trực tiếp 8 artifact BEST validation của S01 để phủ cả 8 ô; thêm một kiểm tra mẫu ở Swin-T 20% S10, nơi manifest và artifact BEST nhất quán về lựa chọn checkpoint tại update 1.892, mAP 4,2 điểm, và tổng 2.064 optimizer updates. Hệ thống audit hiện trả 0/80 cặp B2–B1 validation đủ full contract. Số này mô tả mức xác minh ở hệ thống audit. Chưa kiểm hết bytes và manifest từng cặp hoặc có bảng B2 final test đủ provenance để tính B2−B1 hay B3−B2. [Thư mục B2](https://drive.google.com/drive/folders/1t1h1mXitW_IqQ_RNKodhZ7hZYwXeoCqK) · [Ví dụ B2 S01](https://drive.google.com/file/d/1qZ7ZwA8ObThhbwW4obb9H7uQGEA2QkHX/view) · [Ví dụ B2 S10](https://drive.google.com/file/d/1ex0Y_lppxY4xp2o1niISnQj0LFf2TY1y/view)
- **Hệ số mining B2 theo amendment đã duyệt là 0,50.** Bản sửa ngày 21/11/2026 thay 0,25 bằng 0,50 cho B2 chính. Dùng 0,50 để thiết kế parity B3. Trước thực nghiệm, đối chiếu commit/source, cấu hình hiệu lực và giao dịch batch của attempt B2 chính thức. Ví dụ, 2 candidate thuộc nhóm vượt ngưỡng trong một lớp cho 1 đề xuất ở hệ số 0,50 và 0 đề xuất ở hệ số 0,25, trước khi áp caps. Nếu bằng chứng run mâu thuẫn hoặc không phân biệt được hai giá trị, đưa đúng cặp về HOLD và làm rõ provenance. [Amendment B2](https://chatgpt.com/library?file_id=libfile_af61d5f885788191abb77d3a8d05002e&account_id=personal) · [Phương pháp B2/B3 hợp nhất](https://chatgpt.com/library?file_id=libfile_55392a686f2881919a66053a152260d7&account_id=personal)
- **Thiếu bằng chứng ảnh hưởng quyết định nào.** Cần run/attempt identity, training seed, hash dataset và split/membership L/U, commit/config, update budget, BEST/LAST checkpoint bytes và policy, evaluator/evaluation role, tài liệu nguồn và log truy cập của tập GATE. Thiếu B2 validation audit giới hạn diễn giải B2−B1 và chặn khóa đối chứng B3 cho ô liên quan. Thiếu B2 test đã audit thì vẫn thiết kế và xác nhận offline được, nhưng chưa thể kết luận detector. Thiếu GATE độc lập hay support quần thể thì HOLD. Project chỉ xác nhận tách ở cấp image ID; kiểm tra trùng chính xác/gần trùng và báo giới hạn do thiếu patient ID.

## 2. Chọn can thiệp

> **Phạm vi áp dụng.** Mục 2 mô tả cơ chế đổi box của v0.3. Cơ chế thêm box hiện hành được quy định ở mục 0.2.

| Cách dùng VLM | Điều có thể đạt | Quyết định trong v0.3 |
|---|---|---|
| Xếp hạng lại U trong quota B2 | Khôi phục ứng viên Teacher đúng mà B2 bỏ qua với số slot cố định | **Nhánh B3 đề xuất** |
| Giảm trọng số classification của H bị VLM bác bỏ | Giảm đóng góp FP H, có nguy cơ làm mất supervision của TP | Ngoài phạm vi thiết kế U-only của v0.3 |
| Thêm box/đổi lớp hoặc mở rộng dưới sàn Teacher | Có cơ hội tìm tổn thương ngoài pool, đồng thời đổi nguồn box, số lượng và sai số định vị | Ngoài phạm vi v0.3 |
| Re-rank lúc đánh giá detector | Có thể đổi kết quả inference | Trả lời câu hỏi khác với cải thiện detector sau huấn luyện |

Chọn một VLM y khoa đa phương thức đóng băng, đề xuất MedGemma 1.5 4B IT chạy cục bộ, khóa revision, weights, tokenizer/processor, phiên bản runtime, decoding greedy và tối đa 96 token. Kiểm tra khai báo dữ liệu tiền huấn luyện. Tài liệu công bố nêu cả dữ liệu công khai và dữ liệu riêng, nên khả năng trùng VinDr-CXR chưa xác minh được chỉ từ model card. Nếu xác minh có ảnh trùng ở GATE, loại trước khi khóa hoặc đánh giá bằng tập khác. Nếu nguồn không thể kiểm tra hoàn toàn, ghi giới hạn tương ứng. [Model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) · [Nguồn dữ liệu công bố](https://huggingface.co/google/medgemma-1.5-4b-it)

### Ký hiệu của B2

| Ký hiệu | Ý nghĩa và điều kiện |
|---|---|
| Pool candidate ban đầu | Dự đoán EMA Teacher sau xử lý detector, lấy score **>0,50**. Đây là ngưỡng tạo pool. |
| **H** | Nhóm ứng viên có score **lớn hơn** ngưỡng thích nghi riêng của lớp. Ngưỡng nằm trong [0,70, 0,90]. |
| **U** | Nhóm ứng viên đã qua sàn 0,50 và có score **nhỏ hơn hoặc bằng** ngưỡng thích nghi của lớp. |
| **Mining thông thường từ U** | Khi lớp có H, số đề xuất từ U là **min(2, ⌊0,50 × số H của lớp⌋)** trước caps. Không ép có một đề xuất khi kết quả bằng 0. Số slot B2 cấp sau mọi caps có thể nhỏ hơn số đề xuất. |
| **Z2** | Quy tắc dự phòng B2 khi lớp có **0 ứng viên H**. Từ U, xét score **≥0,85** và uncertainty hồi quy hữu hạn **<0,02**, tối đa một đề xuất/lớp trước caps. Trong v0.3, **Z chỉ Z2**. |
| **U-only** | VLM chỉ chọn lại trong các slot mining thông thường từ U, cùng lớp và trong caps B2. H và Z2 chạy theo B2. |
| **0,50 trọng số** | Hệ số riêng cho positive RoI classification của pseudo-label được mining trong B2. Khác với sàn Teacher và tỷ lệ mining, dù cùng giá trị. |

### B3 tác động lên pseudo-label như thế nào

1. Chạy B2 tham chiếu cho batch, lưu H, U, slot thực cấp theo lớp sau mọi caps và mined set B2. Giữ candidate ID ổn định trước lọc. Replay ALL-OFF phải khớp H/U, thứ tự và kết quả chọn, lịch sử FIFO, quota/caps, `F_ref` và các kênh supervision theo audit.
2. Với lớp đủ điều kiện, xét incumbent từ tập U đã được B2 chọn và challenger U cùng lớp, đủ điều kiện theo nhánh mining của B2. Giữ nguyên Z2 trong v0.3. Loại challenger vi phạm caps hoặc thiếu vị trí cho phép. Xếp challenger theo score Teacher giảm dần rồi candidate ID tăng dần. Mỗi challenger phải nằm trong khoảng chênh score quy định với incumbent, tính bằng `max(score_incumbent − score_challenger, 0)`.
3. Gửi ảnh gốc/ROI có vùng đánh dấu và tên lớp, với cùng sơ đồ hiển thị khóa trước. Không đưa score Teacher, nhãn thật, trạng thái incumbent/challenger hay thông tin run vào prompt. Schema `{verdict: support|reject|uncertain, region: yes|no|uncertain}`. `support + region=yes` xác nhận dấu hiệu đúng lớp, đúng vùng. `reject + region=yes` xác nhận vùng xem được và bằng chứng bác bỏ ứng viên. Lỗi JSON, timeout, không chắc chắn, vùng mơ hồ hoặc hai lượt không đồng thuận đều **giữ lựa chọn B2** đối với giao dịch liên quan. Không diễn giải sự im lặng hay score tự báo cáo thành xác suất.
4. Chỉ đổi khi challenger được `support + region=yes` và incumbent được `reject + region=yes`, cả hai đã review. Giải quyết tuần tự theo class ID tăng dần rồi incumbent ID tăng dần. Mỗi lớp tối đa một swap mỗi logical batch. Kiểm tra lại cùng lớp, quota/caps và candidate ID duy nhất trước commit. Giữ H, Z2, số slot theo lớp, lớp/toạ độ Teacher, FIFO cập nhật từ pool gốc, cơ chế EMA và supervised loss. Dùng cùng đường gán/trọng số positive RoI classification của mined U như B2 và giữ normalizer tham chiếu. Kiểm tra RPN, regression và trọng số negative giữ đúng đường xử lý B2; không tái gán nhãn negative do VLM. Nếu adapter chưa chứng minh được bất biến đó thì HOLD kỹ thuật.
5. Khi huấn luyện được duyệt sau này, áp dụng luật trên với Teacher hiện thời của từng run B3 trên `U_b`. Offline replay chỉ dùng checkpoint cố định để có cùng candidate pool cho B2/B3. Log khi Teacher B3 tạo phân phối candidate khác và fallback thực tế. VLM không tham gia đánh giá detector.

## 3. Phân vai dữ liệu và thứ tự workflow

> **Phạm vi áp dụng.** Thứ tự phân pha và cách ly tiếp tục áp dụng. Phạm vi DEV và quyền mở từng bước của amendment theo mục 0.

1. **Audit đối chứng → ALL-OFF → DEV.** Giữ split nghiên cứu 3.426/734/734, partition seed 42, bốn budget lồng nhau, hai kiến trúc và mười seed. Dùng validation cũ cho DEV nếu xác minh được manifest. Các checkpoint B1 `LAST_EMA_TEACHER` đề xuất làm nguồn replay ghép cặp: S01 trên cả 8 ô, thêm S02 ở cả 8 ô để kiểm tra khi chuyển snapshot. Định trước danh sách trước khi xem nhãn hoặc kết quả DEV. Không nhập prediction, nhãn hay thống kê test vào pipeline lựa chọn.
2. **DEV khám phá có giới hạn.** Rút theo hash một danh sách ảnh DEV xếp sẵn, dùng 120 ảnh đầu và một lần mở rộng thêm tối đa 60 ảnh từ phần DEV đã định trước. Nếu bổ sung, chấm lại cả hai chính sách và các lượt cần so sánh trên cùng panel DEV đã mở rộng. Candidate, thứ tự ảnh, cách chia logical batches, FIFO ban đầu, checkpoints, renderer và paired sham được định trước. Cùng ảnh đi qua mọi cấu hình có liên quan. DEV chọn một cấu hình toàn cục cùng danh sách lớp được phép swap, ghi cả trường hợp thiếu hỗ trợ.
3. **Khóa → GATE.** Khóa config, lớp được phép, code, model/prompt, snapshot, dữ liệu, quy tắc chọn mẫu, kiểm định và tiêu chí trước khi chấm. Dùng một panel đánh giá có nhãn VinDr-CXR khác, chưa từng dùng để chọn checkpoint B0/B1/B2, phát triển prompt hoặc xem kết quả B3; đề xuất tối đa 300 ảnh trên cả 8 ô. Ưu tiên ảnh đủ truy vết ngoài 4.894 ảnh nếu chưa chứng minh được một phần cũ hoàn toàn chưa bị dùng. Kiểm tra trùng lặp ảnh và tương thích annotation/14 lớp. Đây là tập kiểm toán pseudo-label bổ sung; split dùng huấn luyện và đánh giá detector giữ theo nghiên cứu gốc. Nếu chưa có GATE phù hợp, hoặc trần 300 ảnh khó đủ support theo kế hoạch power/precision, giữ HOLD và trình người dùng quyết định trước khi chấm. Mở rộng hoặc đổi dữ liệu GATE cần giao thức được duyệt trước.
4. **Mỗi role có hai pha.** Pha A chỉ được đọc ảnh/Teacher, tạo candidate, replay B2, chạy VLM và controls, đóng băng/hash đồ thị đầu vào và dự đoán. Pha B mới ghép ground truth và tính metric. Với GATE, thông tin nhãn/kết quả không đi ngược lại Pha A. Sửa lỗi kỹ thuật có thể tiếp tục trên cùng GATE chỉ nếu chưa lộ kết quả chấm và cấu hình/phán đoán giữ nguyên. Sau khi kết quả GATE đã lộ, phiên bản đổi cấu hình, lớp hoặc tiêu chí cần GATE mới chưa sử dụng. Sửa lỗi ảnh hưởng kết quả đã lộ phải lập biên bản và tái xác nhận độc lập. [Tài liệu về holdout trong phân tích thích nghi](https://pubmed.ncbi.nlm.nih.gov/26250683/)
5. **Sau GO offline.** Xin phê duyệt riêng cho pilot online không dùng test. Pilot xác minh ALL-OFF, resume, caps, tốc độ, tỷ lệ fallback và kết quả thực thi ở cả hai kiến trúc. Báo p50/p95 latency và giờ GPU dự báo từng ô. Biên vận hành đề xuất cho pilot là overhead wall-clock không quá 25% so với B2 trên cùng phần cứng và cùng số update. Nếu biên không khả thi, HOLD để duyệt kế hoạch chi phí, giữ luật can thiệp đã xác nhận. Official training chỉ sau khi technical pilot đạt và được duyệt. Đọc sơ đồ theo thứ tự này: B0/B1/B2 là đối chứng đã chạy, chỉ B3 qua cổng khả thi VLM. Final test B3 vẫn đóng đến khi được duyệt riêng.

## 4. Visual reliance, lợi ích và sai hại

- **Ghép GT.** Khóa taxonomy, quy tắc ignore/crowd, IoU ≥0,50 cùng lớp với ghép một-một, thứ tự theo score Teacher và tie-break ID. Đối chiếu danh sách cuối B2/B3 với toàn bộ GT cùng ảnh để tính TP/FP và số GT được phủ; swap không được ghi TP phục hồi khi GT đã được một box khác ghép. Báo thêm IoU ≥0,75 như phân tích độ nhạy. TP/FP trong báo cáo là theo annotation đã khóa.
- **Lợi ích và sai hại.** Với cùng số slot U, báo ΔTP ròng trên 100 swap, TP phục hồi, TP bị mất, FP được loại và FP mới. Báo toàn pool chênh recall GT, TP retention, FP/ảnh No Finding, độ phủ logical batch, số ảnh/lớp đủ support, invalid/timeout/uncertain, chi phí mỗi 100 batch và chi phí mỗi TP tăng ròng nếu mẫu số dương. Báo cả 8 ô riêng, mọi lớp và lớp hiếm; không dùng số box/seed lặp làm cỡ mẫu độc lập. Tách cohort ngẫu nhiên dùng quyết định khỏi lát kiểm tra lớp hiếm mô tả.
- **Đối chứng hình ảnh ghép cặp.** Cùng prompt, class, candidate và hình học. So sánh ảnh đúng với ảnh trống có marker, marker/ROI dịch theo quy tắc tiền định và một ảnh tráo tương hợp view/vị trí/diện tích marker. Tráo đảo xác định trước từ panel của cùng role. Ảnh tráo có thể chứa cùng dấu hiệu và marker dịch có thể vẫn trỏ trúng GT. Với marker dịch hoặc ảnh tráo, Pha B loại cặp khỏi tương phản tương ứng nếu marker của control giao GT cùng lớp (IoU ≥0,50), theo luật đã khóa. So sánh discriminative TP/FP dựa trên trạng thái annotation của candidate gốc và ứng viên FP phải đủ điều kiện annotation để chấm. Chỉ lọc các trường hợp đã định nghĩa sau khi Pha A đóng bằng quy tắc độc lập với đáp án và báo số loại. Kiểm tra cả việc `support` giảm ở ứng viên đúng khi vùng bị thay đổi, và khả năng phân biệt giữa candidate đúng/sai cùng lớp. Báo `uncertain` riêng để nhận ra mô hình bỏ phiếu trắng hàng loạt khi ảnh bị đổi.
- **Đối chứng cùng số swap.** Trong cùng batch/lớp và khoảng chênh Teacher score, dùng seed cố định chọn swap phân bổ như B3 nhưng không dùng VLM hoặc GT. Bản án tham chiếu: trung bình qua 100 draw đã định trước. Khóa cả quy tắc đối sánh và minimum support. Cần ≥80% swap thật có đối chứng hợp lệ, báo phần không ghép và đánh giá độ nhạy trên toàn cohort. So sánh ΔTP/100 swap của B3 với sham. Chênh so B2 cho biết lợi ích của can thiệp, chênh so sham kiểm tra VLM chọn tốt hơn chỉ thay đổi slot.

## 5. Phạm vi DEV đề xuất để duyệt

> **Phạm vi áp dụng.** Các cấu hình và ngân sách dưới đây thuộc lịch sử v0.3. Cơ chế thêm box dùng ngân sách và lượt thử đã duyệt ở mục 0.4.

### Hai mẫu prompt cố định

- **P1.** “Inspect the marked region on this chest radiograph for [CLASS]. Does it show the named finding at that location? Return only the specified JSON. Use uncertain when location or image evidence is insufficient.”
- **P2.** “Inspect the marked region, then check adjacent anatomy for overlap or normal structures that could mimic [CLASS]. Decide whether the marked site supports or rejects the named finding. If either location or finding is unclear, use uncertain. Return only the specified JSON.”

Cả hai dùng cùng hướng dẫn enum/region. Mọi thay đổi câu chữ bên ngoài P1/P2, đổi model, mở lớp hoặc đổi mục tiêu nghiên cứu cần xin duyệt. Đối với biến thể hai lượt đọc, dùng hai rendering tiền định của cùng vùng (ảnh kèm marker và crop theo box với padding 25%). Chỉ chấp nhận quyết định đồng thuận cả hai.

| Cấu hình | Prompt | Chênh score tối đa | Ứng viên ưu tiên xem | Can thiệp |
|---|---|---:|---|---|
| 1 — mặc định | P1 | 0,05 | Tối đa 2 candidate/lớp | Một lượt đọc |
| 2 | P1 | 0,025 | 2/lớp | Một lượt đọc |
| 3 | P1 | 0,10 | 2/lớp | Một lượt đọc |
| 4 | P2 | 0,05 | 2/lớp | Một lượt đọc |
| 5 | P2 | 0,05 | 2/lớp | Hai lượt đồng thuận |

Mỗi cấu hình giới hạn **4 candidate duy nhất/logical batch** trên ảnh đúng, gồm cả incumbent và challenger. Biến thể hai lượt tối đa **8 request chính/batch**. Chia slot review theo class ID tăng dần, ưu tiên cặp hoàn chỉnh. Không cấp thêm review vì VLM trả `uncertain`. Controls chỉ chạy offline trên panel ghép cặp chỉ định trước và nằm trong ngân sách.

**Trần đề xuất cho vòng v0.3.** DEV tối đa 5 cấu hình khác nhau, một đợt bổ sung ảnh, một lần retry cho mỗi request lỗi kỹ thuật tạm thời. DEV tối đa 8.000 lượt gọi mới, 12 GPU-giờ hoặc 20 USD. GATE dự trữ riêng tối đa 12.000 lượt gọi mới, 18 GPU-giờ hoặc 30 USD. Dừng trước giới hạn đầu tiên có thể chạm, tính cả retry, controls, bootstrap/runtime tính phí theo tài nguyên và thời gian instance tính phí vào USD. Sau benchmark 50 request trong trần DEV, lập dự toán cả hai role dựa trên latency/đơn giá đã xác minh, trước khi mở rộng. Chạy GATE chỉ nếu đủ ngân sách cho panel và controls đã khóa. Với GATE, khóa trước số ảnh và chọn ngẫu nhiên theo hash từ danh sách đủ điều kiện, với kích thước panel không đổi sau khi xem kết quả. Nếu cần lấy mẫu phân tầng theo No Finding, người quản lý nhãn định danh panel, chuyển chỉ ID/ảnh cho Pha A, khóa xác suất chọn và dùng trọng số thiết kế cho metric quần thể; nhóm No Finding dùng mẫu số riêng. Trần là lựa chọn thiết kế đề xuất, cần xác nhận tính khả thi trên giá và throughput thực tế. Tập GATE mới sau lần xác nhận trượt cần ngân sách và quyền chạy được duyệt riêng.

## 6. Bộ tự động chọn lượt kế tiếp

> **Phạm vi áp dụng.** Quy tắc chọn cấu hình chi tiết dưới đây gắn với cơ chế đổi box v0.3. Với cơ chế thêm box, áp dụng danh sách thử và điều kiện dừng ở mục 0.4, đồng thời dùng nguyên tắc truy vết và cache tương thích bên dưới.

Thứ tự kiểm tra quyết định ở mỗi lượt đi từ tính toàn vẹn, kỹ thuật, đủ support rồi mới đến độ tốt của phương pháp. Mỗi cấu hình tính một lần dù khôi phục giữa chừng. Có thể dừng trước cấu hình thứ ba nếu đã đủ điều kiện, vi phạm tiêu chí dừng hoặc chạm trần. Ứng viên DEV chưa đạt có thể thử đến cấu hình thứ năm. Luôn bỏ qua cấu hình đã xét và giữ nguyên giới hạn ngân sách. Sau cấu hình 1, sử dụng lý do thiếu điều kiện có ưu tiên cao nhất.

| Quan sát DEV | Hành động tự động theo thứ tự |
|---|---|
| Vi phạm phân vai dữ liệu hoặc phát hiện trùng GATE đã chấm | Khóa phiên bản, ghi STOP toàn vẹn và chờ xử lý nguồn dữ liệu. |
| Lỗi tạm thời, parser/runtime có thể phục hồi | Sửa lỗi phục hồi, retry phần thiếu cùng cấu hình với cache tương thích. Lỗi làm đổi nội dung request, kết quả parse hoặc phương pháp phải chấm lại phần chịu ảnh hưởng và ghi revision; đổi phạm vi cần duyệt. Lỗi không khắc phục trong trần → HOLD. |
| Thiếu ảnh hữu hiệu/độ chính xác CI, chưa đủ support | Mở tối đa một tranche DEV 60 ảnh nếu còn kinh phí và manifest cho phép. Nếu pool đầy đủ vẫn thiếu cơ hội swap/coverage, thử 3. Nếu thiếu chứng cứ do hết khả năng lấy ảnh hay không định được comparator → HOLD. |
| Visual reliance hoặc tỷ lệ phản hồi hợp lệ thấp do prompt | Thử 4 → 5 nếu đầu vào và schema đã PASS kỹ thuật. |
| Mất TP/tăng FP hoặc ΔTP ròng thiếu dù có đủ swap | Thử 2 → 5. Ngưỡng STOP do hại nghiêm trọng dành cho GATE theo mục 7. |
| Thua sham hoặc thiếu lợi ích ròng sau khi các nguyên nhân ưu tiên hơn đã xử lý | Thử 4 → 2 → 5 → 3. |
| Nhiều nguyên nhân hoặc hết danh sách của một nguyên nhân | Ưu tiên: hại → visual reliance → coverage → lợi ích/sham. Khi danh sách tương ứng hết, xét cấu hình chưa thử theo thứ tự 2, 4, 5, 3. |
| Có ứng viên DEV đủ điều kiện đề cử | Dừng tìm kiếm, khóa ứng viên đầu tiên đạt toàn bộ điều kiện rồi chuyển sang GATE nếu đã có quyền chạy và đủ điều kiện dữ liệu/kinh phí. |

Lập danh sách lớp ứng viên trên DEV theo ngưỡng support và biên hại/lợi ích đã nêu ở mục 7. Kiểm lại toàn chính sách DEV sau khi áp dụng danh sách này. Xếp các kết quả gần đạt đã có support bằng thứ tự ít tiêu chí bắt buộc bị hụt hơn, rồi biên kết quả ΔTP so sham lớn hơn, rồi chi phí nhỏ hơn, rồi thứ tự bảng. Nếu mọi lượt thiếu support, báo **chưa xác định cấu hình tốt nhất** và nêu cấu hình có thông tin mô tả đầy đủ nhất. Không lấy ranking này để bỏ qua gate.

### Dùng lại evidence và hồ sơ mỗi lượt

- **Candidate/B2 replay.** Dùng lại khi cùng hình/role, snapshot và checkpoint hash, preprocessing/inference, candidate ID/order, batch plan, FIFO ban đầu và logic replay đã xác minh.
- **Raw VLM.** Khóa cache theo role/namespace, payload bytes, model/checkpoint, tokenizer/processor, prompt, renderer/ảnh/crop/control, decode, seed và runtime có liên quan. Chỉ tái dùng raw response hợp lệ với request hash trùng và manifest tương thích. Đổi Δscore, giới hạn hoặc luật áp dụng mà không đổi payload thì chỉ chấm lại và gọi mới cho candidate bổ sung. Sửa parser thì parse lại raw response nếu raw identity còn hợp lệ. Đổi prompt, model, ảnh hoặc rendering thì chạy lại đúng request đổi. Timeout/lỗi được lưu log; không xem lỗi cũ là đáp án. DEV và GATE tách cache và quyền đọc.
- **Evidence chấm.** Dùng lại association đã xác minh nếu cùng prediction/GT/evaluator và phép phân tích không đổi. Swap có thể thay đổi ghép một-một, nên phải tính lại matching trên tập lựa chọn mới. Mọi lần chấm báo version B2/B3, GT, control, scoring và dataset role.
- **Audit.** Ghi append-only config/candidate/response/metrics hashes, lớp, số ảnh/swap, cache hits/misses, lỗi, retries, GPU-giờ và USD, kết quả từng gate, reason code, cấu hình cha và diff, thời điểm, trạng thái commit. Resume xử lý idempotent theo request/batch key để tránh lặp tính chi phí hay ghi trùng. Báo cáo cuối giữ mọi cấu hình, tiêu chí còn thiếu, cấu hình tốt nhất quan sát được nếu xác định được và tổng chi phí thực tế.

## 7. Quy tắc đề cử DEV và GO/HOLD/STOP độc lập

> **Phạm vi áp dụng.** Các ngưỡng đo swap dưới đây thuộc cơ chế đổi box. Dùng mục 0.3–0.4 cho quyết định DEV và bước đề cử xác nhận của cơ chế thêm box.

Toàn bộ con số dưới đây là đề xuất để duyệt trước chạy. **0,025/0,05/0,10** ở bảng cấu hình là ngưỡng can thiệp DEV. Các mốc trong bảng sau là tiêu chí quyết định. Khi ký giao thức, khóa cả tiêu chí đề cử và tiêu chí xác nhận, estimand, mẫu số, khoảng tin cậy, phân tầng và luật dừng. Bộ tự động không sửa các thông số quyết định này.

| Kiểm tra | Điều kiện đề xuất |
|---|---|
| Support và whitelist | Mỗi lớp được bật có ≥30 ảnh khác nhau có candidate được review, ≥20 swap trên ≥15 ảnh khác nhau và đủ TP/FP cho panel kiểm tra hình ảnh, đề xuất ≥20 ảnh distinct mỗi loại trên toàn whitelist. Sham ghép ≥80% như mục 4. Độ phủ swap tối thiểu 5% logical batches toàn panel và ≥2% ở mỗi ô ngân sách × kiến trúc. Báo mẫu số có ≥1 cơ hội B2 song song với mẫu số toàn batch. |
| Lợi ích U | Điểm ước lượng B3−B2 ≥5 TP ròng/100 swap và cận dưới >0. Cận dưới B3−sham >0 trên phần ghép. Mỗi lớp đã khóa cần ΔTP ròng điểm ước lượng ≥0 và đạt giới hạn hại theo lớp. |
| Sai hại | All-pool recall GT B3−B2 có cận dưới ≥−1 điểm phần trăm. FP/ảnh No Finding có cận trên ≤+0,05. Tỷ lệ mất TP trong incumbent đã swap có cận trên ≤20% cho từng lớp bật. Cần tối thiểu 30 ảnh No Finding riêng biệt toàn panel và khoảng tin cậy ước lượng được. |
| Phụ thuộc ảnh | Trên candidate TP ghép cặp, tỷ lệ support đúng vùng ảnh thật cao hơn ảnh trống và marker dịch ≥10 điểm phần trăm theo điểm ước lượng, với cận dưới mỗi chênh lệch >0. Chênh balanced accuracy phân biệt TP/FP giữa ảnh thật và ảnh tráo có cận dưới >0, với mọi uncertain tính sai cho mỗi loại. |
| Kỹ thuật và chi phí | Parity ALL-OFF, isolation, schema, replay/dedup và kiểm tra caps đều PASS. Tỷ lệ parser/timeout unresolved ≤2% request chính và chi phí trong mọi trần. |

DEV đề cử cấu hình khi đủ minimum support, đạt các ngưỡng **điểm ước lượng** và điều kiện kỹ thuật, đồng thời whitelist có ít nhất một lớp. Với tiêu chí nêu bằng cận khoảng tin cậy, DEV dùng đúng biên đó trên điểm ước lượng, vẫn tính và lưu CI để phân biệt thiếu precision. GATE chạy đúng whitelist đã khóa, áp dụng tất cả cận ở bảng và không loại lớp hậu nghiệm để đạt GO. Chọn block logical batch gồm các image IDs khác nhau và dùng cùng draw cho mọi điều kiện/snapshot của một block. Tính bootstrap 10.000 lần, seed 45.111.726, trên paired block, giữ các snapshot và thứ tự replay gốc, tính lại tỷ lệ từ counts. Diễn giải các CI có điều kiện trên snapshot/fixed replay đã chọn, kiểm tra độ nhạy theo cụm nhiều logical batch liên tiếp để phát hiện phụ thuộc do FIFO. Khóa batch-size theo B2 audit, cùng roster và thứ tự ảnh cho mọi ô và snapshot. Cần ít nhất 50 block không trùng ảnh có thể resample trong GATE và chạy phân tích độ nhạy bằng cụm 4 logical batches liên tiếp. Nếu kết luận lợi ích hoặc giữ an toàn đổi dấu theo cách gom cụm, ghi HOLD. Khóa kế hoạch và kiểm tra overlap trước khi chấm. Đề xuất các cận một phía đồng thời mức 95% bằng Bonferroni trên tổng số bất đẳng thức dùng để cấp GO của whitelist khóa. CI bất định/suy biến hay support thực tế quá ít → HOLD. Báo 8 ô ngang trọng số cho kết quả theo ô và báo estimand gộp theo counts cho gate swap. Các kết quả lớp hiếm có ít quan sát được báo cùng mẫu số.

- **GO offline** khi toàn bộ tiêu chí GATE đạt cho cấu hình khóa và provenance hợp lệ. Dừng vòng tự động, xuất hồ sơ GO offline. Không suy ra mAP sau training.
- **HOLD** khi lỗi kỹ thuật, thiếu nguồn/tập độc lập, khoảng bất định chưa phân xử, chạm trần, hoặc hết cấu hình mà vẫn còn tiêu chí chưa có bằng chứng quyết định. Kết quả GATE không đạt nhưng ngoài STOP đóng lần xác nhận đó dưới HOLD. Trở lại DEV nếu còn phạm vi/ngân sách đã duyệt. Chạy lại phiên bản thay đổi chỉ trên GATE mới khi đã được duyệt.
- **STOP phiên bản nghiên cứu** khi có bằng chứng đã đưa dữ liệu bị cấm vào lựa chọn/chấm hoặc xác nhận độc lập sai tư cách, hoặc có bằng chứng hại nghiêm trọng trên GATE (cận trên recall Δ <−3 điểm phần trăm hoặc cận dưới FP/ảnh No Finding Δ >+0,10). Ngoài ra, nếu vét hết 5 cấu hình với support đầy đủ và mỗi cấu hình đều có bằng chứng DEV loại trừ ít nhất một biên bắt buộc theo hướng bất lợi bằng CI đã định trước, dừng phạm vi hiện tại với STOP do vô vọng. Đối với nhánh này, khóa các cấu hình/lớp có thể xét trước và điều chỉnh theo số lượt tối đa; whitelist được chọn theo DEV phải được bao phủ bởi suy luận đồng thời, hoặc kết luận HOLD. STOP do vô vọng giới hạn ở không gian đã thử và tập DEV. Thay đổi tiêu chí hay mở lại phạm vi cần giao thức phiên bản mới để người dùng duyệt.

## 8. Đánh giá Student detector và đầu ra trả lời câu hỏi

> **Phạm vi áp dụng.** Phần dưới giữ endpoint và hợp đồng nghiên cứu gốc. Các số 80 cặp, tám ô, mốc update và phương án ablation là hồ sơ thiết kế v0.3. Amendment chỉ duyệt sáu ô cho VAL_DEV. Ma trận ghép cặp Student và ablation cho cơ chế thêm box chờ khóa và phê duyệt riêng.

### 8.1. Chính sách checkpoint và ghép cặp

**Endpoint chính đề xuất** là **Student cuối tại update đã định trước**, dùng bbox mAP@[0.50:0.95] trên 14 lớp với evaluator chung, không đặt ngưỡng score vận hành trước khi tính AP. Ghép B3−B2 và B3−B1 theo đúng training seed, membership L/U, budget, kiến trúc, update, evaluation role và evaluator. Giữ 1.032 updates ở 1% và 2.064 ở 5/10/20%. Đầu ra Student là phần bổ sung cần phê duyệt vào giao thức đánh giá. Các metric và vai trò BEST EMA Teacher đã khóa trong bộ output hiện tại được tiếp tục xuất theo hợp đồng cũ.

- Kiểm kê **B1/B2 trước khi khóa kế hoạch training B3**. Với mỗi cặp, xác minh weights Student, update và hash file nguồn, ánh xạ state-dict rõ ràng và khả năng load đúng kiến trúc. Ví dụ B2 Swin-T 20% S10 có `latest_resume.pth` tại update 2.064, song checkpoint index chỉ xác nhận tên và update của file resume. Các file BEST/LAST của run này được ghi rõ là EMA Teacher. Kiểm tra trực tiếp nội dung file resume vẫn còn mở. [Checkpoint index B2](https://drive.google.com/file/d/18e0xAvHLPcGtlXQRgVFhyO1rh7KOiywk/view)
- Nếu thiếu weights Student, ghi cặp thiếu và lý do. Ước lượng trên cặp đủ là kết quả giới hạn phạm vi khi chưa đủ thiết kế 80 cặp. Cần người dùng duyệt giao thức khôi phục hoặc thu hẹp estimand trước khi khóa training. Số EMA Teacher có thể báo riêng theo hợp đồng vai trò tương ứng. Kết luận Student chỉ dựa trên Student.
- **SQ1, SUP và so sánh thứ cấp.** B0 là detector supervised. Đề xuất ghép với B0 cuối cùng số update nếu còn checkpoint và đã audit. Bảng lịch sử B0 BEST với B1/B2/B3 BEST EMA giữ cột checkpoint role rõ ràng và diễn giải theo quy tắc BEST của từng arm. Nếu chỉ có B0 BEST thì B3 Student−B0 BEST chỉ là đối chiếu khác quy tắc chọn checkpoint, ghi rõ và phân tích riêng. Không dùng bảng khác vai trò để điền vào bảng Student ghép đồng nhất.
- Trong mỗi cặp tính chênh lệch mAP thô, lấy trung bình 8 ô với trọng số bằng nhau trong từng seed, rồi tổng hợp **10 giá trị theo seed**. Báo mean, SD, CI t hai phía 95% và chênh lệch theo cả 8 ô. Báo độ nhạy theo từng budget, kiến trúc và leave-one-seed-out. Đơn vị trong file là [0,1], đổi sang điểm AP khi trình bày. Báo B3−B2 trước và B3−B1 tiếp theo. Tuyên bố Student cải thiện so với **cả hai** đối chứng cần bằng chứng dương ở cả hai phép theo kế hoạch kiểm định đã khóa. B3−B0 là so sánh phụ. Với CI chứa 0, báo chưa đủ bằng chứng cải thiện.
- **Firewall.** Khóa checkpoint, evaluator, grid điểm vận hành và kế hoạch thống kê trước khi xin cấp quyền final test. Tập test cố định đã dùng trong nghiên cứu trước. B3 và các đánh giá lại Student lịch sử dùng test chỉ sau cấp quyền tương ứng. Dữ liệu và kết quả test bị loại khỏi việc điều chỉnh B3.

### 8.2. SQ2 và SQ3

- **SQ2, candidate và GT.** Báo riêng số/tỷ lệ **retained TP** (TP B2 vẫn được giữ), **rejected FP** (FP đã được B2 chọn nay bị loại), **recovered TP** (TP mới được B3 chọn) và **newly accepted FP** (FP mới được B3 chọn). Thêm **lost TP** và FP giữ lại để biểu thị đánh đổi. Lưu candidate ID, trạng thái chọn B2/B3, class, box, score, IoU, verdict, swap ID và GT association. So sánh theo 14 lớp, IoU 0,50 và 0,75, ảnh/batch review và can thiệp, phân nhóm lớp ít hỗ trợ đã định trước. Công bố số ảnh có GT từng lớp, số candidate được review, số lần swap và số candidate thực đóng góp, kể cả lớp không đủ điều kiện can thiệp. Ghi counts và mẫu số. Đếm GT được phục hồi riêng ở cấp đối tượng sau phép ghép một-một để xử lý trùng box. Candidate-level và object-level có thể khác nhau.
- **SQ2, supervision thật.** Offline chỉ replay lựa chọn. Training ghi các batch đã commit và ở từng candidate lưu kết quả ghép positive ROI, số positive ROI thực dùng, trọng số classification trước/sau, tổng weight hữu hiệu và lý do không đóng góp. Với candidate không có positive ROI hoặc trọng số bằng 0, số đóng góp Student bằng 0. Báo theo lớp và tách candidate được chọn khỏi candidate thực đóng góp. Dùng định nghĩa hợp đồng cho `Q_pseudo` trên snapshot LAST EMA Teacher với positive classification nonzero. Báo rõ metric này và bằng chứng batch online thuộc hai nguồn khác nhau.
- **SQ3, can thiệp ảnh.** So sánh cùng candidate/prompt với ảnh thật, ảnh trống có marker, vùng đánh dấu dịch và ảnh tráo tương hợp. Ghi đủ control đã khóa, điều kiện khớp và trường hợp loại do vùng control trùng dấu hiệu thật. Báo chênh lệch ghép cặp về support và phân biệt TP/FP, CI, uncertain và coverage. Đối chứng cùng số swap kiểm tra VLM chọn tốt hơn việc đổi ứng viên cùng mức độ. Kiểm tra vùng trống và tráo có thể tạo phân phối ảnh khác. Diễn giải cùng bằng chứng marker dịch và báo giới hạn.
- **SQ3, recall tại mức FP chung.** Giữ `score=0.50` làm điểm báo cáo tương thích B0–B2. Đồng thời khóa trên validation một grid FP/ảnh chung trước final test. Đề xuất các mốc **0,25, 0,50 và 1,00 FP/ảnh** nếu đủ miền hỗ trợ, IoU 0,50 và cùng NMS/maxDets. Báo FROC, recall và FP/ảnh đạt được ở các ngưỡng chọn trên validation rồi áp dụng nguyên xi lên test. Đối chiếu recall tại cùng FP trong miền FROC giao nhau theo quy tắc nội suy khóa trước, không ngoại suy và không chọn cấu hình theo kết quả test. Tách FP/ảnh toàn bộ, FP/ảnh No Finding và tỷ lệ ảnh No Finding có ít nhất một FP. Báo Δrecall, CI theo cặp, coverage tại từng điểm và đường biểu diễn theo từng arm. Thiếu dự đoán hoặc score của arm nào thì ghi thiếu arm/điểm, kèm mẫu số. Các đường cong trên EMA Teacher, nếu tạo, có nhãn vai trò riêng.

### 8.3. Ma trận đầu ra và hiện vật cần kiểm chứng

Giữ tên, cột, đơn vị và định nghĩa của hợp đồng khóa. Tên file có chữ *đề xuất* bên dưới là đầu ra bổ sung cần được khóa schema trước khi viết code. Mỗi output gắn `run_id`, attempt, phương pháp, kiến trúc, budget, training seed, split/role, hash checkpoint/evaluator/config/dataset, phiên bản schema và checksum thích hợp. Export validation, final test, replay và training tách theo role. B0 có trường pseudo-label/VLM là không áp dụng. B1 không có hành động VLM và B2 là reference không VLM. Chỉ ghi 0 khi thực sự quan sát được 0. Trạng thái không áp dụng, thiếu artifact và chưa xác minh là các giá trị khác nhau.

| Câu hỏi | Output cần xác minh | Artifact hiện có và phần bổ sung |
|---|---|---|
| Câu hỏi chính và SQ1 | mAP của từng run, join 80 cặp, 10 chênh lệch trung bình seed, CI, coverage cặp, độ nhạy budget/kiến trúc, bốn arm và checkpoint role | Giữ `validation_history.csv`, `classwise_validation_ap.csv`, `validation_best_teacher.json`, `checkpoint_index.json`, `run_manifest.json`, `method_pair_effects_v1.csv` và CSV final test lịch sử. Bổ sung đề xuất `student_checkpoint_audit.csv`, `student_detector_metrics.csv`, `student_paired_effects.csv`, `student_paired_summary.csv`. |
| SQ2 — chất lượng candidate | Bốn nhóm TP/FP và lost TP, IoU, coverage, mẫu số, lớp ít hỗ trợ, thay đổi GT được phủ | Giữ `teacher_candidate_pool.parquet`, `b2_reference_selection.parquet`, `b3_variant_selection.parquet`, `gt_matching.parquet`, `offline_summary_by_class.csv` và bốn file evidence mở rộng. |
| SQ2 — supervision Student thực nhận | Candidate nào tạo positive RoI, trọng số hữu hiệu và giao dịch batch đã commit | Giữ schema audit batch B2 và `pseudo/qpseudo_validation.json`. Nếu run lịch sử thiếu log ROI, ghi thiếu evidence supervision thật của arm đó, dù replay có thể tái tạo lựa chọn. Bổ sung đề xuất `student_supervision_usage.parquet`, join theo run, attempt, batch và candidate. Tổng hợp theo lớp và optimizer update. |
| SQ3 — phụ thuộc ảnh | Hiệu ứng can thiệp vùng, controls, sham cùng số swap, CI và giới hạn | Giữ `vlm_request_manifest.jsonl`, `vlm_response_cache.jsonl`, `falsification_controls.csv`, `matched_burden_controls.csv`. Lưu mapping gốc/control, eligibility, raw response, seed và hash payload. |
| SQ3 — operating points | Recall, FP/ảnh, Δrecall tại FP chung, FROC, chỉ số No Finding và CI | Giữ prediction và operating-point output lịch sử khi đủ provenance. Bổ sung đề xuất `detector_froc_points.csv`, `paired_operating_points.csv` và hình FROC. Gắn checkpoint role trên mọi dòng/đường. |
| Quyết định và tái lập | Cấu hình được thử, diff, chi phí, evidence pass/fail, quyết định và audit | Giữ `offline_verification_manifest.json`, `offline_audit_report.json` và schema quyết định theo hợp đồng. Bổ sung đề xuất `dev_trials.jsonl` cho vòng thử. |

Bốn file evidence của extension gồm `gt_matching_evidence.parquet`, `u_replacement_evidence.parquet`, `reliability_image_cluster_counts.parquet` và `reliability_class_action_evidence.json`. Trường dành riêng cho can thiệp H2 cần quy tắc trạng thái áp dụng được audit nếu U-only được duyệt. Trước khi khóa pipeline, bổ sung mapping từng field và kiểm tra backward compatibility theo hai hợp đồng. [Hợp đồng metric/output](https://chatgpt.com/library?file_id=libfile_9b032fa049fc8191af21913ed0de2dab&account_id=personal) · [Hợp đồng evidence offline bổ sung](https://chatgpt.com/library?file_id=libfile_18cb130283fc8191b6b2de9b441d3625&account_id=personal)

### 8.4. Ablation đã duyệt ở cấp thiết kế

> **Phạm vi áp dụng.** Phê duyệt trong phần này gắn với cơ chế đổi box v0.3. Ablation của cơ chế thêm box cần đặc tả và quyền chạy riêng.

| Nhánh | Thay đổi can thiệp | Vai trò |
|---|---|---|
| **SSL+REF (B2)** | Refinement phi VLM theo amendment mining 0,50 và implementation B2 chính thức. | Đối chứng trực tiếp. Dùng lại run đã kiểm toán. |
| **SSL+VLM_U (B3 chính)** | Trong nhánh mining thông thường từ U, chỉ đổi khi VLM bác bỏ ứng viên B2 và xác nhận ứng viên thay thế cùng lớp ở đúng vùng. | Giữ ma trận chính 80 run. |
| **U chọn ngẫu nhiên** | Dùng cùng lớp đã khóa, tập cặp được phép thay, biên chênh score, quota và caps. Chọn cặp hợp lệ bằng seed cố định theo tỷ lệ can thiệp mục tiêu từ DEV, không gọi VLM. | Nhánh ablation huấn luyện duy nhất. |
| **ALL-OFF (SSL+VLM_UH_OFF)** | Tắt can thiệp VLM và thay thế đối chứng. Đối chiếu lựa chọn và đường loss với B2. | Kiểm tra parity kỹ thuật trước thí nghiệm, không có ma trận huấn luyện ablation riêng. |

Các nhánh giữ H và Z2 theo B2. Phạm vi ablation này là can thiệp mining thông thường từ U. Phương án H-only và U+H nằm ngoài thiết kế đã duyệt.

**Phạm vi và endpoint.** Dùng budget **10% × R50-FPN và Swin-T-FPN × 10 training seed ghép cặp**, tối đa **20 run ablation mới** khi dùng lại được B2 và B3 chính. Dùng chung dữ liệu, init, lịch optimizer, số update, loss, evaluator và tiêu chí chọn dữ liệu. Chấm **Student tại update 2.064 trên validation**. Ma trận chính, quyền final test và phép chính Student B3−B2 theo mục 8.1. B1 và B0 tiếp tục là đối chiếu của nghiên cứu chính.

**Đối chứng chọn ngẫu nhiên.** Trước huấn luyện, dùng cấu hình B3 chốt trên DEV và lưu tỷ lệ thực hiện swap trong các cơ hội hợp lệ theo kiến trúc, lớp và khoảng chênh score Teacher đã định trước. Cơ hội hợp lệ là một trường hợp batch/lớp có slot mining thật và có ít nhất một cặp incumbent–challenger thỏa luật review/caps trước khi đọc verdict. Khóa định nghĩa stratum, mẫu số, quy tắc cho strata ít hỗ trợ, seed ngẫu nhiên tách khỏi data augmentation và luật lấy cặp trước pilot online. Nhánh đối chứng xác định eligibility từ Teacher của chính run đó, dùng tỷ lệ đã khóa để quyết định có swap, rồi rút một cặp trong cùng stratum từ tập hợp lệ. Không dùng GT, phản hồi VLM, log action của run B3 đang huấn luyện hoặc dữ liệu test để chọn cặp. Ghi riêng cơ hội, swap thành công và swap bị chặn bởi giới hạn. Không điều chỉnh tỷ lệ dựa trên kết quả Student.

Teacher có thể phân kỳ giữa hai nhánh. Trước khi đọc mAP, khóa ngưỡng chấp nhận mức chênh can thiệp và minimum support cho audit. Kiểm tra theo kiến trúc và báo theo lớp, cả số swap, tỷ lệ swap trên cơ hội hợp lệ, độ phủ batch, phân bố chênh score và số candidate thực đóng góp positive RoI. Nếu thiếu support hoặc can thiệp vượt biên cân bằng đã khóa, vẫn báo chênh mAP Student và CI. Khi đó, phép so sánh cho biết khác biệt giữa hai chính sách được thực thi, với đóng góp riêng của VLM chưa phân giải được.

**Phép so sánh và vai trò đối với câu hỏi.**

| Phép so sánh | Diễn giải | Báo cáo |
|---|---|---|
| **B3−B2** | Giá trị tăng thêm của B3 trên toàn bộ phương pháp B2. Kết quả tại 10% là lát ablation theo budget. | Câu hỏi chính và SQ1. Bbox mAP Student, ước lượng ghép cặp, CI và độ nhạy theo điều kiện. |
| **B3−U chọn ngẫu nhiên** | Giá trị của việc chọn theo bằng chứng VLM so với chọn ngẫu nhiên khi audit cho thấy mức can thiệp đủ tương đương. | SQ1 và SQ3. mAP, recall tại mức FP/ảnh chung và FP trên No Finding. |
| **U chọn ngẫu nhiên−B2** | Tác động của chính sách đổi ứng viên phi VLM so với B2. | SQ1. mAP, CI và chênh lệch theo kiến trúc. |

Ở budget 10%, tính chênh từng cặp, lấy trung bình hai kiến trúc theo từng seed rồi báo mean và CI t hai phía 95% từ 10 chênh lệch theo seed. Báo riêng hai kiến trúc, số cặp đủ checkpoint, kết quả từng seed và phần thiếu. Báo ablation là phân tích bổ trợ tại 10%. Với CI chứa 0, mức cải thiện tương ứng chưa được xác lập. Dữ liệu ablation validation phục vụ đánh giá các nhánh đã khóa, không đưa ngược vào chọn B3, chỉnh prompt hoặc hiệu chỉnh gate.

**Hai phép phân tích offline cho SQ2.** Dùng cùng ảnh, candidate pool, quota/caps, thứ tự review và phản hồi cache sau khi cấu hình chính đã khóa. Chỉ xét cặp đã được review đầy đủ trong tập dùng chung. Giữ tập đánh giá và IoU như mục 8.2.

1. **Chỉ yêu cầu VLM xác nhận ứng viên mới.** Bỏ điều kiện bác bỏ ứng viên B2, giữ yêu cầu VLM xác nhận challenger đúng vùng. So với B3 đầy đủ để đo lợi ích và sai hại từ việc yêu cầu bác ứng viên đang giữ.
2. **Chỉ yêu cầu VLM bác ứng viên cũ.** Giữ yêu cầu bác incumbent đúng vùng, chọn challenger có score Teacher cao nhất trong tập hợp lệ dùng chung, rồi tie-break theo candidate ID. Không dùng verdict của challenger trong phép thử này. So với B3 đầy đủ để đánh giá giá trị của xác nhận ứng viên thay thế.

Báo counts và mẫu số cho retained TP, rejected FP, recovered TP, newly accepted FP và lost TP theo lớp, IoU 0,50/0,75, số swap và độ phủ. Báo cả hiệu ứng ròng trên cùng panel và hiệu ứng trên 100 swap khi mẫu số đủ. Nếu cache thiếu phản hồi hợp lệ, đánh dấu phần thiếu và báo tỷ lệ bao phủ. Các phép thử này không cần huấn luyện thêm và không tính là cấu hình DEV cạnh tranh. Chạy tách khỏi quyết định GO sau khi khóa output chính. Các đối chứng ảnh thật/ảnh trống/marker dịch/ảnh tráo ở mục 4 trả lời **SQ3**, gồm phụ thuộc vùng ảnh và giới hạn của thay đổi ảnh.

**Đầu ra để audit ablation.** Dùng lại manifest, checkpoint index, prediction, validation history, artifact đối chứng cùng số swap và hợp đồng evidence. Đề xuất ba file bổ sung để khóa schema, không thay cột artifact hiện hành.

| Artifact đề xuất | Nội dung tối thiểu |
|---|---|
| `ablation_run_manifest.json` theo run | Vai trò nhánh, 10%/kiến trúc/seed/update, B2/B3 reference, hash config và Student checkpoint, evaluator, tỷ lệ can thiệp theo stratum, nguồn DEV và giới hạn cân bằng. |
| `ablation_intervention_audit.parquet` | Run/attempt, batch, class, stratum score, candidate cũ/mới, eligibility và lý do fallback, swap trước/sau caps, số positive RoI và trọng số thực dùng nối với log Student. |
| `ablation_paired_results.csv` | Cặp B3−B2, B3−đối chứng và đối chứng−B2, seed/kiến trúc, outcome Student, role validation, mAP/AP theo giao thức, recall/FP và trạng thái so khớp mức can thiệp. Báo kèm tổng hợp CI. |

Handoff ablation sau chạy phải gồm số run đạt, cặp hợp lệ, độ cân bằng can thiệp, kết quả SQ1–SQ3, chi phí và giới hạn kết luận. Phê duyệt thiết kế ablation không mở quyền huấn luyện hay final test.

## 9. Phê duyệt cần thiết và tiến độ

> **Phạm vi áp dụng.** Đây là ảnh chụp tiến độ của hồ sơ v0.3. Xem mục 0.6 cho dashboard hiện hành và mục 0.4 cho quyền thực thi.

**Đã duyệt phạm vi ablation** gồm B3 chính U-only, một đối chứng huấn luyện chọn ngẫu nhiên trong U, hai phân tích offline và ALL-OFF kiểm tra parity. **v0.3 chờ duyệt tổng thể trước code.** Trước khi khóa chạy, xác minh tập GATE, dự toán chi phí, checkpoint Student lịch sử và quy tắc/biên so khớp can thiệp của ablation. Khi cần Vast, mỗi lượt cung cấp đúng một lệnh, kèm cách theo dõi và output phải đối chiếu. Pilot, training và final test cần quyền riêng.

| Hạng mục B3 | Bằng chứng của bản thiết kế này |
|---|---|
| 1. Dữ liệu/pairing | 80 cặp B0/B1 khớp CSV. 80 thư mục B2. Cả 8 ô có mẫu validation S01. Full contract B2, weights Student và GATE chưa xác minh. |
| 2. B2 adapter/ALL-OFF | Quy tắc thiết kế; chưa chạy bản mới |
| 3. Renderer/payload | Quy tắc thiết kế; chưa chạy bản mới |
| 4. Model/runtime | Model đề xuất; chưa benchmark |
| 5. Parser/schema | Quy tắc thiết kế; chưa chạy bản mới |
| 6. Cache/provenance | Quy tắc thiết kế; chưa chạy bản mới |
| 7. Xếp hạng lại U | Quy tắc thiết kế; chưa chạy bản mới |
| 8. Can thiệp H | Ngoài phạm vi v0.3; chưa đánh giá |
| 9. Phase A và cô lập | Quy tắc thiết kế; chưa kiểm tra |
| 10. Đối chứng/Phase B | Quy tắc thiết kế; chưa có kết quả |
| 11. Bộ tự động và quyết định | Quy tắc thiết kế; chưa chạy |

**Tiến độ chung** — phạm vi ablation đã duyệt. Bộ tài liệu v0.3 chờ duyệt trước code. Unit tests và module closure của v0.3 chưa có bằng chứng. Khả thi offline chưa xác minh. Official training B3 chưa được cấp quyền. Final test B3 đóng.


### Handoff và bản Methodology khi phê duyệt training

Mỗi vấn đề kết thúc có handoff ghi quyết định, bằng chứng, phần còn thiếu, artifact bàn giao, điều kiện mở bước tiếp và quyền thực thi. Khi phê duyệt training, xuất **`B3_Methodology_Training_Approved_VI.md`** riêng trước lần chạy official training. File phải đủ để viết phần Methodology, gồm định nghĩa các arm, nguồn dữ liệu và chia tập, budget/seed, thuật toán B2/B3 và pseudo-code, kiến trúc và lịch huấn luyện, checkpoint Student/EMA, VLM/prompt/quota/cache, tập và controls offline, quy tắc chọn cấu hình và bằng chứng GO, thiết kế ablation U đã duyệt, quy tắc so khớp mức can thiệp, định nghĩa tất cả đầu ra cho SQ1–SQ3, estimand/CI, điểm vận hành, provenance/commit/hash, chi phí và giới hạn. Phần mô tả quy trình dùng cấu hình đã khóa tại thời điểm phê duyệt. Đánh dấu phần kết quả chưa có và cập nhật theo artifact sau chạy.

### Nguồn bổ sung

- BEST EMA validation B2 R50-FPN S01 theo budget. [1%](https://drive.google.com/file/d/1a2tWntRQ9agAuSDwSHyfero6wdX-2KSR/view) · [5%](https://drive.google.com/file/d/1VanY3dirgL2KEn3cZB6Xa0DxtHN9NVuq/view) · [10%](https://drive.google.com/file/d/1qZ7ZwA8ObThhbwW4obb9H7uQGEA2QkHX/view) · [20%](https://drive.google.com/file/d/1vAs9CS5nkX9tC3oms0nwuLNPEB1mbieO/view)
- BEST EMA validation B2 Swin-T-FPN S01 theo budget. [1%](https://drive.google.com/file/d/1pi9U8BM_ZJBj_3ELWF1akY7-QKJIDziI/view) · [5%](https://drive.google.com/file/d/1GCOUNw9AUCJWKtlk7WO7D_i1qlJoEzLw/view) · [10%](https://drive.google.com/file/d/1SGVv-Kf2FWC35orYiMI9Lj2BTfAT43Ga/view) · [20%](https://drive.google.com/file/d/1Y70vvxc--m3z3ypX-kFK9ZJ87s55axWH/view)
- Bài báo mô tả VinDr-CXR gốc và định danh ảnh. [VinDr-CXR Data Descriptor](https://www.nature.com/articles/s41597-022-01498-w)