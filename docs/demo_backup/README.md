# Bộ ảnh dự phòng Demo Offline (GUI PySide6)

Bộ ảnh chụp trực tiếp từ ứng dụng Form PySide6 (`python main.py`, cấu hình chuẩn: `pop_size = 30`, `max_iter = 100`, `max_evals = 3000`, `seed = 42`, chế độ `So sánh song song (GA vs WOA)`), dùng làm phương án dự phòng khi trình bày trực tiếp gặp sự cố môi trường hoặc dùng minh họa trong báo cáo/slide.

| Thứ tự | Tệp ảnh | Kịch bản & chế độ | Nội dung trình chiếu | Kết quả nổi bật |
|:---:|---|---|---|---|
| 1 | `01_s1_small_max_flow_network.png` | `s1_small.json` · `max_flow` | Tab 1: Đồ thị mạng luồng & bảng so sánh | GA & WOA cùng đạt tối ưu `13.0000` (hai cạnh nút cổ chai `s→b`, `a→t` bão hòa đỏ đô) |
| 2 | `02_s1_small_min_cost_network.png` | `s1_small.json` · `min_cost` | Tab 1: Đồ thị mạng luồng tối thiểu chi phí | GA & WOA cùng đạt tối ưu `24.0000` (dồn toàn bộ 8 đơn vị qua `s→a→t`, nhánh `s→b→t` đóng nét đứt) |
| 3 | `03_s6_traffic_min_cost_network.png` | `s6_traffic.json` · `min_cost` | Tab 1: Mạng giao thông 10 đỉnh, 18 cạnh | GA đạt đúng tối ưu `84.0000` (`31 lần đổi · Hội tụ @36`), WOA đạt `86.0000` |
| 4 | `04_s3_large_min_cost_convergence.png` | `s3_large.json` · `min_cost` | Tab 2: Đường cong hội tụ theo `Evaluations` | Cho thấy rõ WOA hội tụ sớm (~400 evals) nhưng chững ở `-38.34`, còn GA tiếp tục cải thiện tới `-36.51` |
| 5 | `05_infeasible_min_cost_cut_proof.png` | `infeasible.json` · `min_cost` | Tab 3: Chi tiết luồng & Chứng minh vô nghiệm | Cả GA và WOA báo `Vô nghiệm (thiếu 3.00)`, kèm `cut_proof` chứng minh `required_flow = 10 > cut_capacity = 7` qua lát cắt `s->a, s->b` |
