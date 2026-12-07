# 🌊 ỨNG DỤNG THUẬT TOÁN GA VÀ WOA CHO BÀI TOÁN NETWORK FLOW
> **Đồ án cuối kỳ môn Trí tuệ nhân tạo — Nhóm 8**  
> **Giảng viên hướng dẫn:** Bộ môn Trí tuệ nhân tạo  

---

## 📌 1. Giới thiệu đề tài

Dự án tập trung nghiên cứu, cài đặt lại từ đầu (from scratch) và so sánh thực nghiệm hiệu năng giữa hai thuật toán tiến hóa & tối ưu hóa bầy đàn:
1. **Thuật toán Di truyền (Genetic Algorithm - GA)**
2. **Thuật toán Tối ưu hóa Bầy Cá Voi (Whale Optimization Algorithm - WOA)**

cho bài toán **Tối ưu luồng trong mạng (Network Flow)** ở cả hai dạng:
- **Max Flow:** Tối đa hóa tổng lưu lượng luồng từ nguồn ($source$) đến đích ($sink$).
- **Min Cost Flow:** Đạt đúng lượng luồng yêu cầu ($required\_flow$) với tổng chi phí trên các cạnh là nhỏ nhất.

Ứng dụng được xây dựng hoàn chỉnh với bộ khung giải thuật (Core Engine), bộ kịch bản thực nghiệm đa dạng (Simulations/Benchmarks) và giao diện trực quan dạng Form viết bằng **PySide6**.

---

## 📂 2. Cấu trúc thư mục dự án

Dự án áp dụng kiến trúc phân tầng (Layered Architecture) và triết lý **Skeleton Code** (bộ khung định sẵn giao diện chuẩn, type hints và docstrings chi tiết):

```text
AI_NHOM8/
├── core/                       # [TẦNG CỐT LÕI] Thuật toán và mô hình toán học
│   ├── __init__.py             # Export các class và hàm công khai
│   ├── graph.py                # Lớp Graph, Edge, ma trận liên thuộc, nạp/xuất JSON
│   ├── fitness.py              # Hàm evaluate(), Evaluation, kiểm tra ràng buộc & tính điểm
│   ├── paths.py                # enumerate_paths, PathEncoding (Mã hóa nghiệm theo đường đi)
│   ├── solver_base.py          # Lớp cha SolverBase, Result (chuẩn hóa API cho mọi thuật toán)
│   ├── dummy_solver.py         # RandomSolver mẫu chuẩn để kiểm thử và đối chiếu
│   ├── ga.py                   # [TV2] Cài đặt thuật toán GA (Khởi tạo, Chọn lọc, Lai ghép, Đột biến)
│   └── woa.py                  # [TV5] Cài đặt thuật toán WOA (Bao vây, Xoắn ốc, Tìm kiếm ngẫu nhiên)
├── data/scenarios/             # [TẦNG DỮ LIỆU] Chứa các kịch bản mạng thử nghiệm (JSON)
│   └── s1_small.json           # Kịch bản mạng mẫu 4 nút kèm đáp án tính tay
├── experiments/                # [TẦNG THỰC NGHIỆM] Kịch bản chạy thử nghiệm và so sánh
│   └── benchmark.py            # [TV3] Chạy thực nghiệm 20 lần/kịch bản, xuất bảng và vẽ biểu đồ hội tụ
├── gui/                        # [TẦNG GIAO DIỆN] Ứng dụng Desktop trực quan
│   └── app.py                  # [TV4] Giao diện Form PySide6 (chọn mạng, cấu hình, chạy & vẽ đồ thị luồng)
├── report/                     # Báo cáo học phần và phụ lục Turnitin
├── docs/                       # Tài liệu kỹ thuật dự án
│   ├── PLAN.md                 # Kế hoạch phân công công việc chi tiết
│   └── INTERFACE_SPEC.md       # Quy chuẩn giao diện Solver & hướng dẫn kỹ thuật
├── requirements.txt            # Danh sách thư viện phụ thuộc
├── main.py                     # Điểm khởi chạy nhanh ứng dụng
└── test_framework.py           # Bộ kiểm thử tự động khung chung
```

---

## 👥 3. Phân công thành viên & Lộ trình thực hiện

| Thành viên | Vai trò | Module phụ trách chính | Mốc hạn hoàn thành |
|---|---|---|---|
| **TV1 (Nhóm trưởng)** | Kiến trúc & Tích hợp | `graph.py`, `fitness.py`, `paths.py`, `solver_base.py`, `cut_proof`, merge code, ghép báo cáo | **23/11 (Xong khung chung)** · 08/12 (Merge) · 17/12 (Báo cáo cuối) |
| **TV2** | Thuật toán GA | `core/ga.py`: Triển khai đầy đủ các toán tử GA theo đường đi | 28/11 (Chạy được trên S1) · **01/12 (Bản cuối)** · 10/12 (Báo cáo GA) |
| **TV3** | Dữ liệu & Thực nghiệm | `data/scenarios/`, `experiments/benchmark.py`, chạy Turnitin | **27/11 (Bộ kịch bản)** · 03/12 (Khung benchmark) · 13/12 (Thực nghiệm xong) · 17/12 (Turnitin < 30%) |
| **TV4** | Giao diện người dùng | `gui/app.py`: Dựng form PySide6, vẽ đồ thị luồng, đường hội tụ & thanh tua lại | 02/12 (Form nạp kịch bản) · 05/12 (Nối thử GA/WOA) · **11/12 (GUI hoàn chỉnh)** · 15/12 (Báo cáo GUI) |
| **TV5** | Thuật toán WOA & Demo | `core/woa.py`, Slide thuyết trình, kịch bản demo & bảng vấn đáp | **29/11 (WOA bản cuối)** · 10/12 (Báo cáo WOA) · 17/12 (Slide & Demo) |

---

## ⚙️ 4. Hướng dẫn thiết lập môi trường (Setup)

> **Kho lưu trữ chính thức:** [https://github.com/anhnht-1709/Network-flow](https://github.com/anhnht-1709/Network-flow)  
> **Yêu cầu:** Máy tính đã cài đặt **Python 3.10+** (khuyến nghị Python 3.11 – 3.14).

### 4.1. Clone mã nguồn về máy
```bash
git clone https://github.com/anhnht-1709/Network-flow.git
cd Network-flow
```

### 4.2. Tạo môi trường ảo (Virtual Environment)

- **Trên Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

- **Trên Windows (Command Prompt):**
  ```cmd
  python -m venv .venv
  .venv\Scripts\activate.bat
  pip install -r requirements.txt
  ```

- **Trên macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

### 4.3. Khởi chạy chương trình và kiểm thử
Sau khi kích hoạt môi trường ảo, bạn có thể chạy:
```bash
# Mở giao diện ứng dụng Form PySide6 (mặc định)
python main.py

# Hoặc chạy trực tiếp file giao diện
python gui/app.py

# Chạy kiểm thử nhanh trên terminal (CLI) và bộ test khung chung
python main.py --cli
python test_framework.py
```
Nếu chạy `python test_framework.py` hiển thị `TẤT CẢ CÁC BÀI TEST ĐỀU ĐẠT THÀNH CÔNG 100%!`, môi trường và bộ khung cốt lõi đã hoạt động ổn định.

### 4.4. Hướng dẫn sử dụng giao diện Form PySide6 (ngắn gọn)
1. **Chọn dữ liệu mạng (`01 · DỮ LIỆU MẠNG LUỒNG`):** Chọn một kịch bản có sẵn trong `data/scenarios/` (`s1_small.json` – `s6_traffic.json`, `greedy_trap.json`, `infeasible.json`) hoặc bấm **Mở file JSON khác** để nạp đồ thị tự tạo. Tóm tắt số đỉnh, số cạnh, tuyến nguồn → đích, luồng yêu cầu và mốc tối ưu sẽ hiển thị ngay bên dưới.
2. **Cấu hình bài toán & thuật toán (`02 · Cấu hình bài toán & thuật toán`):**
   - **Dạng bài toán:** `max_flow` (tối đa hóa tổng luồng) hoặc `min_cost` (tối thiểu hóa tổng chi phí đạt `required_flow`).
   - **Chế độ chạy:** `So sánh song song (GA vs WOA)` (mặc định), `GA`, `WOA`, hoặc `RandomSearch (Dummy)`.
   - **Tham số:** `pop_size` (mặc định `30`), `max_iter` (mặc định `100`), `max_evals` (mặc định `3000`), `seed` (mặc định `42`).
3. **Chạy tối ưu:** Nhấn **Chạy tối ưu**. Các ô cấu hình sẽ tạm khóa trong lúc thuật toán chạy ở luồng nền và tự mở lại khi hoàn tất.
4. **Đọc kết quả & trực quan hóa:**
   - **Bảng so sánh kết quả (`03 · Bảng so sánh kết quả tối ưu`):** Hiển thị trạng thái (`Hợp lệ` / `Vô nghiệm`), tổng luồng, tổng chi phí, `Best Fitness`, số lượt đánh giá và thời gian chạy (giây).
   - **Tab `Đồ thị mạng luồng (Tua lại)`:** Trực quan hóa luồng trên từng cạnh theo quy ước màu (**đỏ đô**: cạnh bão hòa `flow = cap` / đỉnh đích; **xanh slate**: cạnh có luồng / đỉnh nguồn; **nét đứt be**: cạnh đóng `flow = 0`). Chọn thuật toán ở mục **Hiển thị**, sau đó dùng thanh kéo hoặc nút `←`, **Phát / Dừng**, `→` để tua qua các vòng có thay đổi nghiệm.
   - **Tab `Đường cong hội tụ`:** So sánh đồ thị `Best Fitness` theo trục **Số lượt gọi hàm đánh giá (Evaluations)**.
   - **Tab `Chi tiết luồng & Chứng minh vô nghiệm`:** Xem bảng lưu lượng chi tiết từng cạnh (hữu ích với mạng lớn `s3_large.json`) và thông tin lát cắt cực tiểu (`cut_proof`) khi chạy `min_cost` trên ca vô nghiệm (`infeasible.json`).
5. **Xử lý lỗi đầu vào:** Giao diện tự cảnh báo khi nạp file JSON sai định dạng, khi chạy `min_cost` trên kịch bản thiếu `required_flow`, và chặn nhập ngoài biên ở các ô tham số.
6. **Bản dự phòng offline cho buổi demo:** Bộ ảnh chụp sẵn các kịch bản tiêu biểu (`s1_small`, `s6_traffic`, `s3_large`, `infeasible`) được lưu tại [`docs/demo_backup/`](docs/demo_backup/README.md) để trình chiếu khi demo trực tiếp gặp sự cố.

---

## 5. Quy trình làm việc với Git & GitHub dành cho thành viên

> ⚠️ **NGUYÊN TẮC**  
> 1. **TUYỆT ĐỐI KHÔNG commit trực tiếp lên nhánh `main`**.  
> 2. Mỗi thành viên chỉ làm việc trên nhánh riêng của mình (`tv2`, `tv3`, `tv4`, `tv5`).  
> 3. Chỉ sửa đúng các hàm/file được phân công, không sửa file của thành viên khác.

### 5.1. Khi bắt đầu nhận việc (Làm lần đầu)
```bash
# 1. Chuyển về main và kéo code mới nhất
git switch main
git pull origin main

# 2. Tạo nhánh riêng của bạn (thay X bằng số thứ tự của bạn, vd: tv2, tv5)
git switch -c tvX
```

### 5.2. Trong quá trình viết code (Mỗi ngày)
Mỗi khi bắt đầu ngày làm việc mới hoặc trước khi code tiếp, hãy cập nhật nhánh của bạn với code mới nhất từ `main`:
```bash
git switch main
git pull origin main
git switch tvX
git merge main
```
*Kiểm tra lại xem bạn đang ở đúng nhánh chưa bằng lệnh: `git branch` (dấu `*` phải nằm ở nhánh `tvX`).*

### 5.3. Commit và Push code lên GitHub
Khi hoàn thành một phần việc hoặc cuối buổi code:
```bash
# 1. Kiểm tra những file bạn đã sửa
git status

# 2. Chỉ add đúng file bạn phụ trách (ví dụ TV2)
git add core/ga.py
git commit -m "TV2: Hoan thien khoi tao quan the va toan tu crossover"

# 3. Đẩy nhánh lên GitHub
git push -u origin tvX
```

### 5.4. Tạo Pull Request (PR) để nộp code
1. Truy cập vào kho lưu trữ GitHub của nhóm.
2. Bạn sẽ thấy thanh màu vàng thông báo nhánh `tvX` vừa được push -> Nhấn nút **"Compare & pull request"**.
3. Đảm bảo nhánh đích: `base: main` $\leftarrow$ `compare: tvX`.
4. Đặt tiêu đề rõ ràng: `TV2: Hoàn thành thuật toán GA`.
5. Nhấn **"Create pull request"**.
6. Báo nhóm trưởng (TV1) review và merge vào `main`.

---

## 6. Quy ước lập trình cho TV2 (GA) và TV5 (WOA)

Các thuật toán `core/ga.py` và `core/woa.py` đều kế thừa `SolverBase` và tuân thủ các quy tắc cốt lõi:
1. **Không gian nghiệm & Khởi tạo:** Nghiệm $x$ là vector lượng luồng trên các đường đi đơn có độ dài `self.dim`. Miền giá trị cá thể nằm trong `[self.lower, self.upper]`. Khởi tạo quần thể ban đầu bằng `self.generate_initial_population(pop_size)`.
2. **Kẹp biên nghiệm:** Sau khi lai ghép, đột biến hoặc bơi theo xoắn ốc, luôn kẹp nghiệm về biên:
   ```python
   candidate_x = self.encoding.clip(candidate_x)
   ```
3. **Đánh giá cá thể:** BẮT BUỘC chấm điểm qua phương thức chuẩn duy nhất:
   ```python
   ev, flows = self.evaluate_candidate(candidate_x)
   ```
   *(Hàm tự động decode $x \to flows$ với `topup=False`, chấm điểm và tăng bộ đếm đánh giá).*
4. **Mục tiêu tối ưu & Lưu lịch sử:** Ưu tiên nghiệm hợp lệ (`feasible=True`) trước, sau đó tối đa hóa `fitness` qua `self.is_better(ev, best_eval)`. Lưu `self.history_flows.append(best_flows.copy())` ở cuối mỗi vòng lặp.
5. **Dừng theo ngân sách:** Luôn kiểm tra điều kiện dừng:
   ```python
   if self.budget_exhausted(max_evals):
       break
   ```
6. **Code mẫu chi tiết:** Xem trực tiếp tại [`core/dummy_solver.py`](core/dummy_solver.py).

---

## 7. Lệnh cứu nguy khi thao tác Git

- **Lỡ sửa nhầm file ngoài phân công:**
  ```bash
  git restore path/to/file_sua_nham.py
  ```
- **Hủy toàn bộ thay đổi chưa commit để quay về trạng thái sạch:**
  ```bash
  git restore .
  ```
- **Xem lịch sử các commit gần nhất:**
  ```bash
  git log --oneline -n 5
  ```

---
*Mọi thắc mắc về API hoặc tích hợp, các thành viên liên hệ ngay với TV1 (Nhóm trưởng) để được hỗ trợ.*
