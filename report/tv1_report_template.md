# BẢN MẪU BÁO CÁO PHẦN THÀNH VIÊN 1 (NHÓM TRƯỞNG)
**Đề tài:** Ứng dụng thuật toán Di truyền (GA) và Tối ưu hóa Bầy Cá Voi (WOA) cho bài toán Luồng trong mạng (Network Flow)  
**Phụ trách:** Thành viên 1 — Chương 1 (Tổng quan), Chương 2.2 (Mã hóa nghiệm, Hàm thích nghi & Kiến trúc khung `SolverBase`), Chương 4 (Kết luận) & Phụ lục Phân công.

---

# CHƯƠNG 1. TỔNG QUAN VỀ BÀI TOÁN LUỒNG TRONG MẠNG (NETWORK FLOW)

## 1.1. Giới thiệu bài toán Network Flow và ứng dụng thực tế
Bài toán luồng trong mạng (*Network Flow Problem*) là một trong những bài toán tối ưu hóa tổ hợp kinh điển trong lý thuyết đồ thị và vận trù học. Mạng luồng mô hình hóa hệ thống gồm các nút (*nodes*) đóng vai trò đỉnh nguồn, đỉnh trung gian hoặc đỉnh đích, được kết nối với nhau bởi các cung có hướng (*directed edges*) mang giới hạn sức chứa (*capacity*) và chi phí vận chuyển đơn vị (*unit cost*).

Trong thực tế, bài toán Network Flow xuất hiện rộng rãi trong nhiều lĩnh vực:
- **Mạng giao thông vận tải và Logistics:** Điều phối luồng phương tiện hoặc hàng hóa từ kho trung tâm đến các điểm phân phối sao cho thông lượng đạt cực đại hoặc tổng chi phí vận chuyển là thấp nhất, đặc biệt khi xảy ra tắc nghẽn cục bộ.
- **Mạng viễn thông và truyền dữ liệu:** Định tuyến gói tin (*packet routing*) qua các bộ định tuyến (router) nhằm tránh nghẽn cổ chai băng thông và giảm thiểu độ trễ toàn mạng.
- **Hệ thống cấp thoát nước, lưới điện và chuỗi cung ứng:** Phân bổ tài nguyên qua mạng lưới đường ống/đường dây có giới hạn tải trọng vật lý.

Mục tiêu của đề tài là nghiên cứu, thiết kế kiến trúc phần mềm cài đặt từ đầu (*from scratch*) hai thuật toán tối ưu hóa meta-heuristic: **Thuật toán Di truyền (Genetic Algorithm - GA)** và **Thuật toán Tối ưu hóa Bầy Cá Voi (Whale Optimization Algorithm - WOA)** để giải quyết đồng thời hai biến thể quan trọng nhất của bài toán luồng là **Luồng cực đại (Max Flow)** và **Luồng chi phí cực tiểu (Min Cost Flow)**, từ đó thực nghiệm so sánh hiệu năng trên nhiều kịch bản mạng đặc trưng.

---

## 1.2. Phát biểu toán học bài toán Max Flow và Min Cost Flow

### 1.2.1. Mô hình mạng luồng và hệ ràng buộc cơ sở
Cho đồ thị có hướng $G = (V, E)$, trong đó:
- $V$ là tập hợp gồm $|V|$ đỉnh (nút), với đỉnh nguồn $s \in V$ (*source*) và đỉnh đích $t \in V$ (*sink*), $s \neq t$.
- $E$ là tập hợp gồm $|E|$ cạnh có hướng $e = (u, v) \in E$.
- Mỗi cạnh $e \in E$ được gán:
  - Sức chứa tối đa: $c_e \ge 0$ (`capacity`).
  - Chi phí vận chuyển trên một đơn vị luồng: $w_e \ge 0$ (`cost`).
- Vector nghiệm luồng trên các cạnh được ký hiệu là $f = [f_0, f_1, \dots, f_{|E|-1}]^T \in \mathbb{R}^{|E|}$.

Để biểu diễn gọn hệ phương trình bảo toàn luồng và vector hóa tính toán trong mã nguồn (`core/graph.py`), nhóm xây dựng **ma trận liên thuộc đỉnh - cạnh** (*Incidence Matrix*) $B \in \mathbb{R}^{|V| \times |E|}$ được định nghĩa như sau:

$$B_{v, e} = \begin{cases} -1 & \text{nếu } e = (v, u) \text{ (cạnh đi ra khỏi đỉnh } v\text{)} \\ +1 & \text{nếu } e = (u, v) \text{ (cạnh đi vào đỉnh } v\text{)} \\ 0 & \text{trong các trường hợp còn lại} \end{cases}$$

Khi đó, tích ma trận $B \cdot f$ cho vector lưu lượng tịnh (*net flow*) tại mọi đỉnh:

$$(B \cdot f)_v = \sum_{e \in \delta^-(v)} f_e - \sum_{e \in \delta^+(v)} f_e = \text{in\_flow}(v) - \text{out\_flow}(v)$$

Một luồng $f$ được gọi là **hợp lệ (khả thi - feasible)** nếu thỏa mãn hai ràng buộc cơ bản:
1. **Ràng buộc sức chứa (Capacity Constraint):**
   $$0 \le f_e \le c_e, \quad \forall e \in E$$
2. **Ràng buộc bảo toàn luồng (Flow Conservation Constraint):** Tại mọi nút trung gian $v \in V \setminus \{s, t\}$, tổng luồng đi vào bằng tổng luồng đi ra:
   $$(B \cdot f)_v = 0, \quad \forall v \in V \setminus \{s, t\}$$

Tổng lưu lượng thực tế đến đích $t$ là $F(f) = (B \cdot f)_t$.

### 1.2.2. Bài toán Luồng cực đại (Maximum Flow Problem - Max Flow)
Tìm vector luồng hợp lệ $f$ sao cho tổng lưu lượng đi vào nút đích $t$ đạt giá trị lớn nhất:

$$\max_{f} \quad F(f) = (B \cdot f)_t$$

thỏa mãn các ràng buộc sức chứa và bảo toàn luồng nêu trên.

Theo **Định lý Luồng cực đại - Lát cắt cực tiểu (Max-Flow Min-Cut Theorem)**, giá trị luồng cực đại từ $s$ đến $t$ luôn bằng đúng sức chứa của lát cắt $s\text{-}t$ nhỏ nhất $(S, V \setminus S)$ với $s \in S, t \notin S$:

$$\max_{f} F(f) = \min_{(S, V \setminus S)} C(S, V \setminus S) = \min_{(S, V \setminus S)} \sum_{e=(u,v) \in E: u \in S, v \notin S} c_e$$

### 1.2.3. Bài toán Luồng chi phí cực tiểu (Minimum Cost Flow Problem - Min Cost Flow)
Cho trước một mức lưu lượng yêu cầu $R > 0$ (`required_flow`). Bài toán yêu cầu tìm vector luồng hợp lệ $f$ vận chuyển đúng lưu lượng $R$ từ $s$ đến $t$ sao cho tổng chi phí trên toàn mạng là nhỏ nhất:

$$\min_{f} \quad Z(f) = \sum_{e \in E} w_e \cdot f_e = w^T f$$

thỏa mãn:
- $0 \le f_e \le c_e, \quad \forall e \in E$
- $(B \cdot f)_v = 0, \quad \forall v \in V \setminus \{s, t\}$
- $(B \cdot f)_t = R$

*Điều kiện tồn tại nghiệm:* Nếu $R$ vượt quá sức chứa của lát cắt $s\text{-}t$ cực tiểu ($R > \min C(S, V \setminus S)$), bài toán vô nghiệm. Trong hệ thống của nhóm, hàm `cut_proof()` tại `core/fitness.py` trực tiếp tìm lát cắt cực tiểu này để đưa ra bằng chứng toán học cho các kịch bản vô nghiệm.

### 1.2.4. Ví dụ minh họa tính tay trên kịch bản chuẩn `S1_small`
Xét mạng `S1_small` (`data/scenarios/s1_small.json`) gồm $|V| = 4$ đỉnh $\{s, a, b, t\}$, $|E| = 4$ cạnh và lượng luồng yêu cầu $R = 8.0$:

| Chỉ số cạnh $e$ | Cung $(u \to v)$ | Sức chứa $c_e$ (`capacity`) | Chi phí đơn vị $w_e$ (`cost`) |
|:---:|:---:|:---:|:---:|
| $e_0$ | $s \to a$ | $10.0$ | $2.0$ |
| $e_1$ | $s \to b$ | $5.0$ | $4.0$ |
| $e_2$ | $a \to t$ | $8.0$ | $1.0$ |
| $e_3$ | $b \to t$ | $7.0$ | $3.0$ |

Mạng có 2 đường đi đơn từ $s$ đến $t$:
- Đường đi $P_0 = (e_0, e_2)$ tức $s \to a \to t$: nút cổ chai $\text{upper}_0 = \min(10, 8) = 8.0$; chi phí đơn vị $w(P_0) = 2.0 + 1.0 = 3.0$.
- Đường đi $P_1 = (e_1, e_3)$ tức $s \to b \to t$: nút cổ chai $\text{upper}_1 = \min(5, 7) = 5.0$; chi phí đơn vị $w(P_1) = 4.0 + 3.0 = 7.0$.

**Tính tay đáp án tối ưu (`known_optimum`):**
1. **Dạng Max Flow:** Đẩy tối đa qua cả hai đường đi song song: $x_0 = 8.0$ qua $P_0$ và $x_1 = 5.0$ qua $P_1$. Vector luồng cạnh đạt $f^* = [8, 5, 8, 5]^T$, tổng luồng cực đại $F^* = 8 + 5 = 13.0$ (khớp với lát cắt cực tiểu gồm hai cạnh $\{a \to t, s \to b\}$ có tổng sức chứa $8 + 5 = 13.0$).
2. **Dạng Min Cost Flow (với $R = 8.0$):** Ưu tiên đẩy toàn bộ $8.0$ đơn vị luồng qua đường rẻ hơn $P_0$ ($w(P_0) = 3.0 < w(P_1) = 7.0$). Khi đó $x^* = [8.0, 0.0]^T$, vector luồng cạnh $f^* = [8, 0, 8, 0]^T$, tổng chi phí tối ưu $Z^* = 8 \times 2 + 0 \times 4 + 8 \times 1 + 0 \times 3 = 24.0$.

---

## 1.3. Một số hướng tiếp cận giải quyết bài toán
1. **Nhóm phương pháp giải chính xác (Exact Algorithms):**
   - Các thuật toán dựa trên đường tăng luồng như *Ford-Fulkerson*, *Edmonds-Karp* (dùng BFS tìm đường tăng ngắn nhất) hay *Dinic* cho Max Flow; và thuật toán *Successive Shortest Path (SSP)*, *Cycle Canceling*, hoặc *Quy hoạch tuyến tính (Linear Programming - Simplex)* cho Min Cost Flow.
   - *Đặc điểm:* Đảm bảo tìm được nghiệm tối ưu toàn cục trên các hàm mục tiêu tuyến tính chuẩn, nhưng cấu trúc cứng nhắc khi mở rộng sang các hàm mục tiêu phi tuyến, ràng buộc phụ phức tạp hoặc bài toán đa mục tiêu.
2. **Nhóm phương pháp Meta-heuristic (Tiến hóa & Trí tuệ bầy đàn):**
   - Tiêu biểu là **Thuật toán Di truyền (GA)** dựa trên cơ chế chọn lọc tự nhiên, lai ghép và đột biến; và **Thuật toán Tối ưu hóa Bầy Cá Voi (WOA)** mô phỏng hành vi săn mồi bằng lưới bong bóng xoắn ốc của cá voi lưng gù.
   - *Thách thức khi áp dụng cho Network Flow:* Các thuật toán meta-heuristic vốn hoạt động trên không gian liên tục không ràng buộc hoặc ràng buộc hộp đơn giản. Nếu biểu diễn cá thể trực tiếp bằng vector luồng trên các cạnh $f \in \mathbb{R}^{|E|}$, các phép lai ghép hay cập nhật vị trí ngẫu nhiên sẽ gần như luôn phá vỡ hệ phương trình đẳng thức bảo toàn luồng $(B \cdot f)_v = 0$. Đây chính là lý do nhóm đề xuất cơ chế **Mã hóa nghiệm theo đường đi (Path-based Encoding)** trình bày tại Chương 2.

---

# CHƯƠNG 2. GIẢI THUẬT DI TRUYỀN (GA) VÀ TỐI ƯU HÓA BẦY CÁ VOI (WOA) CHO BÀI TOÁN NETWORK FLOW

*(Mục 2.1 do Thành viên 2 và Thành viên 5 trình bày lý thuyết GA và WOA)*

## 2.2. Ứng dụng GA và WOA cho bài toán Network Flow

### 2.2.1. Phương pháp mã hóa nghiệm theo đường đi (Path-based Encoding - `core/paths.py`)

#### a) Lý do không mã hóa trực tiếp trên cạnh (Edge-based Encoding)
Nếu mã hóa mỗi cá thể là vector $f \in \mathbb{R}^{|E|}$ với $0 \le f_e \le c_e$, cá thể phải thỏa mãn $|V| - 2$ phương trình đẳng thức tuyến tính $(B \cdot f)_v = 0$ tại các nút trung gian. Trong không gian thực $\mathbb{R}^{|E|}$, tập nghiệm thỏa mãn hệ đẳng thức là một đa tạp con có độ đo Lebesgue bằng 0; do đó các cá thể sinh ngẫu nhiên, lai ghép số học (GA) hay di chuyển xoắn ốc (WOA) hầu như luôn rơi vào vùng không khả thi (`feasible = False`).

Để khắc phục triệt để, nhóm thiết kế bộ mã hóa theo đường đi `PathEncoding` trong module `core/paths.py`: mỗi cá thể được biểu diễn là **vector lượng luồng phân bổ trên các đường đi đơn** từ nguồn $s$ đến đích $t$. Vì một luồng đi trọn vẹn trên một đường đơn từ $s$ đến $t$ luôn có lượng đi vào bằng lượng đi ra tại mọi nút trung gian trên đường đó, nên tổng hợp của mọi luồng đường đi **tự động thỏa mãn tuyệt đối ràng buộc bảo toàn luồng ($100\%$)** mà không cần bước sửa nghiệm phức tạp.

#### b) Thuật toán thu thập đường đi đơn (`enumerate_paths`)
Hàm `enumerate_paths(graph, max_paths=200)` tìm tập đường đi đơn $\mathcal{P} = \{P_0, P_1, \dots, P_{P-1}\}$ ($P \le \text{max\_paths}$) theo hai pha:
1. **Pha 1 — BFS ngược từ đích $t$ (Cắt tỉa nút cụt):** Duyệt chiều rộng trên danh sách kề ngược `reverse_adj` (chỉ xét các cạnh có $c_e > 0$) để tính khoảng cách số cạnh ngắn nhất `dist_to_sink[v]` từ mọi đỉnh $v$ tới $t$. Nếu $s \notin \text{dist\_to\_sink}$, đồ thị không liên thông từ $s$ tới $t$.
2. **Pha 2 — DFS giới hạn độ sâu tăng dần (Iterative Deepening DFS):** Lặp theo độ dài đường đi $L$ từ $\text{min\_len} = \text{dist\_to\_sink}[s]$ đến $|V| - 1$. Tại mỗi mức $L$, duyệt DFS từ $s$ theo thứ tự chỉ số cạnh tăng dần. Nhờ điều kiện cắt nhánh sớm:
   $$\text{dist\_to\_sink}[v] > \text{remaining\_steps} - 1$$
   thuật toán loại bỏ hoàn toàn các nhánh cụt và ưu tiên thu thập các đường đi ngắn nhất trước, dừng ngay khi đủ `max_paths = 200` đường.

#### c) Không gian tìm kiếm của cá thể $x$
Một cá thể trong quần thể của GA và WOA là một vector số thực $P$ chiều (`self.dim = P`):

$$x = [x_0, x_1, \dots, x_{P-1}]^T \in \mathbb{R}^P$$

với miền giá trị hộp $[\text{lower}, \text{upper}]$:
- Cận dưới: $\text{lower}_p = 0, \quad \forall p \in \{0, \dots, P-1\}$.
- Cận trên (nút cổ chai của đường đi $P_p$):
  $$\text{upper}_p = \min_{e \in P_p} c_e$$
- Phép kẹp biên `encoding.clip(x)` đưa mọi thành phần của $x$ sau khi lai ghép/đột biến/bơi xoắn ốc về đúng đoạn $[\text{lower}_p, \text{upper}_p]$.

#### d) Cơ chế giải mã nghiệm `decode(x, required_flow, topup=False)`
Hàm `decode` chuyển vector đường đi $x \in \mathbb{R}^P$ thành vector luồng cạnh `flows` $\in \mathbb{R}^{|E|}$ qua quy trình 4 bước tất định:
1. **Khởi tạo:** Kẹp biên $x \leftarrow \text{clip}(x)$; khởi tạo mảng dung lượng dư trên cạnh `residual` $= c.copy()$ và vector luồng cạnh `flows` $= \mathbf{0}_{|E|}$.
2. **Phân bổ luồng tuần tự theo đường đi:** Duyệt $p = 0, 1, \dots, P-1$:
   - Tính dung lượng dư nút cổ chai hiện tại của đường $P_p$:
     $$b_p = \min_{e \in P_p} \text{residual}[e]$$
   - Lượng luồng thực tế cấp cho đường $P_p$:
     $$\Delta_p = \min(x_p, b_p)$$
   - Với mọi cạnh $e \in P_p$: cập nhật $\text{flows}[e] \leftarrow \text{flows}[e] + \Delta_p$ và $\text{residual}[e] \leftarrow \text{residual}[e] - \Delta_p$.
3. **Trường hợp `max_flow` (`required_flow = None`):** Trả về ngay vector `flows`.
4. **Trường hợp `min_cost` (`required_flow = R`):**
   - Tính tổng luồng thực tế tới đích: $F = (B \cdot \text{flows})_t$.
   - **Nếu dư luồng ($F > R$):** Co tỉ lệ đồng đều trên tất cả các cạnh bằng hệ số $\alpha = R / F$:
     $$\text{flows} \leftarrow \text{flows} \times \frac{R}{F}$$
     Vì phép nhân vô hướng bảo toàn tính tuyến tính, vector `flows` sau khi co vẫn bảo toàn luồng tuyệt đối tại các nút trung gian, không vượt sức chứa cạnh và đạt tổng luồng đúng bằng $R$.
   - **Nếu thiếu luồng ($F < R$) với `topup=False` (mặc định bắt buộc cho GA và WOA):** Giữ nguyên `flows` để hàm `evaluate()` phạt lượng thiếu hụt $\text{shortfall} = R - F$. Nhóm chủ đích tắt `topup` khi chạy GA và WOA để hai thuật toán phải tự tiến hóa tìm tổ hợp đường đi có chi phí thấp nhất thay vì dựa vào bước bù tham lam theo chi phí.

---

### 2.2.2. Thiết kế hàm thích nghi (Fitness Function) và xử lý ràng buộc (`core/fitness.py`)

#### a) Quy ước tối ưu hóa chung
Mọi bộ giải kế thừa `SolverBase` tuân thủ quy ước duy nhất: **luôn tối đa hóa (MAXIMIZE) giá trị `fitness`**.

#### b) Định lượng mức độ vi phạm và hệ số phạt tự động
Cho vector luồng cạnh $f = \text{flows} \in \mathbb{R}^{|E|}$:
- Vi phạm sức chứa cạnh:
  $$V_{\text{cap}}(f) = \sum_{e \in E} \max(0, -f_e) + \sum_{e \in E} \max(0, f_e - c_e)$$
- Vi phạm bảo toàn luồng tại các nút trung gian:
  $$V_{\text{cons}}(f) = \sum_{v \in V \setminus \{s, t\}} |(B \cdot f)_v|$$
- Tổng vi phạm cấu trúc mạng:
  $$V_{\text{total}}(f) = V_{\text{cap}}(f) + V_{\text{cons}}(f)$$

Để đảm bảo bất kỳ sự vi phạm ràng buộc hay thiếu hụt luồng nào cũng bị phạt nặng hơn mọi khoản tiết kiệm chi phí có thể có trên mạng, hệ số phạt $\lambda$ (`penalty`) được tự động tính theo tổng chi phí tối đa của toàn mạng:

$$\lambda = \max\left(1000.0, \; 10 \times \sum_{e \in E} c_e \cdot w_e\right)$$

#### c) Công thức hàm `fitness` cho hai chế độ
1. **Chế độ `max_flow`:**
   $$\text{fitness}_{\text{max\_flow}}(f) = F(f) - \lambda \cdot V_{\text{total}}(f)$$
   Điều kiện khả thi (`feasible`): $V_{\text{total}}(f) \le \varepsilon$ và $F(f) > \varepsilon$ (với ngưỡng dung sai $\varepsilon = 10^{-4}$).

2. **Chế độ `min_cost` (với luồng yêu cầu $R$):**
   Đặt độ lệch luồng so với yêu cầu là $\Delta_R(f) = \text{shortfall} + \text{excess} = \max(0, R - F(f)) + \max(0, F(f) - R) = |F(f) - R|$. Khi đó:
   $$\text{fitness}_{\text{min\_cost}}(f) = -\Big( Z(f) + \lambda \cdot \big(V_{\text{total}}(f) + |F(f) - R|\big) \Big)$$
   Điều kiện khả thi (`feasible`): $V_{\text{total}}(f) \le \varepsilon$ và $|F(f) - R| \le \varepsilon$. Khi nghiệm khả thi ($\Delta_R = 0, V_{\text{total}} = 0$), $\text{fitness} = -Z(f)$, do đó việc tối đa hóa `fitness` tương đương hoàn toàn với việc tối thiểu hóa tổng chi phí $Z(f)$.

#### d) Quy tắc chọn lọc Deb (`is_better`) và chứng minh vô nghiệm (`cut_proof`)
- **Hàm `is_better(candidate, current_best)`:** Áp dụng quy tắc ưu tiên tính khả thi của Deb:
  1. Nghiệm khả thi (`feasible = True`) luôn thắng nghiệm không khả thi (`feasible = False`).
  2. Nếu hai nghiệm có cùng trạng thái `feasible`, nghiệm nào có `fitness` lớn hơn sẽ thắng.
- **Hàm `cut_proof(graph, required_flow)`:** Xây dựng đồ thị dư (*residual network*) và tìm đường tăng luồng bằng BFS (thuật toán Edmonds-Karp) cho tới khi không còn đường đi từ $s$ đến $t$. Tập các đỉnh $S$ còn đi tới được từ $s$ trên mạng dư cuối cùng xác định lát cắt cực tiểu $(S, V \setminus S)$. Nếu $R > C(S, V \setminus S) + \varepsilon$, hàm trả về tập đỉnh $S$, danh sách các cạnh cắt `cut_edges`, sức chứa lát cắt `cut_capacity` và lượng thiếu hụt bất khả kháng `shortfall`, cung cấp minh chứng toán học rõ ràng vì sao GA và WOA đều trả về `feasible = False` ở kịch bản vô nghiệm.

---

### 2.2.3. Kiến trúc lớp cơ sở `SolverBase` đảm bảo so sánh công bằng (`core/solver_base.py`)

Để phép so sánh thực nghiệm giữa GA và WOA hoàn toàn khách quan và tái lập được (*reproducible*), cả hai thuật toán đều kế thừa từ lớp trừu tượng `SolverBase` với 5 cơ chế kiểm soát nghiêm ngặt:

```mermaid
classDiagram
    class Graph {
        +list~str~ nodes
        +list~Edge~ edges
        +str source
        +str sink
        +float required_flow
        +ndarray capacities
        +ndarray costs
        +ndarray incidence_matrix
        +validate()
        +from_json(path) Graph
    }
    class PathEncoding {
        +int num_paths
        +ndarray lower
        +ndarray upper
        +clip(x) ndarray
        +decode(x, required_flow, topup) ndarray
    }
    class Evaluation {
        +float fitness
        +float total_flow
        +float total_cost
        +float violation
        +bool feasible
        +float shortfall
        +float excess
    }
    class SolverBase {
        <<abstract>>
        +Graph graph
        +str mode
        +int seed
        +int dim
        +int eval_count
        +list~float~ history
        +list~ndarray~ history_flows
        +generate_initial_population(pop_size) ndarray
        +evaluate_candidate(x) tuple~Evaluation, ndarray~
        +is_better(candidate, current_best) bool
        +budget_exhausted(max_evals) bool
        +run(max_iter, max_evals)* Result
    }
    class GASolver {
        +run(max_iter, max_evals) Result
    }
    class WOASolver {
        +run(max_iter, max_evals) Result
    }
    SolverBase --> Graph : sử dụng
    SolverBase --> PathEncoding : mã hóa/giải mã
    SolverBase --> Evaluation : chấm điểm
    GASolver --|> SolverBase : kế thừa
    WOASolver --|> SolverBase : kế thừa
```

1. **Cùng không gian mã hóa đường đi:** Mọi solver nhận cùng `self.encoding = PathEncoding(graph)`, làm việc trên cùng số chiều `self.dim`, cận dưới `self.lower` và cận trên `self.upper`.
2. **Cùng quần thể khởi tạo theo `seed`:** Phương thức `generate_initial_population(pop_size)` tạo bộ sinh số ngẫu nhiên độc lập `np.random.default_rng(self.seed)` để sinh ma trận quần thể ban đầu kích thước $(\text{pop\_size}, P)$. Nhờ đó, với cùng một `seed` và cùng kích thước quần thể, GA và WOA xuất phát từ **cùng một tập cá thể ban đầu y hệt nhau**.
3. **Cổng đánh giá duy nhất có đếm ngân sách (`evaluate_candidate`):** Mọi cá thể $x$ trong GA và WOA bắt buộc phải chấm điểm qua `evaluate_candidate(x)`. Phương thức này giải mã $x \to \text{flows}$ với `topup=False`, gọi `_evaluate(flows)` và tự động tăng bộ đếm `self.eval_count += 1`.
4. **Dừng chính xác theo ngân sách đánh giá (`budget_exhausted`):** Vì một thế hệ của GA và một vòng lặp của WOA có thể tiêu tốn số lần gọi hàm đánh giá khác nhau, `SolverBase` cung cấp hàm `budget_exhausted(max_evals)` để hai thuật toán dừng ngay khi `self.eval_count >= max_evals`, đảm bảo so sánh công bằng trên cùng ngân sách tính toán.
5. **Lưu vết hội tụ và trạng thái luồng thống nhất (`Result`):** Sau mỗi vòng lặp, cả hai solver đều ghi nhận `self.history.append(best_eval.fitness)` (phục vụ vẽ biểu đồ hội tụ) và `self.history_flows.append(best_flows.copy())` (phục vụ thanh kéo tua lại từng vòng trên giao diện PySide6).

---

### 2.2.4. Phân tích độ phức tạp tính toán (Big-O) của khung cơ sở
- **Xây dựng cấu trúc đồ thị (`Graph._build_index_structures`):** Khởi tạo ma trận liên thuộc $B$ kích thước $|V| \times |E|$ tốn thời gian và bộ nhớ $\mathcal{O}(|V| \cdot |E|)$.
- **Thu thập đường đi đơn (`enumerate_paths`):** Pha BFS ngược tốn $\mathcal{O}(|V| + |E|)$. Pha DFS có cắt nhánh thu thập tối đa $P \le \text{max\_paths}$ đường đi đơn, mỗi đường có độ dài tối đa $|V| - 1$ cạnh, khởi tạo một lần duy nhất khi tạo solver.
- **Giải mã một cá thể (`PathEncoding.decode`):** Duyệt qua $P$ đường đi, mỗi đường tối đa $L_{\max} \le |V| - 1$ cạnh, tốn $\mathcal{O}(P \cdot L_{\max}) \le \mathcal{O}(P \cdot |V|)$. Ở chế độ `min_cost`, phép nhân ma trận liên thuộc $B \cdot \text{flows}$ tốn thêm $\mathcal{O}(|V| \cdot |E|)$.
- **Đánh giá một cá thể (`evaluate`):** Kiểm tra sức chứa cạnh tốn $\mathcal{O}(|E|)$, nhân ma trận liên thuộc $B \cdot \text{flows}$ tốn $\mathcal{O}(|V| \cdot |E|)$, tính tổng chi phí tốn $\mathcal{O}(|E|)$.
- **Tổng độ phức tạp cho một lần gọi `evaluate_candidate(x)`:**
  $$\mathcal{O}(P \cdot |V| + |V| \cdot |E|)$$
  Với ngân sách đánh giá tối đa $N_{\text{evals}}$ (`max_evals`), tổng chi phí thời gian của một lần chạy solver bị chặn trên bởi $\mathcal{O}\big(N_{\text{evals}} \cdot (P \cdot |V| + |V| \cdot |E|)\big)$.

---

### 2.2.5. Ví dụ tính tay 1 bước Giải mã (Decode) & Chấm điểm (Evaluate) trên `S1_small`
Xét mạng `S1_small` ($P = 2$ đường đi: $P_0 = (e_0, e_2)$ có $\text{upper}_0 = 8.0, w(P_0) = 3.0$; $P_1 = (e_1, e_3)$ có $\text{upper}_1 = 5.0, w(P_1) = 7.0$; hệ số phạt tự động $\lambda = \max(1000, 10 \times (10\cdot 2 + 5\cdot 4 + 8\cdot 1 + 7\cdot 3)) = \max(1000, 690) = 1000.0$).

Giả sử thuật toán (GA hoặc WOA) sinh ra một cá thể ứng viên:
$$x = [6.0, \; 4.0]^T \in [0, 8] \times [0, 5]$$

**Trường hợp 1: Chạy ở chế độ `max_flow` (`required_flow = None`)**
1. **Bước `decode(x)`:**
   - Đường $P_0 = (e_0, e_2)$: nút cổ chai dư $\min(10, 8) = 8.0 \implies \Delta_0 = \min(6.0, 8.0) = 6.0$. Cập nhật $f_{e_0} = 6.0, f_{e_2} = 6.0$.
   - Đường $P_1 = (e_1, e_3)$: nút cổ chai dư $\min(5, 7) = 5.0 \implies \Delta_1 = \min(4.0, 5.0) = 4.0$. Cập nhật $f_{e_1} = 4.0, f_{e_3} = 4.0$.
   - Thu được vector luồng cạnh: $\text{flows} = [6.0, \; 4.0, \; 6.0, \; 4.0]^T$.
2. **Bước `evaluate(flows, mode="max_flow")`:**
   - Vi phạm sức chứa $V_{\text{cap}} = 0$; vi phạm bảo toàn tại nút $a$ ($6 - 6 = 0$) và nút $b$ ($4 - 4 = 0$) $\implies V_{\text{total}} = 0$.
   - Tổng luồng vào đích $t$: $F = 6.0 + 4.0 = 10.0$.
   - Điểm thích nghi: $\text{fitness} = 10.0 - 1000.0 \times 0 = 10.0$, trạng thái `feasible = True`.

**Trường hợp 2: Chạy ở chế độ `min_cost` (`required_flow = 8.0`, `topup = False`)**
1. **Bước `decode(x, required_flow=8.0, topup=False)`:**
   - Sau bước phân bổ tuần tự, luồng tạm thời đạt $F_{\text{raw}} = 6.0 + 4.0 = 10.0 > R = 8.0$.
   - Vì $F_{\text{raw}} > R$, hàm `decode` co đều vector luồng theo tỉ lệ $\alpha = 8.0 / 10.0 = 0.8$:
     $$\text{flows} = 0.8 \times [6.0, \; 4.0, \; 6.0, \; 4.0]^T = [4.8, \; 3.2, \; 4.8, \; 3.2]^T$$
2. **Bước `evaluate(flows, mode="min_cost")`:**
   - Kiểm tra ràng buộc: $V_{\text{total}} = 0$; tổng luồng đến đích $F = 4.8 + 3.2 = 8.0 \implies \text{shortfall} = 0, \text{excess} = 0$.
   - Tổng chi phí:
     $$Z = 4.8 \times (2 + 1) + 3.2 \times (4 + 3) = 4.8 \times 3 + 3.2 \times 7 = 14.4 + 22.4 = 36.8$$
   - Điểm thích nghi: $\text{fitness} = -(36.8 + 1000.0 \times 0) = -36.8$, trạng thái `feasible = True`. (Khi tiến hóa tiếp tới $x^* = [8.0, 0.0]^T$, chi phí giảm về $Z^* = 24.0$ và $\text{fitness}$ tăng lên mức tối ưu $-24.0$).

---

# CHƯƠNG 4. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 4.1. Các kết quả đạt được
Qua quá trình nghiên cứu, thiết kế và triển khai thực nghiệm, đề tài của Nhóm 8 đã hoàn thành toàn diện các mục tiêu đề ra:
1. **Về mặt mô hình hóa và kiến trúc phần mềm:**
   - Xây dựng thành công bộ khung giải thuật chuẩn hóa (`Graph`, `PathEncoding`, `evaluate`, `SolverBase`) tách biệt rõ ràng giữa tầng mô hình toán học, tầng thuật toán tối ưu, tầng thực nghiệm và tầng giao diện hiển thị.
   - Đề xuất và cài đặt cơ chế **Mã hóa nghiệm theo đường đi (Path-based Encoding)** kết hợp thuật toán thu thập đường đi ngắn nhất bằng BFS ngược + DFS cắt nhánh. Cách tiếp cận này giúp cả GA và WOA tự động thỏa mãn $100\%$ ràng buộc bảo toàn luồng tại các nút trung gian và ràng buộc sức chứa cạnh.
   - Thiết lập cơ chế đối sánh công bằng giữa GA và WOA thông qua cùng hạt giống khởi tạo quần thể (`generate_initial_population`), cùng hàm chấm điểm (`evaluate_candidate` với `topup=False`), cùng ngân sách số lần đánh giá (`max_evals`) và công cụ chứng minh toán học cho trường hợp vô nghiệm (`cut_proof`).
2. **Về mặt cài đặt thuật toán và thực nghiệm:**
   - Cài đặt hoàn chỉnh từ đầu (*from scratch*) hai thuật toán **GA** (chọn lọc Tournament, lai ghép số học mở rộng BLX-$\alpha$, đột biến kết hợp Gaussian/đều, Elitism) và **WOA** (bao vây con mồi, tấn công lưới bong bóng xoắn ốc, tìm kiếm ngẫu nhiên) giải được cả hai bài toán **Max Flow** và **Min Cost Flow**.
   - Đánh giá thực nghiệm khách quan qua 8 kịch bản mạng đa dạng (S1–S6, ca bẫy tham lam và ca vô nghiệm) với 20 lần chạy độc lập mỗi kịch bản (`pop_size = 30`, `max_evals = 3000`). Kết quả cho thấy **WOA** hội tụ ban đầu nhanh hơn ở các mạng nhỏ và vừa (tốn ít lượt đánh giá chạm ngưỡng $1\%$ hơn ở `s1_small`, `greedy_trap`, `s5`, `s6`) và thời gian chạy mỗi lượt nhanh hơn GA khoảng $30\%\text{–}40\%$; trong khi **GA** đạt độ ổn định và chất lượng nghiệm vượt trội trên mạng lớn nhiều chiều (`s3_large` với 46 nút, 71 cạnh: GA thắng ghép cặp 15–0–5 ở *Max Flow* với trung bình $10.50 \pm 0.00$ và thắng 19–1–0 ở *Min Cost Flow* với $34.31 \pm 1.11$ so với $38.00 \pm 1.72$ của WOA), đồng thời đạt $100\%$ trong ngưỡng $1\%$ tối ưu trên `s5` và `s6` ở chế độ *Min Cost Flow*. Riêng ca vô nghiệm `infeasible` (*Min Cost Flow*), cả hai thuật toán đều trả về $0\%$ khả thi, khớp với chứng minh lát cắt cực tiểu `cut_proof` ($R = 10.0 > C_{\min} = 7.0$).
3. **Về mặt trực quan hóa:**
   - Xây dựng hoàn chỉnh ứng dụng giao diện Form trực quan bằng **PySide6**, hỗ trợ chạy song song hai thuật toán, trực quan hóa mạng luồng (tô màu cạnh bão hòa, nét đứt cạnh đóng), vẽ đồ thị đường hội tụ và cho phép kéo thanh trượt tua lại trạng thái luồng qua từng vòng lặp.

## 4.2. Những hạn chế của đề tài
Bên cạnh các kết quả đạt được, hệ thống hiện tại vẫn còn một số hạn chế nhất định:
1. **Giới hạn số lượng đường đi đơn trên đồ thị kích thước lớn và dày:** Khi đồ thị có số đỉnh và mật độ cạnh rất lớn, số lượng đường đi đơn từ nguồn đến đích có thể tăng theo hàm mũ. Việc giới hạn `max_paths = 200` đường đi ngắn nhất giúp kiểm soát số chiều không gian tìm kiếm `self.dim`, nhưng trên các mạng cực lớn có thể bỏ sót một số đường đi vòng dài có chi phí rẻ.
2. **Đặc thù phân bổ tuần tự trong hàm `decode`:** Khi nhiều đường đi cùng chia sẻ một cạnh nút cổ chai, hàm `decode` hiện tại duyệt và cấp phát dung lượng dư theo thứ tự chỉ số đường đi tăng dần $0, 1, \dots, P-1$ (ưu tiên các đường đi ít cạnh hơn trước). Điều này tạo ra sự phụ thuộc nhất định vào thứ tự sắp xếp đường đi khi các đường cạnh tranh dung lượng trên cùng một cạnh.
3. **Bản chất xấp xỉ của Meta-heuristic:** Khác với các thuật toán quy hoạch tuyến tính hay luồng chính xác (như Edmonds-Karp, SSP), GA và WOA là các thuật toán tìm kiếm ngẫu nhiên nên trên không gian nhiều chiều (như mạng lớn S3 ở chế độ Min Cost Flow), nghiệm tìm được là nghiệm xấp xỉ gần tối ưu trong ngân sách đánh giá hữu hạn.

## 4.3. Hướng phát triển trong tương lai
Từ những hạn chế trên, đề tài có thể được mở rộng theo các hướng nghiên cứu tiếp theo:
1. **Cơ chế sinh đường đi động (Dynamic Column/Path Generation):** Thay vì cố định `max_paths` đường đi từ đầu, kết hợp thuật toán tìm đường ngắn nhất theo trọng số dư (như Dijkstra/Bellman-Ford trên mạng dư) để bổ sung động các đường đi tiềm năng vào không gian mã hóa trong quá trình tiến hóa.
2. **Lai hóa thuật toán (Hybrid GA-WOA & Memetic Algorithm):** Kết hợp khả năng duy trì đa dạng quần thể toàn cục của GA với tốc độ khai thác cục bộ xoắn ốc của WOA, hoặc tích hợp thêm toán tử tìm kiếm cục bộ (*Local Search*) để tinh chỉnh nhanh các cá thể ưu tú.
3. **Mở rộng sang bài toán luồng phi tuyến và đa mục tiêu (Multi-objective & Non-linear Network Flow):** Phát huy thế mạnh thực sự của GA (như NSGA-II) và WOA khi hàm chi phí trên cạnh là hàm bậc hai/phi tuyến theo lưu lượng (mô hình độ trễ mạng thực tế) hoặc tối ưu đồng thời hai mục tiêu đối nghịch: cực đại hóa luồng và cực tiểu hóa chi phí trên biên Pareto.

---

# TÀI LIỆU THAM KHẢO (GỢI Ý CHO PHẦN CỦA TV1)

[1] R. K. Ahuja, T. L. Magnanti, and J. B. Orlin, *Network Flows: Theory, Algorithms, and Applications*. Upper Saddle River, NJ, USA: Prentice Hall, 1993.  
[2] T. H. Cormen, C. E. Leiserson, R. L. Rivest, and C. Stein, *Introduction to Algorithms*, 3rd ed. Cambridge, MA, USA: MIT Press, 2009 (Chapter 26: Maximum Flow).  
[3] S. Mirjalili and A. Lewis, "The Whale Optimization Algorithm," *Advances in Engineering Software*, vol. 95, pp. 51–67, May 2016, doi: 10.1016/j.advengsoft.2016.01.008.  
[4] J. H. Holland, *Adaptation in Natural and Artificial Systems*. Ann Arbor, MI, USA: University of Michigan Press, 1975.  
[5] K. Deb, "An efficient constraint handling method for genetic algorithms," *Computer Methods in Applied Mechanics and Engineering*, vol. 186, no. 2–4, pp. 311–338, Jun. 2000.  

---

# PHỤ LỤC: PHÂN CÔNG NHIỆM VỤ CÁC THÀNH VIÊN TRONG NHÓM

| Thành viên | Vai trò | Hạng mục mã nguồn phụ trách | Hạng mục báo cáo & thuyết trình | Mức độ hoàn thành |
|:---:|:---|:---|:---|:---:|
| **Thành viên 1**<br>*(Nhóm trưởng)* | Kiến trúc hệ thống, mô hình hóa & tích hợp | `core/graph.py`, `core/paths.py`, `core/fitness.py`, `core/solver_base.py`, `core/dummy_solver.py`, `test_framework.py`; quản lý Git/merge code | Chương 1 (Tổng quan), Chương 2.2 (Mã hóa đường đi, hàm Fitness, `SolverBase`), Chương 4 (Kết luận), ghép & chuẩn hóa toàn bộ báo cáo | 100% |
| **Thành viên 2** | Nghiên cứu & phát triển thuật toán GA | `core/ga.py`: Khởi tạo quần thể, chọn lọc Tournament, lai ghép số học mở rộng (BLX-$\alpha$), đột biến kết hợp Gaussian/đều, Elitism, thống kê toán tử | Chương 2.1 & 2.2 (Cơ sở lý thuyết và chi tiết cài đặt thuật toán GA) | 100% |
| **Thành viên 3** | Xây dựng dữ liệu & Thực nghiệm | `data/scenarios/` (S1–S6, ca vô nghiệm, ca bẫy tham lam), `experiments/benchmark.py`, xuất bảng & biểu đồ so sánh | Chương 3.1 (Mô tả kịch bản), Chương 3.2 (Phân tích kết quả thực nghiệm GA vs WOA), kiểm tra Turnitin (< 30%) | 100% |
| **Thành viên 4** | Phát triển giao diện người dùng (GUI) | `gui/app.py`: Form PySide6, chạy song song GA & WOA, vẽ mạng luồng, biểu đồ hội tụ, thanh kéo tua lại lịch sử luồng | Chương 3.1 (Giới thiệu công cụ Form PySide6) & Phụ lục Hướng dẫn sử dụng phần mềm | 100% |
| **Thành viên 5** | Nghiên cứu thuật toán WOA & Thuyết trình | `core/woa.py`: Cơ chế bao vây con mồi, xoắn ốc bong bóng, tìm kiếm ngẫu nhiên, thống kê 3 nhánh cập nhật | Chương 2.1 & 2.2 (Cơ sở lý thuyết và cài đặt WOA), thiết kế Slide thuyết trình, kịch bản Demo & bộ câu hỏi vấn đáp | 100% |
