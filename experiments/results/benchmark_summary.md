# KẾT QUẢ THỰC NGHIỆM SO SÁNH GA vs WOA

- **Số lần chạy mỗi kịch bản:** 20 seeds (`0..19`)
- **Kích thước quần thể chung (`pop_size`):** 30
- **Ngân sách đánh giá tối đa (`max_evals`):** 3000
- **Số vòng lặp tối đa (`max_iter`):** 150
- **Tổng thời gian thực nghiệm:** 118.08 giây

## Bảng kết quả chế độ `max_flow` — Max Flow (Tổng luồng — lớn hơn tốt hơn)

| Kịch bản | |V| / |E| | Optimum | Thuật toán | Best | Mean ± Std | Feasible (%) | Trong 1% (%) | Evals chạm 1% | Thời gian (s) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `greedy_trap` | 4/5 | 200.00 | **GA** | 200.00 | 200.00 ± 0.00 | 100.0% | 100.0 | 152 | 0.103 |
| `greedy_trap` | 4/5 | 200.00 | **WOA** | 200.00 | 200.00 ± 0.00 | 100.0% | 100.0 | 60 | 0.066 |
| `infeasible` | 4/4 | 7.00 | **GA** | 7.00 | 7.00 ± 0.00 | 100.0% | 100.0 | 117 | 0.101 |
| `infeasible` | 4/4 | 7.00 | **WOA** | 7.00 | 7.00 ± 0.00 | 100.0% | 100.0 | 58 | 0.064 |
| `s1_small` | 4/4 | 13.00 | **GA** | 13.00 | 13.00 ± 0.00 | 100.0% | 100.0 | 114 | 0.101 |
| `s1_small` | 4/4 | 13.00 | **WOA** | 13.00 | 13.00 ± 0.00 | 100.0% | 100.0 | 58 | 0.063 |
| `s2_medium` | 16/25 | 12.00 | **GA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 30 | 0.173 |
| `s2_medium` | 16/25 | 12.00 | **WOA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 30 | 0.139 |
| `s3_large` | 46/71 | 10.50 | **GA** | 10.50 | 10.50 ± 0.00 | 100.0% | 100.0 | 674 | 0.275 |
| `s3_large` | 46/71 | 10.50 | **WOA** | 10.50 | 10.35 ± 0.12 | 100.0% | 45.0 | 447 | 0.216 |
| `s4_bottleneck` | 8/12 | 6.00 | **GA** | 6.00 | 6.00 ± 0.00 | 100.0% | 100.0 | 30 | 0.111 |
| `s4_bottleneck` | 8/12 | 6.00 | **WOA** | 6.00 | 6.00 ± 0.00 | 100.0% | 100.0 | 30 | 0.075 |
| `s5_multi_source_destination` | 10/15 | 13.00 | **GA** | 13.00 | 13.00 ± 0.00 | 100.0% | 100.0 | 30 | 0.135 |
| `s5_multi_source_destination` | 10/15 | 13.00 | **WOA** | 13.00 | 13.00 ± 0.00 | 100.0% | 100.0 | 30 | 0.094 |
| `s6_traffic` | 10/18 | 14.00 | **GA** | 14.00 | 14.00 ± 0.00 | 100.0% | 100.0 | 30 | 0.139 |
| `s6_traffic` | 10/18 | 14.00 | **WOA** | 14.00 | 14.00 ± 0.00 | 100.0% | 100.0 | 30 | 0.098 |

## Bảng kết quả chế độ `min_cost` — Min Cost Flow (Tổng chi phí — nhỏ hơn tốt hơn)

| Kịch bản | |V| / |E| | Optimum | Thuật toán | Best | Mean ± Std | Feasible (%) | Trong 1% (%) | Evals chạm 1% | Thời gian (s) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `greedy_trap` | 4/5 | 300.00 | **GA** | 300.00 | 300.00 ± 0.00 | 100.0% | 100.0 | 40 | 0.109 |
| `greedy_trap` | 4/5 | 300.00 | **WOA** | 300.00 | 300.00 ± 0.00 | 100.0% | 100.0 | 40 | 0.070 |
| `infeasible` | 4/4 | N/A | **GA** | N/A | N/A | 0.0% | N/A | N/A | 0.105 |
| `infeasible` | 4/4 | N/A | **WOA** | N/A | N/A | 0.0% | N/A | N/A | 0.066 |
| `s1_small` | 4/4 | 24.00 | **GA** | 24.00 | 24.00 ± 0.00 | 100.0% | 100.0 | 197 | 0.107 |
| `s1_small` | 4/4 | 24.00 | **WOA** | 24.00 | 24.00 ± 0.00 | 100.0% | 100.0 | 186 | 0.065 |
| `s2_medium` | 16/25 | 114.00 | **GA** | 114.00 | 114.25 ± 0.43 | 100.0% | 100.0 | 30 | 0.181 |
| `s2_medium` | 16/25 | 114.00 | **WOA** | 114.00 | 114.18 ± 0.33 | 100.0% | 100.0 | 30 | 0.136 |
| `s3_large` | 46/71 | 32.75 | **GA** | 33.13 | 34.31 ± 1.11 | 100.0% | 0.0 | N/A | 0.287 |
| `s3_large` | 46/71 | 32.75 | **WOA** | 34.50 | 38.00 ± 1.72 | 100.0% | 0.0 | N/A | 0.184 |
| `s4_bottleneck` | 8/12 | 30.00 | **GA** | 30.00 | 30.00 ± 0.00 | 100.0% | 100.0 | 134 | 0.112 |
| `s4_bottleneck` | 8/12 | 30.00 | **WOA** | 30.00 | 30.00 ± 0.00 | 100.0% | 100.0 | 114 | 0.073 |
| `s5_multi_source_destination` | 10/15 | 33.00 | **GA** | 33.00 | 33.02 ± 0.05 | 100.0% | 100.0 | 629 | 0.130 |
| `s5_multi_source_destination` | 10/15 | 33.00 | **WOA** | 33.00 | 33.65 ± 1.11 | 100.0% | 80.0 | 232 | 0.090 |
| `s6_traffic` | 10/18 | 84.00 | **GA** | 84.00 | 84.00 ± 0.00 | 100.0% | 100.0 | 499 | 0.130 |
| `s6_traffic` | 10/18 | 84.00 | **WOA** | 84.00 | 84.90 ± 1.69 | 100.0% | 75.0 | 164 | 0.088 |

## So sánh ghép cặp theo từng Seed (GA vs WOA)

| Kịch bản | Chế độ | GA thắng | WOA thắng | Hòa |
|---|:---:|:---:|:---:|:---:|
| `greedy_trap` | `max_flow` | 0 | 0 | 20 |
| `greedy_trap` | `min_cost` | 0 | 0 | 20 |
| `infeasible` | `max_flow` | 0 | 0 | 20 |
| `infeasible` | `min_cost` | 0 | 0 | 20 |
| `s1_small` | `max_flow` | 0 | 0 | 20 |
| `s1_small` | `min_cost` | 0 | 0 | 20 |
| `s2_medium` | `max_flow` | 0 | 0 | 20 |
| `s2_medium` | `min_cost` | 6 | 4 | 10 |
| `s3_large` | `max_flow` | 15 | 0 | 5 |
| `s3_large` | `min_cost` | 19 | 1 | 0 |
| `s4_bottleneck` | `max_flow` | 0 | 0 | 20 |
| `s4_bottleneck` | `min_cost` | 0 | 0 | 20 |
| `s5_multi_source_destination` | `max_flow` | 0 | 0 | 20 |
| `s5_multi_source_destination` | `min_cost` | 12 | 1 | 7 |
| `s6_traffic` | `max_flow` | 0 | 0 | 20 |
| `s6_traffic` | `min_cost` | 5 | 0 | 15 |

## Kiểm chứng kịch bản vô nghiệm (`cut_proof`)

- **`infeasible`**: `required_flow = 10.0` > `cut_capacity = 7.0` (thiếu hụt bất khả kháng `3.0`). Các cạnh lát cắt cực tiểu: `s->a, s->b`.

## Khảo sát ảnh hưởng của tham số chính

| Kịch bản | Chế độ | Tham số | Giá trị | Thuật toán | Best | Mean ± Std | Feasible (%) | Trong 1% (%) | Thời gian (s) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `s2_medium` | `max_flow` | `pop_size` | 15 | **GA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.115 |
| `s2_medium` | `max_flow` | `pop_size` | 30 | **GA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.171 |
| `s2_medium` | `max_flow` | `pop_size` | 50 | **GA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.173 |
| `s2_medium` | `max_flow` | `pop_size` | 15 | **WOA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.104 |
| `s2_medium` | `max_flow` | `pop_size` | 30 | **WOA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.138 |
| `s2_medium` | `max_flow` | `pop_size` | 50 | **WOA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.138 |
| `s2_medium` | `max_flow` | `mutation_rate` | 0.05 | **GA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.173 |
| `s2_medium` | `max_flow` | `mutation_rate` | 0.10 | **GA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.177 |
| `s2_medium` | `max_flow` | `mutation_rate` | 0.25 | **GA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.181 |
| `s2_medium` | `max_flow` | `mutation_rate` | 0.50 | **GA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.181 |
| `s2_medium` | `max_flow` | `spiral_b` | 0.5 | **WOA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.137 |
| `s2_medium` | `max_flow` | `spiral_b` | 1.0 | **WOA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.137 |
| `s2_medium` | `max_flow` | `spiral_b` | 2.0 | **WOA** | 12.00 | 12.00 ± 0.00 | 100.0% | 100.0 | 0.136 |
| `s2_medium` | `min_cost` | `pop_size` | 15 | **GA** | 114.00 | 114.40 ± 0.49 | 100.0% | 100.0 | 0.115 |
| `s2_medium` | `min_cost` | `pop_size` | 30 | **GA** | 114.00 | 114.40 ± 0.49 | 100.0% | 100.0 | 0.177 |
| `s2_medium` | `min_cost` | `pop_size` | 50 | **GA** | 114.00 | 114.10 ± 0.30 | 100.0% | 100.0 | 0.176 |
| `s2_medium` | `min_cost` | `pop_size` | 15 | **WOA** | 114.00 | 114.39 ± 0.44 | 100.0% | 100.0 | 0.096 |
| `s2_medium` | `min_cost` | `pop_size` | 30 | **WOA** | 114.00 | 114.31 ± 0.39 | 100.0% | 100.0 | 0.124 |
| `s2_medium` | `min_cost` | `pop_size` | 50 | **WOA** | 114.00 | 114.20 ± 0.40 | 100.0% | 100.0 | 0.121 |
| `s2_medium` | `min_cost` | `mutation_rate` | 0.05 | **GA** | 114.00 | 114.30 ± 0.46 | 100.0% | 100.0 | 0.177 |
| `s2_medium` | `min_cost` | `mutation_rate` | 0.10 | **GA** | 114.00 | 114.10 ± 0.30 | 100.0% | 100.0 | 0.179 |
| `s2_medium` | `min_cost` | `mutation_rate` | 0.25 | **GA** | 114.00 | 114.10 ± 0.30 | 100.0% | 100.0 | 0.183 |
| `s2_medium` | `min_cost` | `mutation_rate` | 0.50 | **GA** | 114.00 | 114.00 ± 0.00 | 100.0% | 100.0 | 0.198 |
| `s2_medium` | `min_cost` | `spiral_b` | 0.5 | **WOA** | 114.00 | 114.33 ± 0.45 | 100.0% | 100.0 | 0.120 |
| `s2_medium` | `min_cost` | `spiral_b` | 1.0 | **WOA** | 114.00 | 114.31 ± 0.39 | 100.0% | 100.0 | 0.125 |
| `s2_medium` | `min_cost` | `spiral_b` | 2.0 | **WOA** | 114.00 | 114.30 ± 0.43 | 100.0% | 100.0 | 0.126 |
