"""
experiments/benchmark.py
Script chạy thực nghiệm, thống kê số liệu và xuất bảng biểu so sánh GA vs WOA.
Phụ trách: Thành viên 3 (TV3)

Quy tắc thực nghiệm:
  1. Mỗi kịch bản chạy cả hai thuật toán (GA và WOA) ở cả hai chế độ (max_flow và min_cost).
  2. Mỗi cấu hình chạy ít nhất 20 lần độc lập (cùng danh sách seed cho GA và WOA).
  3. Cùng kích thước quần thể (pop_size) và cùng ngân sách đánh giá (max_evals) để so sánh công bằng.
  4. Thu thập đầy đủ chỉ số: Best, Mean, Std, Tỷ lệ Feasible, Tỷ lệ đạt trong 1% tối ưu,
     Số lần đánh giá chạm ngưỡng 1% lần đầu, Tỉ số Thắng/Thua/Hòa ghép cặp theo seed,
     Thời gian chạy, Số vòng lặp và Số lượt đánh giá.
  5. Khảo sát ảnh hưởng của tham số chính (pop_size, mutation_rate của GA, hệ số b của WOA).
  6. Xuất kết quả dạng CSV, Markdown và vẽ biểu đồ đường hội tụ (trục hoành theo history_evals).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Bảo đảm import được package core khi chạy trực tiếp: python experiments/benchmark.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.fitness import cut_proof
from core.ga import GASolver
from core.graph import Graph
from core.solver_base import DEFAULT_POP_SIZE, Result
from core.woa import WOASolver


ALGORITHMS: dict[str, type] = {
    "GA": GASolver,
    "WOA": WOASolver,
}

MODES: tuple[str, str] = ("max_flow", "min_cost")

# Ngưỡng so sánh hòa khi ghép cặp theo seed và dung sai ngưỡng 1% tối ưu
TIE_TOL = 1e-4
OPT_TOL = 1e-6


def load_scenarios(scenarios_dir: str | Path = "data/scenarios") -> list[tuple[str, Path, Graph]]:
    """Nạp toàn bộ kịch bản JSON hợp lệ trong thư mục kịch bản theo thứ tự tên file."""
    base_dir = Path(scenarios_dir)
    if not base_dir.is_absolute():
        base_dir = PROJECT_ROOT / base_dir
    if not base_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục kịch bản: {base_dir}")

    scenarios: list[tuple[str, Path, Graph]] = []
    for json_path in sorted(base_dir.glob("*.json")):
        graph = Graph.from_json(json_path)
        scenarios.append((json_path.stem, json_path, graph))
    if not scenarios:
        raise ValueError(f"Không có file kịch bản .json nào trong {base_dir}")
    return scenarios


def get_known_optimum(graph: Graph, mode: str) -> float | None:
    """Lấy giá trị đáp án tối ưu (known_optimum) của đồ thị theo chế độ bài toán."""
    if not graph.known_optimum:
        return None
    val = graph.known_optimum.get(mode)
    return float(val) if val is not None else None


def get_objective_value(result: Result) -> float:
    """Trả về giá trị mục tiêu chính: total_flow (max_flow) hoặc total_cost (min_cost)."""
    if result.mode == "max_flow":
        return float(result.best_eval.total_flow)
    return float(result.best_eval.total_cost)


def is_within_1pct(result: Result, optimum: float | None) -> bool | None:
    """Kiểm tra nghiệm có khả thi và nằm trong ngưỡng 1% so với đáp án tối ưu hay không."""
    if optimum is None:
        return None
    if not result.best_eval.feasible:
        return False
    val = get_objective_value(result)
    if result.mode == "max_flow":
        return val >= optimum * 0.99 - OPT_TOL
    return val <= optimum * 1.01 + OPT_TOL


def evals_to_within_1pct(result: Result, optimum: float | None) -> int | None:
    """
    Tính số lượt đánh giá đầu tiên mà thuật toán chạm ngưỡng 1% tối ưu.
    Dựa trên cặp (history, history_evals) lưu sau mỗi vòng lặp.
    """
    if optimum is None or not result.history or not result.history_evals:
        return None

    # Với max_flow: nghiệm khả thi có fitness == total_flow -> cần fitness >= 0.99 * opt
    # Với min_cost: nghiệm khả thi có fitness == -total_cost -> cần fitness >= -1.01 * opt
    # (Nghiệm không khả thi luôn bị trừ penalty >= 1000 nên fitness thấp hơn ngưỡng rất nhiều)
    if result.mode == "max_flow":
        threshold = optimum * 0.99 - OPT_TOL
    else:
        threshold = -(optimum * 1.01) - OPT_TOL

    for fit, ev_cnt in zip(result.history, result.history_evals):
        if fit >= threshold:
            return int(ev_cnt)
    return None


def compare_paired_results(ga_res: Result, woa_res: Result, tol: float = TIE_TOL) -> str:
    """
    So sánh cặp kết quả GA và WOA trên cùng một seed theo quy tắc Deb:
      - Nghiệm feasible thắng nghiệm không feasible.
      - Nếu cùng feasible: so mục tiêu (max_flow: lớn hơn thắng; min_cost: nhỏ hơn thắng).
      - Nếu cùng không feasible: so fitness lớn hơn thắng.
    Trả về 'GA', 'WOA' hoặc 'Tie'.
    """
    ga_feas = ga_res.best_eval.feasible
    woa_feas = woa_res.best_eval.feasible

    if ga_feas and not woa_feas:
        return "GA"
    if woa_feas and not ga_feas:
        return "WOA"

    if ga_feas and woa_feas:
        ga_val = get_objective_value(ga_res)
        woa_val = get_objective_value(woa_res)
        if abs(ga_val - woa_val) <= tol:
            return "Tie"
        if ga_res.mode == "max_flow":
            return "GA" if ga_val > woa_val else "WOA"
        return "GA" if ga_val < woa_val else "WOA"

    # Cả hai đều không khả thi -> so sánh fitness
    ga_fit = ga_res.best_eval.fitness
    woa_fit = woa_res.best_eval.fitness
    if abs(ga_fit - woa_fit) <= tol:
        return "Tie"
    return "GA" if ga_fit > woa_fit else "WOA"


def interpolate_step_curve(
    evals: list[int],
    values: list[float],
    grid: np.ndarray
) -> np.ndarray:
    """
    Nội suy bậc thang (previous-value hold) chuỗi (evals, values) lên lưới trục hoành chung.
    Giữ nguyên tính chất best-so-far của đường hội tụ theo số lượt đánh giá.
    """
    if not evals or not values:
        return np.full(len(grid), np.nan, dtype=np.float64)
    ev_arr = np.asarray(evals, dtype=np.float64)
    val_arr = np.asarray(values, dtype=np.float64)
    idx = np.searchsorted(ev_arr, grid, side="right") - 1
    idx = np.clip(idx, 0, len(val_arr) - 1)
    return val_arr[idx]


def aggregate_convergence_curves(
    results: list[Result],
    max_evals: int,
    num_points: int = 120
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tổng hợp đường hội tụ trung bình và độ lệch chuẩn của nhiều lần chạy (nhiều seed)
    trên cùng lưới số lượt đánh giá [eval_start, max_evals].
    """
    if not results:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    min_start = min(r.history_evals[0] for r in results if r.history_evals)
    max_end = max(r.history_evals[-1] for r in results if r.history_evals)
    upper_x = max(min_start + 1, min(max_evals, max_end))
    grid = np.linspace(min_start, upper_x, num=num_points)

    curves = np.vstack([
        interpolate_step_curve(r.history_evals, r.history, grid)
        for r in results
    ])
    mean_curve = np.nanmean(curves, axis=0)
    std_curve = np.nanstd(curves, axis=0)
    return grid, mean_curve, std_curve


def summarize_algorithm_runs(
    scenario_key: str,
    graph: Graph,
    mode: str,
    algo_name: str,
    results: list[Result],
    optimum: float | None,
) -> dict[str, Any]:
    """Tính các chỉ số thống kê tổng hợp cho một cặp (kịch bản, chế độ, thuật toán)."""
    num_runs = len(results)
    feasible_runs = [r for r in results if r.best_eval.feasible]
    feasible_rate = (len(feasible_runs) / num_runs) * 100.0 if num_runs else 0.0

    # Chỉ thống kê Best/Mean/Std của mục tiêu trên các lần chạy khả thi
    if feasible_runs:
        obj_vals = np.array([get_objective_value(r) for r in feasible_runs], dtype=np.float64)
        best_val = float(np.max(obj_vals) if mode == "max_flow" else np.min(obj_vals))
        mean_val = float(np.mean(obj_vals))
        std_val = float(np.std(obj_vals))
    else:
        best_val = None
        mean_val = None
        std_val = None

    fit_vals = np.array([r.best_eval.fitness for r in results], dtype=np.float64)
    times = np.array([r.elapsed_s for r in results], dtype=np.float64)
    eval_counts = np.array([r.evaluations for r in results], dtype=np.float64)
    iter_counts = np.array([max(0, len(r.history) - 1) for r in results], dtype=np.float64)

    if optimum is not None:
        within_flags = [bool(is_within_1pct(r, optimum)) for r in results]
        within_1pct_rate: float | None = (sum(within_flags) / num_runs) * 100.0
        hit_evals = [
            e for r in results
            if (e := evals_to_within_1pct(r, optimum)) is not None
        ]
        evals_to_1pct_mean: float | None = float(np.mean(hit_evals)) if hit_evals else None
    else:
        within_1pct_rate = None
        evals_to_1pct_mean = None

    return {
        "scenario": scenario_key,
        "graph_name": graph.name,
        "nodes": graph.num_nodes,
        "edges": graph.num_edges,
        "mode": mode,
        "algorithm": algo_name,
        "num_runs": num_runs,
        "known_optimum": optimum,
        "best_value": best_val,
        "mean_value": mean_val,
        "std_value": std_val,
        "mean_fitness": float(np.mean(fit_vals)),
        "feasible_rate_pct": feasible_rate,
        "within_1pct_rate_pct": within_1pct_rate,
        "evals_to_1pct_mean": evals_to_1pct_mean,
        "time_mean_s": float(np.mean(times)),
        "time_std_s": float(np.std(times)),
        "evals_mean": float(np.mean(eval_counts)),
        "iters_mean": float(np.mean(iter_counts)),
    }


def plot_convergence(
    ga_history: list[float] | np.ndarray,
    woa_history: list[float] | np.ndarray,
    title: str,
    save_path: str | Path,
    ga_evals: list[int] | np.ndarray | None = None,
    woa_evals: list[int] | np.ndarray | None = None,
    ga_std: list[float] | np.ndarray | None = None,
    woa_std: list[float] | np.ndarray | None = None,
    optimum: float | None = None,
    ylabel: str = "Best Fitness",
) -> None:
    """
    Vẽ biểu đồ so sánh đường cong hội tụ của GA và WOA bằng Matplotlib.
    Trục hoành ưu tiên dùng số lượt đánh giá (history_evals) theo quy chuẩn so sánh công bằng.
    """
    ga_y = np.asarray(ga_history, dtype=np.float64)
    woa_y = np.asarray(woa_history, dtype=np.float64)
    ga_x = np.asarray(ga_evals, dtype=np.float64) if ga_evals is not None else np.arange(len(ga_y))
    woa_x = np.asarray(woa_evals, dtype=np.float64) if woa_evals is not None else np.arange(len(woa_y))

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=140)
    ax.plot(ga_x, ga_y, label="GA", color="#1f77b4", linewidth=2.0)
    if ga_std is not None:
        ga_s = np.asarray(ga_std, dtype=np.float64)
        ax.fill_between(ga_x, ga_y - ga_s, ga_y + ga_s, color="#1f77b4", alpha=0.18)

    ax.plot(woa_x, woa_y, label="WOA", color="#d62728", linewidth=2.0)
    if woa_std is not None:
        woa_s = np.asarray(woa_std, dtype=np.float64)
        ax.fill_between(woa_x, woa_y - woa_s, woa_y + woa_s, color="#d62728", alpha=0.18)

    if optimum is not None:
        ax.axhline(
            optimum,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.5,
            label=f"Known Optimum ({optimum:.2f})",
        )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Số lượt đánh giá (Evaluations)" if ga_evals is not None else "Vòng lặp (Iteration)")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_summary_bars(
    summary_rows: list[dict[str, Any]],
    mode: str,
    save_path: str | Path,
) -> None:
    """Vẽ biểu đồ cột so sánh giá trị trung bình của GA, WOA và mốc tối ưu trên các kịch bản."""
    mode_rows = [r for r in summary_rows if r["mode"] == mode]
    scenarios = sorted({r["scenario"] for r in mode_rows})

    valid_scenarios: list[str] = []
    ga_means: list[float] = []
    ga_stds: list[float] = []
    woa_means: list[float] = []
    woa_stds: list[float] = []
    optima: list[float | None] = []

    for sc in scenarios:
        ga_row = next((r for r in mode_rows if r["scenario"] == sc and r["algorithm"] == "GA"), None)
        woa_row = next((r for r in mode_rows if r["scenario"] == sc and r["algorithm"] == "WOA"), None)
        if not ga_row or not woa_row:
            continue
        if ga_row["mean_value"] is None and woa_row["mean_value"] is None:
            continue
        valid_scenarios.append(sc)
        ga_means.append(ga_row["mean_value"] if ga_row["mean_value"] is not None else 0.0)
        ga_stds.append(ga_row["std_value"] if ga_row["std_value"] is not None else 0.0)
        woa_means.append(woa_row["mean_value"] if woa_row["mean_value"] is not None else 0.0)
        woa_stds.append(woa_row["std_value"] if woa_row["std_value"] is not None else 0.0)
        optima.append(ga_row["known_optimum"])

    if not valid_scenarios:
        return

    x = np.arange(len(valid_scenarios))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    ax.bar(x - width / 2, ga_means, width, yerr=ga_stds, capsize=3, label="GA (Mean ± Std)", color="#1f77b4", alpha=0.88)
    ax.bar(x + width / 2, woa_means, width, yerr=woa_stds, capsize=3, label="WOA (Mean ± Std)", color="#d62728", alpha=0.88)

    opt_x = [i for i, v in enumerate(optima) if v is not None]
    opt_y = [v for v in optima if v is not None]
    if opt_x:
        ax.scatter(opt_x, opt_y, color="#2ca02c", marker="D", s=45, zorder=5, label="Known Optimum")

    metric_label = "Tổng luồng (Total Flow — lớn hơn tốt hơn)" if mode == "max_flow" else "Tổng chi phí (Total Cost — nhỏ hơn tốt hơn)"
    ax.set_title(f"So sánh hiệu năng GA vs WOA — Chế độ {mode}", fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_label)
    ax.set_xticks(x)
    ax.set_xticklabels(valid_scenarios, rotation=25, ha="right")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def run_parameter_study(
    scenario_path: str | Path = "data/scenarios/s2_medium.json",
    num_runs: int = 10,
    max_iter: int = 150,
    max_evals: int = 3000,
    base_seed: int = 100,
) -> list[dict[str, Any]]:
    """
    Khảo sát ảnh hưởng của các tham số chính trên một kịch bản đại diện:
      - Kích thước quần thể (pop_size): 15, 30, 50 (cả GA và WOA)
      - Tỷ lệ đột biến của GA (mutation_rate): 0.05, 0.10, 0.25, 0.50
      - Hệ số xoắn ốc của WOA (b): 0.5, 1.0, 2.0
    """
    path = Path(scenario_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    graph = Graph.from_json(path)
    seeds = [base_seed + i for i in range(num_runs)]

    configs: list[tuple[str, str, str, dict[str, Any]]] = [
        ("pop_size", "15", "GA", {"pop_size": 15}),
        ("pop_size", "30", "GA", {"pop_size": 30}),
        ("pop_size", "50", "GA", {"pop_size": 50}),
        ("pop_size", "15", "WOA", {"pop_size": 15}),
        ("pop_size", "30", "WOA", {"pop_size": 30}),
        ("pop_size", "50", "WOA", {"pop_size": 50}),
        ("mutation_rate", "0.05", "GA", {"pop_size": DEFAULT_POP_SIZE, "mutation_rate": 0.05}),
        ("mutation_rate", "0.10", "GA", {"pop_size": DEFAULT_POP_SIZE, "mutation_rate": 0.10}),
        ("mutation_rate", "0.25", "GA", {"pop_size": DEFAULT_POP_SIZE, "mutation_rate": 0.25}),
        ("mutation_rate", "0.50", "GA", {"pop_size": DEFAULT_POP_SIZE, "mutation_rate": 0.50}),
        ("spiral_b", "0.5", "WOA", {"pop_size": DEFAULT_POP_SIZE, "b": 0.5}),
        ("spiral_b", "1.0", "WOA", {"pop_size": DEFAULT_POP_SIZE, "b": 1.0}),
        ("spiral_b", "2.0", "WOA", {"pop_size": DEFAULT_POP_SIZE, "b": 2.0}),
    ]

    study_rows: list[dict[str, Any]] = []
    for mode in MODES:
        optimum = get_known_optimum(graph, mode)
        for param_name, param_val, algo_name, params in configs:
            solver_cls = ALGORITHMS[algo_name]
            results: list[Result] = []
            for seed in seeds:
                solver = solver_cls(graph, mode=mode, params=params, seed=seed)
                results.append(solver.run(max_iter=max_iter, max_evals=max_evals))
            summary = summarize_algorithm_runs(path.stem, graph, mode, algo_name, results, optimum)
            study_rows.append({
                "scenario": path.stem,
                "mode": mode,
                "parameter": param_name,
                "value": param_val,
                "algorithm": algo_name,
                "best_value": summary["best_value"],
                "mean_value": summary["mean_value"],
                "std_value": summary["std_value"],
                "feasible_rate_pct": summary["feasible_rate_pct"],
                "within_1pct_rate_pct": summary["within_1pct_rate_pct"],
                "time_mean_s": summary["time_mean_s"],
            })
    return study_rows


def _fmt(val: float | int | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Ghi danh sách dict ra file CSV."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_report(
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    infeasible_proofs: list[dict[str, Any]],
    param_study_rows: list[dict[str, Any]],
    meta: dict[str, Any],
    path: Path,
) -> None:
    """Xuất báo cáo tổng hợp dạng Markdown để đưa trực tiếp vào Chương 3."""
    lines: list[str] = [
        "# KẾT QUẢ THỰC NGHIỆM SO SÁNH GA vs WOA",
        "",
        f"- **Số lần chạy mỗi kịch bản:** {meta['num_runs']} seeds (`{meta['base_seed']}..{meta['base_seed'] + meta['num_runs'] - 1}`)",
        f"- **Kích thước quần thể chung (`pop_size`):** {meta['pop_size']}",
        f"- **Ngân sách đánh giá tối đa (`max_evals`):** {meta['max_evals']}",
        f"- **Số vòng lặp tối đa (`max_iter`):** {meta['max_iter']}",
        f"- **Tổng thời gian thực nghiệm:** {meta['total_elapsed_s']:.2f} giây",
        "",
    ]

    for mode in MODES:
        mode_title = "Max Flow (Tổng luồng — lớn hơn tốt hơn)" if mode == "max_flow" else "Min Cost Flow (Tổng chi phí — nhỏ hơn tốt hơn)"
        lines.extend([
            f"## Bảng kết quả chế độ `{mode}` — {mode_title}",
            "",
            "| Kịch bản | |V| / |E| | Optimum | Thuật toán | Best | Mean ± Std | Feasible (%) | Trong 1% (%) | Evals chạm 1% | Thời gian (s) |",
            "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for row in [r for r in summary_rows if r["mode"] == mode]:
            mean_std = (
                f"{row['mean_value']:.2f} ± {row['std_value']:.2f}"
                if row["mean_value"] is not None
                else "N/A"
            )
            lines.append(
                f"| `{row['scenario']}` | {row['nodes']}/{row['edges']} | {_fmt(row['known_optimum'])} "
                f"| **{row['algorithm']}** | {_fmt(row['best_value'])} | {mean_std} "
                f"| {row['feasible_rate_pct']:.1f}% | {_fmt(row['within_1pct_rate_pct'], 1)} "
                f"| {_fmt(row['evals_to_1pct_mean'], 0)} | {row['time_mean_s']:.3f} |"
            )
        lines.append("")

    lines.extend([
        "## So sánh ghép cặp theo từng Seed (GA vs WOA)",
        "",
        "| Kịch bản | Chế độ | GA thắng | WOA thắng | Hòa |",
        "|---|:---:|:---:|:---:|:---:|",
    ])
    for row in paired_rows:
        lines.append(
            f"| `{row['scenario']}` | `{row['mode']}` | {row['ga_wins']} | {row['woa_wins']} | {row['ties']} |"
        )
    lines.append("")

    if infeasible_proofs:
        lines.extend([
            "## Kiểm chứng kịch bản vô nghiệm (`cut_proof`)",
            "",
        ])
        for proof in infeasible_proofs:
            edges_str = ", ".join(proof["cut_edges"])
            lines.append(
                f"- **`{proof['scenario']}`**: `required_flow = {proof['required_flow']}` > "
                f"`cut_capacity = {proof['cut_capacity']}` (thiếu hụt bất khả kháng `{proof['shortfall']}`). "
                f"Các cạnh lát cắt cực tiểu: `{edges_str}`."
            )
        lines.append("")

    if param_study_rows:
        lines.extend([
            "## Khảo sát ảnh hưởng của tham số chính",
            "",
            "| Kịch bản | Chế độ | Tham số | Giá trị | Thuật toán | Best | Mean ± Std | Feasible (%) | Trong 1% (%) | Thời gian (s) |",
            "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for row in param_study_rows:
            mean_std = (
                f"{row['mean_value']:.2f} ± {row['std_value']:.2f}"
                if row["mean_value"] is not None
                else "N/A"
            )
            lines.append(
                f"| `{row['scenario']}` | `{row['mode']}` | `{row['parameter']}` | {row['value']} "
                f"| **{row['algorithm']}** | {_fmt(row['best_value'])} | {mean_std} "
                f"| {row['feasible_rate_pct']:.1f}% | {_fmt(row['within_1pct_rate_pct'], 1)} | {row['time_mean_s']:.3f} |"
            )
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_benchmark(
    scenarios_dir: str = "data/scenarios",
    num_runs: int = 20,
    max_iter: int = 150,
    max_evals: int | None = 3000,
    pop_size: int = DEFAULT_POP_SIZE,
    base_seed: int = 0,
    output_dir: str = "experiments/results",
    save_plots: bool = True,
    include_param_study: bool = True,
    param_study_runs: int = 10,
    selected_scenarios: list[str] | None = None,
) -> dict[str, Any]:
    """
    Chạy thực nghiệm hàng loạt trên các kịch bản trong data/scenarios,
    thống kê số liệu, xuất CSV/Markdown và vẽ biểu đồ hội tụ.
    """
    t0 = time.perf_counter()
    scenarios = load_scenarios(scenarios_dir)
    if selected_scenarios:
        wanted = set(selected_scenarios)
        scenarios = [s for s in scenarios if s[0] in wanted]
        if not scenarios:
            raise ValueError(f"Không tìm thấy kịch bản nào khớp với: {selected_scenarios}")

    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    plots_dir = out_path / "plots"

    seeds = [base_seed + i for i in range(num_runs)]
    shared_params = {"pop_size": pop_size}

    summary_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    infeasible_proofs: list[dict[str, Any]] = []

    for scenario_key, _json_path, graph in scenarios:
        # Kiểm tra chứng minh vô nghiệm cho bài toán min_cost
        proof = cut_proof(graph)
        if proof is not None:
            infeasible_proofs.append({"scenario": scenario_key, **proof})

        for mode in MODES:
            optimum = get_known_optimum(graph, mode)
            algo_results: dict[str, list[Result]] = {}

            for algo_name, solver_cls in ALGORITHMS.items():
                runs: list[Result] = []
                for seed in seeds:
                    solver = solver_cls(graph, mode=mode, params=shared_params, seed=seed)
                    res = solver.run(max_iter=max_iter, max_evals=max_evals)
                    runs.append(res)
                    raw_rows.append({
                        "scenario": scenario_key,
                        "mode": mode,
                        "algorithm": algo_name,
                        "seed": seed,
                        "feasible": res.best_eval.feasible,
                        "objective_value": get_objective_value(res),
                        "fitness": res.best_eval.fitness,
                        "total_flow": res.best_eval.total_flow,
                        "total_cost": res.best_eval.total_cost,
                        "violation": res.best_eval.violation,
                        "evaluations": res.evaluations,
                        "iterations": max(0, len(res.history) - 1),
                        "elapsed_s": res.elapsed_s,
                        "within_1pct": is_within_1pct(res, optimum),
                        "evals_to_1pct": evals_to_within_1pct(res, optimum),
                    })
                algo_results[algo_name] = runs
                summary_rows.append(
                    summarize_algorithm_runs(scenario_key, graph, mode, algo_name, runs, optimum)
                )

            # Ghép cặp thắng/thua/hòa theo từng seed
            ga_wins = woa_wins = ties = 0
            for ga_r, woa_r in zip(algo_results["GA"], algo_results["WOA"]):
                outcome = compare_paired_results(ga_r, woa_r)
                if outcome == "GA":
                    ga_wins += 1
                elif outcome == "WOA":
                    woa_wins += 1
                else:
                    ties += 1
            paired_rows.append({
                "scenario": scenario_key,
                "mode": mode,
                "ga_wins": ga_wins,
                "woa_wins": woa_wins,
                "ties": ties,
            })

            # Vẽ đường hội tụ trung bình theo trục hoành số lượt đánh giá
            if save_plots:
                budget_x = max_evals if max_evals is not None else max(
                    r.evaluations for r in algo_results["GA"] + algo_results["WOA"]
                )
                ga_grid, ga_mean, ga_std = aggregate_convergence_curves(algo_results["GA"], budget_x)
                woa_grid, woa_mean, woa_std = aggregate_convergence_curves(algo_results["WOA"], budget_x)
                # Chuyển mốc tối ưu sang cùng đơn vị fitness khi vẽ
                opt_fitness = (
                    optimum if (optimum is not None and mode == "max_flow")
                    else (-optimum if optimum is not None else None)
                )
                plot_convergence(
                    ga_history=ga_mean,
                    woa_history=woa_mean,
                    title=f"Đường hội tụ GA vs WOA — {scenario_key} ({mode})",
                    save_path=plots_dir / f"convergence_{scenario_key}_{mode}.png",
                    ga_evals=ga_grid,
                    woa_evals=woa_grid,
                    ga_std=ga_std,
                    woa_std=woa_std,
                    optimum=opt_fitness,
                    ylabel="Best Fitness (Mean ± Std)",
                )

    if save_plots:
        for mode in MODES:
            plot_summary_bars(summary_rows, mode, plots_dir / f"comparison_{mode}.png")

    param_study_rows: list[dict[str, Any]] = []
    if include_param_study:
        default_study_scenario = Path(scenarios_dir) / "s2_medium.json"
        study_path = default_study_scenario if (PROJECT_ROOT / default_study_scenario).exists() else scenarios[0][1]
        param_study_rows = run_parameter_study(
            scenario_path=study_path,
            num_runs=param_study_runs,
            max_iter=max_iter,
            max_evals=max_evals or 3000,
            base_seed=base_seed + 1000,
        )

    total_elapsed = time.perf_counter() - t0
    meta = {
        "num_runs": num_runs,
        "max_iter": max_iter,
        "max_evals": max_evals,
        "pop_size": pop_size,
        "base_seed": base_seed,
        "total_elapsed_s": total_elapsed,
    }

    # Xuất toàn bộ bảng CSV, JSON và Markdown
    out_path.mkdir(parents=True, exist_ok=True)
    write_csv(summary_rows, out_path / "benchmark_summary.csv")
    write_csv(raw_rows, out_path / "benchmark_raw.csv")
    write_csv(paired_rows, out_path / "benchmark_paired.csv")
    if param_study_rows:
        write_csv(param_study_rows, out_path / "param_study.csv")

    write_markdown_report(
        summary_rows=summary_rows,
        paired_rows=paired_rows,
        infeasible_proofs=infeasible_proofs,
        param_study_rows=param_study_rows,
        meta=meta,
        path=out_path / "benchmark_summary.md",
    )

    payload = {
        "meta": meta,
        "summary": summary_rows,
        "paired": paired_rows,
        "infeasible_proofs": infeasible_proofs,
        "param_study": param_study_rows,
    }
    (out_path / "benchmark_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy thực nghiệm so sánh hiệu năng GA và WOA trên bộ kịch bản Network Flow."
    )
    parser.add_argument("--scenarios-dir", default="data/scenarios", help="Thư mục chứa các file kịch bản JSON.")
    parser.add_argument("--scenarios", nargs="*", default=None, help="Danh sách tên kịch bản muốn chạy (không kèm .json).")
    parser.add_argument("--runs", type=int, default=20, help="Số lần chạy độc lập (số seed) mỗi kịch bản.")
    parser.add_argument("--max-iter", type=int, default=150, help="Số vòng lặp tối đa.")
    parser.add_argument("--max-evals", type=int, default=3000, help="Ngân sách đánh giá tối đa mỗi lần chạy.")
    parser.add_argument("--pop-size", type=int, default=DEFAULT_POP_SIZE, help="Kích thước quần thể chung cho GA và WOA.")
    parser.add_argument("--base-seed", type=int, default=0, help="Seed bắt đầu.")
    parser.add_argument("--output-dir", default="experiments/results", help="Thư mục lưu bảng và biểu đồ đầu ra.")
    parser.add_argument("--no-plots", action="store_true", help="Không vẽ biểu đồ Matplotlib.")
    parser.add_argument("--skip-param-study", action="store_true", help="Bỏ qua bước khảo sát tham số.")
    parser.add_argument("--param-runs", type=int, default=10, help="Số lần chạy mỗi cấu hình khảo sát tham số.")
    parser.add_argument("--quick", action="store_true", help="Chế độ chạy nhanh (3 runs, max_evals=600) để kiểm thử.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    num_runs = 3 if args.quick else args.runs
    max_evals = 600 if args.quick else args.max_evals
    param_runs = 3 if args.quick else args.param_runs

    print("=" * 72)
    print("  THỰC NGHIỆM SO SÁNH HIỆU NĂNG GA vs WOA — BÀI TOÁN NETWORK FLOW")
    print("=" * 72)
    print(f"Kịch bản: {args.scenarios or 'Tất cả'} | Runs: {num_runs} | pop_size: {args.pop_size} | max_evals: {max_evals}")

    payload = run_benchmark(
        scenarios_dir=args.scenarios_dir,
        num_runs=num_runs,
        max_iter=args.max_iter,
        max_evals=max_evals,
        pop_size=args.pop_size,
        base_seed=args.base_seed,
        output_dir=args.output_dir,
        save_plots=not args.no_plots,
        include_param_study=not args.skip_param_study,
        param_study_runs=param_runs,
        selected_scenarios=args.scenarios,
    )

    out_path = Path(args.output_dir)
    print(f"\nHoàn thành trong {payload['meta']['total_elapsed_s']:.2f} giây.")
    print(f"- Bảng tổng hợp Markdown: {out_path / 'benchmark_summary.md'}")
    print(f"- Bảng tổng hợp CSV:      {out_path / 'benchmark_summary.csv'}")
    if not args.no_plots:
        print(f"- Biểu đồ hội tụ & cột:   {out_path / 'plots'}")


if __name__ == "__main__":
    main()
