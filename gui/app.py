"""
gui/app.py
Giao diện người dùng đồ họa dạng Form bằng PySide6 cho bài toán Network Flow.
Phụ trách: Thành viên 4 (TV4) - Hoàn thiện đầy đủ mốc 11/12.
"""

from __future__ import annotations
from collections import defaultdict, deque
import sys
from pathlib import Path

# Đảm bảo chạy trực tiếp `python gui/app.py` vẫn nhận diện được gói `core`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import networkx as nx
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.graph import Graph
from core.dummy_solver import RandomSolver
from core.solver_base import DEFAULT_POP_SIZE, Result

try:
    from core.ga import GASolver
except ImportError:
    GASolver = None

try:
    from core.woa import WOASolver
except ImportError:
    WOASolver = None

try:
    from core.fitness import cut_proof
except ImportError:
    cut_proof = None

SCENARIOS_DIR = PROJECT_ROOT / "data" / "scenarios"


class MplCanvas(FigureCanvas):
    """Canvas nhúng biểu đồ Matplotlib vào PySide6."""

    def __init__(self, width: float = 6.5, height: float = 4.5, dpi: int = 100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)


class MultiSolverWorker(QThread):
    """Luồng chạy nền thực thi một hoặc nhiều solver để không treo giao diện."""

    finished = Signal(list)
    error = Signal(str)

    def __init__(self, solvers: list, max_iter: int, max_evals: int | None):
        super().__init__()
        self.solvers = solvers
        self.max_iter = max_iter
        self.max_evals = max_evals

    def run(self):
        try:
            results = []
            for solver in self.solvers:
                if self.isInterruptionRequested():
                    return
                res = solver.run(max_iter=self.max_iter, max_evals=self.max_evals)
                results.append(res)
            if not self.isInterruptionRequested():
                self.finished.emit(results)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error.emit(str(exc))


class NetworkFlowMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Network Flow Optimization (GA & WOA) - Nhóm 8")
        self.resize(1240, 770)

        self.current_graph: Graph | None = None
        self.active_run_graph: Graph | None = None
        self.active_run_mode: str = "max_flow"
        self.graph_layout_pos: dict | None = None
        self.scenario_files: dict[str, Path] = {}
        self.last_results: list[Result] = []
        self.active_replay_result: Result | None = None
        self.worker: MultiSolverWorker | None = None

        self._setup_ui()
        self._load_scenarios_from_folder()

    def _setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # ==================== CỘT TRÁI: FORM CẤU HÌNH ====================
        left_widget = QWidget()
        left_widget.setFixedWidth(415)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # Nhóm 1: Dữ liệu đầu vào
        group_data = QGroupBox("1. Dữ liệu mạng luồng")
        data_layout = QFormLayout(group_data)

        self.combo_scenario = QComboBox()
        self.combo_scenario.currentTextChanged.connect(self._on_scenario_selected)
        data_layout.addRow("Chọn kịch bản:", self.combo_scenario)

        self.btn_browse = QPushButton("Mở file JSON khác...")
        self.btn_browse.clicked.connect(self._browse_json_file)
        data_layout.addRow("", self.btn_browse)

        self.lbl_graph_info = QLabel("Chưa nạp đồ thị.")
        self.lbl_graph_info.setWordWrap(True)
        self.lbl_graph_info.setStyleSheet(
            "color: #1f4e78; background: #eef4fa; padding: 6px; border-radius: 4px;"
        )
        data_layout.addRow(self.lbl_graph_info)

        left_layout.addWidget(group_data)

        # Nhóm 2: Cấu hình bài toán & Thuật toán
        group_algo = QGroupBox("2. Cấu hình bài toán && Thuật toán")
        algo_layout = QFormLayout(group_algo)

        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["max_flow", "min_cost"])
        algo_layout.addRow("Dạng bài toán:", self.combo_mode)

        self.combo_algo = QComboBox()
        self.combo_algo.addItems([
            "So sánh song song (GA vs WOA)",
            "GA",
            "WOA",
            "RandomSearch (Dummy)",
        ])
        algo_layout.addRow("Chế độ chạy:", self.combo_algo)

        self.spin_pop_size = QSpinBox()
        self.spin_pop_size.setRange(5, 500)
        self.spin_pop_size.setValue(DEFAULT_POP_SIZE)
        algo_layout.addRow("Quần thể (pop_size):", self.spin_pop_size)

        self.spin_max_iter = QSpinBox()
        self.spin_max_iter.setRange(1, 50000)
        self.spin_max_iter.setValue(100)
        algo_layout.addRow("Số vòng lặp (max_iter):", self.spin_max_iter)

        self.spin_max_evals = QSpinBox()
        self.spin_max_evals.setRange(10, 500000)
        self.spin_max_evals.setValue(3000)
        algo_layout.addRow("Ngân sách (max_evals):", self.spin_max_evals)

        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 999999)
        self.spin_seed.setValue(42)
        algo_layout.addRow("Hạt giống (seed):", self.spin_seed)

        left_layout.addWidget(group_algo)

        # Nút chạy tối ưu
        self.btn_run = QPushButton("Chạy tối ưu")
        self.btn_run.setMinimumHeight(42)
        self.btn_run.setStyleSheet(
            "QPushButton { background-color: #0078d4; color: white; font-weight: bold; font-size: 14px; border-radius: 5px; }"
            "QPushButton:hover { background-color: #005a9e; }"
            "QPushButton:disabled { background-color: #a0a0a0; }"
        )
        self.btn_run.clicked.connect(self._on_run_clicked)
        left_layout.addWidget(self.btn_run)

        # Chú giải màu sắc đồ thị
        group_legend = QGroupBox("Chú giải trực quan mạng luồng")
        legend_layout = QVBoxLayout(group_legend)
        lbl_legend = QLabel(
            "• <b>Nét liền đỏ đậm:</b> Cạnh bão hòa (flow = capacity)<br>"
            "• <b>Nét liền xanh dương:</b> Cạnh đang có luồng (0 &lt; flow &lt; capacity)<br>"
            "• <b>Nét đứt xám nhạt:</b> Cạnh đóng / không dùng (flow = 0)<br>"
            "• <b>Nhãn cạnh:</b> luồng / sức chứa (chi phí)"
        )
        lbl_legend.setWordWrap(True)
        legend_layout.addWidget(lbl_legend)
        left_layout.addWidget(group_legend)

        left_layout.addStretch()

        # ==================== CỘT PHẢI: KẾT QUẢ & TRỰC QUAN ====================
        right_layout = QVBoxLayout()

        # Bảng số liệu kết quả (đã khóa chỉnh sửa trực tiếp trên ô)
        group_metrics = QGroupBox("3. Bảng so sánh kết quả tối ưu")
        metrics_layout = QVBoxLayout(group_metrics)

        self.table_metrics = QTableWidget(1, 7)
        self.table_metrics.setHorizontalHeaderLabels([
            "Thuật toán",
            "Trạng thái",
            "Tổng luồng",
            "Tổng chi phí",
            "Best Fitness",
            "Số đánh giá",
            "Thời gian (s)",
        ])
        header = self.table_metrics.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_metrics.verticalHeader().setVisible(False)
        self.table_metrics.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_metrics.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_metrics.setMaximumHeight(110)
        metrics_layout.addWidget(self.table_metrics)

        right_layout.addWidget(group_metrics)

        # Vùng Tab trực quan
        self.tab_visual = QTabWidget()

        # --- TAB 1: ĐỒ THỊ MẠNG LUỒNG + THANH TUA LẠI (REPLAY SLIDER) ---
        tab_network = QWidget()
        net_layout = QVBoxLayout(tab_network)

        replay_bar = QHBoxLayout()
        replay_bar.addWidget(QLabel("<b>Hiển thị mạng của:</b>"))
        self.combo_view_algo = QComboBox()
        self.combo_view_algo.currentIndexChanged.connect(self._on_view_algo_changed)
        replay_bar.addWidget(self.combo_view_algo)

        replay_bar.addSpacing(15)
        self.lbl_replay_step = QLabel("Vòng lặp: 0 / 0")
        replay_bar.addWidget(self.lbl_replay_step)

        self.slider_replay = QSlider(Qt.Horizontal)
        self.slider_replay.setEnabled(False)
        self.slider_replay.valueChanged.connect(self._on_replay_slider_changed)
        replay_bar.addWidget(self.slider_replay, stretch=1)

        net_layout.addLayout(replay_bar)

        self.canvas_network = MplCanvas(width=7, height=5)
        net_layout.addWidget(self.canvas_network, stretch=1)
        self.tab_visual.addTab(tab_network, "Đồ thị mạng luồng (Tua lại từng vòng)")

        # --- TAB 2: ĐƯỜNG CONG HỘI TỤ ---
        tab_conv = QWidget()
        conv_layout = QVBoxLayout(tab_conv)
        self.canvas_conv = MplCanvas(width=7, height=5)
        conv_layout.addWidget(self.canvas_conv)
        self.tab_visual.addTab(tab_conv, "Đường cong hội tụ")

        # --- TAB 3: CHI TIẾT LUỒNG & CHỨNG MINH VÔ NGHIỆM ---
        self.txt_edge_flows = QTextEdit()
        self.txt_edge_flows.setReadOnly(True)
        self.tab_visual.addTab(self.txt_edge_flows, "Chi tiết luồng && Chứng minh vô nghiệm")

        right_layout.addWidget(self.tab_visual, stretch=1)

        main_layout.addWidget(left_widget)
        main_layout.addLayout(right_layout, stretch=1)

    def _load_scenarios_from_folder(self):
        if not SCENARIOS_DIR.exists():
            self.lbl_graph_info.setText(f"Không tìm thấy thư mục:\n{SCENARIOS_DIR}")
            return
        json_files = sorted(SCENARIOS_DIR.glob("*.json"))
        self.combo_scenario.blockSignals(True)
        for file_path in json_files:
            self.scenario_files[file_path.name] = file_path
            self.combo_scenario.addItem(file_path.name)
        if json_files:
            self.combo_scenario.setCurrentText(json_files[0].name)
        self.combo_scenario.blockSignals(False)

        if json_files:
            self._on_scenario_selected(json_files[0].name)

    def _browse_json_file(self):
        start_dir = str(SCENARIOS_DIR) if SCENARIOS_DIR.exists() else str(PROJECT_ROOT)
        file_str, _ = QFileDialog.getOpenFileName(
            self, "Chọn file kịch bản JSON", start_dir, "JSON Files (*.json)"
        )
        if file_str:
            path = Path(file_str)
            self.scenario_files[path.name] = path
            self.combo_scenario.blockSignals(True)
            if self.combo_scenario.findText(path.name) == -1:
                self.combo_scenario.addItem(path.name)
            self.combo_scenario.setCurrentText(path.name)
            self.combo_scenario.blockSignals(False)
            self._on_scenario_selected(path.name)

    def _compute_fixed_layout(self, g: Graph) -> dict:
        """Tính tọa độ phân tầng cố định (nguồn trái -> đích phải) để tránh chồng nút."""
        adj: dict[str, list[str]] = defaultdict(list)
        preds: dict[str, list[str]] = defaultdict(list)
        for edge in g.edges:
            adj[edge.u].append(edge.v)
            preds[edge.v].append(edge.u)

        # Phân tầng theo khoảng cách BFS từ nguồn; đặt đỉnh đích ở tầng phải cùng
        dist: dict[str, int] = {g.source: 0}
        queue: deque[str] = deque([g.source])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)

        max_reached = max(dist.values()) if dist else 0
        layers: dict[int, list[str]] = defaultdict(list)
        for node in g.nodes:
            if node == g.sink:
                continue
            layer_idx = dist.get(node, max_reached + 1)
            layers[layer_idx].append(node)

        sink_layer = (max(layers.keys()) + 1) if layers else 1
        layers[sink_layer].append(g.sink)

        sorted_layer_keys = sorted(layers.keys())
        num_layers = max(1, len(sorted_layer_keys) - 1)
        node_order = {n: idx for idx, n in enumerate(g.nodes)}

        pos: dict[str, np.ndarray] = {}
        for x_step, key in enumerate(sorted_layer_keys):
            nodes_in_layer = layers[key]
            # Sắp xếp đỉnh trong tầng theo trung bình tọa độ y của các đỉnh cha để giảm giao cắt cạnh
            if x_step > 0 and len(nodes_in_layer) > 1:
                def _barycenter(n: str) -> tuple[float, int]:
                    parent_ys = [pos[p][1] for p in preds[n] if p in pos]
                    avg_y = -float(np.mean(parent_ys)) if parent_ys else 0.0
                    return (avg_y, node_order[n])
                nodes_in_layer = sorted(nodes_in_layer, key=_barycenter)

            x_val = x_step / num_layers
            count = len(nodes_in_layer)
            ys = [0.0] if count == 1 else np.linspace(1.0, -1.0, count)
            for node, y_val in zip(nodes_in_layer, ys):
                pos[node] = np.array([float(x_val), float(y_val)])
        return pos

    def _on_scenario_selected(self, file_name: str):
        path = self.scenario_files.get(file_name)
        if not path:
            return
        try:
            g = Graph.from_json(path)
            self.current_graph = g
            self.active_run_graph = None
            self.graph_layout_pos = self._compute_fixed_layout(g)
            self.last_results = []
            self.active_replay_result = None
            self.slider_replay.setEnabled(False)
            self.lbl_replay_step.setText("Vòng lặp: 0 / 0")
            self.combo_view_algo.clear()
            self.table_metrics.clearContents()
            self.table_metrics.setRowCount(1)

            req_str = f"{g.required_flow}" if g.required_flow is not None else "Không yêu cầu"
            opt_str = f"{g.known_optimum}" if g.known_optimum else "Chưa có"
            self.lbl_graph_info.setText(
                f"<b>Tên mạng:</b> {g.name}<br>"
                f"<b>Quy mô:</b> {g.num_nodes} đỉnh, {g.num_edges} cạnh<br>"
                f"<b>Nguồn → Đích:</b> {g.source} → {g.sink}<br>"
                f"<b>Luồng yêu cầu:</b> {req_str}<br>"
                f"<b>Mốc tối ưu:</b> {opt_str}"
            )
            zero_flows = np.zeros(g.num_edges, dtype=float)
            self._draw_network_graph(zero_flows, title=f"Cấu trúc mạng ban đầu: {g.name}")
            self.canvas_conv.ax.clear()
            self.canvas_conv.draw()
            self.txt_edge_flows.clear()
        except Exception as exc:
            self.current_graph = None
            QMessageBox.warning(self, "Lỗi đọc kịch bản", f"Không thể nạp file {file_name}:\n{exc}")

    def _build_solver_instance(self, algo_label: str, mode: str, params: dict, seed: int):
        if algo_label == "RandomSearch (Dummy)":
            return RandomSolver(self.current_graph, mode=mode, params=params, seed=seed)
        if algo_label == "GA":
            if GASolver is None:
                raise RuntimeError("Chưa tìm thấy lớp GASolver trong core/ga.py.")
            return GASolver(self.current_graph, mode=mode, params=params, seed=seed)
        if algo_label == "WOA":
            if WOASolver is None:
                raise RuntimeError("Chưa tìm thấy lớp WOASolver trong core/woa.py.")
            return WOASolver(self.current_graph, mode=mode, params=params, seed=seed)
        raise ValueError(f"Thuật toán không hợp lệ: {algo_label}")

    def _set_inputs_enabled(self, enabled: bool):
        """Khóa/mở toàn bộ ô cấu hình khi luồng tối ưu đang chạy để tránh lệch dữ liệu."""
        for widget in (
            self.combo_scenario,
            self.btn_browse,
            self.combo_mode,
            self.combo_algo,
            self.spin_pop_size,
            self.spin_max_iter,
            self.spin_max_evals,
            self.spin_seed,
            self.btn_run,
        ):
            widget.setEnabled(enabled)

    def _get_min_cut_proof(self, graph: Graph | None, mode: str, results: list[Result]) -> dict | None:
        """Tính chứng minh lát cắt cực tiểu một lần khi ở chế độ min_cost có nghiệm chưa khả thi."""
        if (
            graph is None
            or mode != "min_cost"
            or cut_proof is None
            or graph.required_flow is None
            or all(res.best_eval.feasible for res in results)
        ):
            return None
        try:
            return cut_proof(graph, graph.required_flow)
        except Exception:
            return None

    def _on_run_clicked(self):
        if self.current_graph is None:
            QMessageBox.warning(self, "Thiếu dữ liệu", "Vui lòng chọn một kịch bản đồ thị hợp lệ.")
            return

        if self.worker is not None and self.worker.isRunning():
            return

        mode = self.combo_mode.currentText()
        if mode == "min_cost" and self.current_graph.required_flow is None:
            QMessageBox.warning(
                self,
                "Thiếu tham số bài toán",
                "Kịch bản này không khai báo 'required_flow' nên không thể chạy chế độ min_cost.",
            )
            return

        choice = self.combo_algo.currentText()
        pop_size = self.spin_pop_size.value()
        max_iter = self.spin_max_iter.value()
        max_evals = self.spin_max_evals.value()
        seed = self.spin_seed.value()
        params = {"pop_size": pop_size, "samples_per_iter": pop_size}

        try:
            solvers = []
            if choice == "So sánh song song (GA vs WOA)":
                solvers.append(self._build_solver_instance("GA", mode, params, seed))
                solvers.append(self._build_solver_instance("WOA", mode, params, seed))
            else:
                solvers.append(self._build_solver_instance(choice, mode, params, seed))
        except Exception as exc:
            QMessageBox.warning(self, "Không thể khởi tạo thuật toán", str(exc))
            return

        self.active_run_graph = self.current_graph
        self.active_run_mode = mode
        self._set_inputs_enabled(False)
        self.btn_run.setText("Đang chạy tối ưu...")

        self.worker = MultiSolverWorker(solvers, max_iter=max_iter, max_evals=max_evals)
        self.worker.finished.connect(self._on_solvers_finished)
        self.worker.error.connect(self._on_solver_error)
        self.worker.start()

    def _on_solvers_finished(self, results: list[Result]):
        self._set_inputs_enabled(True)
        self.btn_run.setText("Chạy tối ưu")
        self.last_results = results

        graph = self.active_run_graph or self.current_graph
        mode = results[0].mode if results else self.active_run_mode
        proof = self._get_min_cut_proof(graph, mode, results)

        # 1. Cập nhật bảng số liệu kết quả
        self.table_metrics.setRowCount(len(results))
        for row, res in enumerate(results):
            ev = res.best_eval
            if ev.feasible:
                status_str = "Hợp lệ (True)"
            elif res.mode == "min_cost":
                if proof is not None:
                    status_str = f"Vô nghiệm (thiếu {ev.shortfall:.2f})"
                elif ev.shortfall > 1e-4:
                    status_str = f"Thiếu luồng ({ev.shortfall:.2f})"
                elif ev.excess > 1e-4:
                    status_str = f"Thừa luồng ({ev.excess:.2f})"
                else:
                    status_str = f"Vi phạm ({ev.violation:.2f})"
            else:
                status_str = f"Vi phạm ({ev.violation:.2f})" if ev.violation > 1e-4 else "Chưa có luồng (flow=0)"

            row_vals = [
                res.algorithm_name,
                status_str,
                f"{ev.total_flow:.4f}",
                f"{ev.total_cost:.4f}",
                f"{ev.fitness:.4f}",
                f"{res.evaluations}",
                f"{res.elapsed_s:.4f}",
            ]
            for col, text in enumerate(row_vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.table_metrics.setItem(row, col, item)

        # 2. Cập nhật bộ chọn thuật toán hiển thị đồ thị & thanh kéo tua lại
        self.combo_view_algo.blockSignals(True)
        self.combo_view_algo.clear()
        for res in results:
            self.combo_view_algo.addItem(res.algorithm_name)
        self.combo_view_algo.blockSignals(False)
        self._on_view_algo_changed(0)

        # 3. Vẽ đường cong hội tụ (trục hoành là history_evals)
        self._draw_convergence_chart(results)

        # 4. Cập nhật tab chi tiết luồng & chứng minh vô nghiệm cut_proof
        self._update_details_text(results, proof=proof)

    def _on_view_algo_changed(self, index: int):
        if index < 0 or index >= len(self.last_results):
            return
        res = self.last_results[index]
        self.active_replay_result = res

        total_steps = len(res.history_flows)
        if total_steps > 0:
            self.slider_replay.blockSignals(True)
            self.slider_replay.setEnabled(True)
            self.slider_replay.setRange(0, total_steps - 1)
            self.slider_replay.setValue(total_steps - 1)
            self.slider_replay.blockSignals(False)
            self._on_replay_slider_changed(total_steps - 1)
        else:
            self.slider_replay.setEnabled(False)
            self.lbl_replay_step.setText("Vòng lặp: 0 / 0")
            self._draw_network_graph(
                res.best_flows,
                title=f"{res.algorithm_name} | Fitness: {res.best_eval.fitness:.2f}",
            )

    def _on_replay_slider_changed(self, step_idx: int):
        res = self.active_replay_result
        if res is None or not res.history_flows:
            return
        max_step = max(0, len(res.history_flows) - 1)
        flows = res.history_flows[step_idx]
        fit_val = res.history[step_idx] if step_idx < len(res.history) else res.best_eval.fitness
        evals_val = res.history_evals[step_idx] if step_idx < len(res.history_evals) else res.evaluations

        if step_idx == 0:
            step_label = f"Khởi tạo (0/{max_step}) | Evals: {evals_val}"
            title_step = f"Khởi tạo (0/{max_step})"
        else:
            step_label = f"Vòng: {step_idx}/{max_step} (Evals: {evals_val})"
            title_step = f"Vòng {step_idx}/{max_step}"

        self.lbl_replay_step.setText(step_label)
        self._draw_network_graph(
            flows,
            title=f"{res.algorithm_name} — {title_step} | Best Fitness: {fit_val:.2f}",
        )

    def _draw_network_graph(self, flows: np.ndarray, title: str = ""):
        if self.current_graph is None or self.graph_layout_pos is None:
            return
        g = self.current_graph
        pos = self.graph_layout_pos
        ax = self.canvas_network.ax
        ax.clear()

        nx_g = nx.DiGraph()
        for node in g.nodes:
            nx_g.add_node(node)

        saturated_edges = []
        active_edges = []
        closed_edges = []
        edge_labels = {}

        for edge, f_val in zip(g.edges, flows):
            pair = (edge.u, edge.v)
            nx_g.add_edge(edge.u, edge.v)
            edge_labels[pair] = f"{f_val:.1f}/{edge.capacity:.1f} (c={edge.cost:g})"

            if f_val <= 1e-6:
                closed_edges.append(pair)
            elif f_val >= edge.capacity - 1e-6:
                saturated_edges.append(pair)
            else:
                active_edges.append(pair)

        node_colors = []
        for n in g.nodes:
            if n == g.source:
                node_colors.append("#4caf50")
            elif n == g.sink:
                node_colors.append("#ff7043")
            else:
                node_colors.append("#90caf9")

        if g.num_nodes <= 12:
            node_size, font_size, arrow_scale = 650, 9, 1.0
        elif g.num_nodes <= 25:
            node_size, font_size, arrow_scale = 440, 8, 0.85
        else:
            node_size, font_size, arrow_scale = 240, 6.5, 0.65

        nx.draw_networkx_nodes(
            nx_g, pos, ax=ax, nodelist=g.nodes,
            node_color=node_colors, node_size=node_size, edgecolors="#1f2937",
        )
        nx.draw_networkx_labels(nx_g, pos, ax=ax, font_size=font_size, font_weight="bold")

        if closed_edges:
            nx.draw_networkx_edges(
                nx_g, pos, ax=ax, edgelist=closed_edges, node_size=node_size,
                edge_color="#9ca3af", style="dashed", width=1.1, arrows=True,
                arrowsize=int(14 * arrow_scale),
            )
        if active_edges:
            nx.draw_networkx_edges(
                nx_g, pos, ax=ax, edgelist=active_edges, node_size=node_size,
                edge_color="#0284c7", style="solid", width=2.0, arrows=True,
                arrowsize=int(16 * arrow_scale),
            )
        if saturated_edges:
            nx.draw_networkx_edges(
                nx_g, pos, ax=ax, edgelist=saturated_edges, node_size=node_size,
                edge_color="#dc2626", style="solid", width=2.8, arrows=True,
                arrowsize=int(18 * arrow_scale),
            )

        if g.num_edges <= 30:
            nx.draw_networkx_edge_labels(
                nx_g, pos, ax=ax, edge_labels=edge_labels, font_size=7.0, label_pos=0.55
            )
        elif title:
            title = f"{title}\n(Ẩn nhãn cạnh do mạng lớn — xem chi tiết tại tab 3)"

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.margins(0.08)
        ax.axis("off")
        self.canvas_network.fig.tight_layout()
        self.canvas_network.draw()

    def _draw_convergence_chart(self, results: list[Result]):
        ax = self.canvas_conv.ax
        ax.clear()

        for res in results:
            x_axis = (
                res.history_evals
                if len(res.history_evals) == len(res.history)
                else list(range(1, len(res.history) + 1))
            )
            ax.plot(x_axis, res.history, marker="o", markersize=3, linewidth=2, label=res.algorithm_name)

        mode_label = results[0].mode if results else self.active_run_mode
        ax.set_title(f"Đường cong hội tụ ({mode_label})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Số lượt gọi hàm đánh giá (Evaluations)")
        ax.set_ylabel("Best Fitness (Càng cao càng tốt)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
        self.canvas_conv.fig.tight_layout()
        self.canvas_conv.draw()

    def _update_details_text(self, results: list[Result], proof: dict | None = None):
        graph = self.active_run_graph or self.current_graph
        if graph is None:
            return
        lines = []
        if proof is not None:
            cut_edges_str = ", ".join(proof.get("cut_edges", []))
            source_side_str = ", ".join(proof.get("source_side", []))
            lines.extend([
                "================ CHỨNG MINH VÔ NGHIỆM (MIN-CUT PROOF) ================",
                f"  • Luồng yêu cầu (required_flow): {proof['required_flow']:.2f}",
                f"  • Sức chứa lát cắt cực tiểu (max_flow): {proof['cut_capacity']:.2f}",
                f"  • Thiếu hụt tối thiểu (shortfall): {proof['shortfall']:.2f}",
                f"  • Tập đỉnh phía nguồn (S): {source_side_str}",
                f"  • Các cạnh thuộc lát cắt: {cut_edges_str}",
                "",
            ])

        for res in results:
            lines.append(f"================ {res.algorithm_name} ({res.mode}) ================")
            lines.append(
                f"Feasible: {res.best_eval.feasible} | Flow: {res.best_eval.total_flow:.4f} | "
                f"Cost: {res.best_eval.total_cost:.4f} | Fitness: {res.best_eval.fitness:.4f}"
            )
            if not res.best_eval.feasible and res.mode == "min_cost" and proof is None:
                lines.append(
                    f"  [Ghi chú]: Bài toán vẫn khả thi (required_flow <= max_flow), "
                    f"thuật toán hiện thiếu {res.best_eval.shortfall:.4f} / thừa {res.best_eval.excess:.4f} "
                    f"đơn vị luồng — hãy thử tăng max_iter hoặc max_evals."
                )

            for edge, f_val in zip(graph.edges, res.best_flows):
                if f_val >= edge.capacity - 1e-6 and f_val > 0:
                    status = "BÃO HÒA"
                elif f_val <= 1e-6:
                    status = "ĐÓNG"
                else:
                    status = "HOẠT ĐỘNG"
                lines.append(
                    f"  • {edge.u} → {edge.v}: {f_val:.2f} / {edge.capacity:.2f} (cost={edge.cost:g}) [{status}]"
                )
            lines.append("")

        self.txt_edge_flows.setText("\n".join(lines))

    def _on_solver_error(self, error_msg: str):
        self._set_inputs_enabled(True)
        self.btn_run.setText("Chạy tối ưu")
        QMessageBox.critical(self, "Lỗi thực thi", f"Thuật toán gặp sự cố:\n{error_msg}")

    def closeEvent(self, event):
        """Dừng và chờ luồng nền kết thúc an toàn khi người dùng đóng cửa sổ."""
        if self.worker is not None and self.worker.isRunning():
            try:
                self.worker.finished.disconnect(self._on_solvers_finished)
                self.worker.error.disconnect(self._on_solver_error)
            except (RuntimeError, TypeError):
                pass
            self.worker.requestInterruption()
            self.worker.wait()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = NetworkFlowMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()