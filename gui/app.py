"""
gui/app.py
Giao diện người dùng đồ họa dạng Form bằng PySide6 cho bài toán Network Flow.
Phụ trách: Thành viên 4 (TV4)
Deadline khung form: 05/12 | Giao diện hoàn chỉnh: 11/12
"""

from __future__ import annotations
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCENARIOS_DIR = PROJECT_ROOT / "data" / "scenarios"

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QHeaderView,
)

from core.graph import Graph
from core.dummy_solver import RandomSolver
from core.solver_base import DEFAULT_POP_SIZE, Result

# Khi TV2 và TV5 đẩy core/ga.py và core/woa.py lên repo, hệ thống sẽ tự nhận diện:
try:
    from core.ga import GASolver
except ImportError:
    GASolver = None

try:
    from core.woa import WOASolver
except ImportError:
    WOASolver = None


class SolverWorker(QThread):
    """Luồng nền chạy thuật toán tối ưu để giao diện không bị treo (Not Responding)."""
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, solver, max_iter: int, max_evals: int | None):
        super().__init__()
        self.solver = solver
        self.max_iter = max_iter
        self.max_evals = max_evals

    def run(self):
        try:
            result = self.solver.run(max_iter=self.max_iter, max_evals=self.max_evals)
            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))


class NetworkFlowMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Network Flow Optimization (GA & WOA) - Nhóm 8")
        self.resize(1080, 680)

        self.current_graph: Graph | None = None
        self.scenario_files: dict[str, Path] = {}
        self.worker: SolverWorker | None = None

        self._setup_ui()
        self._load_scenarios_from_folder()

    def _setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # ==================== CỘT TRÁI: FORM CẤU HÌNH ====================
        left_widget = QWidget()
        left_widget.setFixedWidth(370)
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
        self.lbl_graph_info.setStyleSheet("color: #1f4e78; background: #eef4fa; padding: 6px; border-radius: 4px;")
        data_layout.addRow(self.lbl_graph_info)

        left_layout.addWidget(group_data)

        # Nhóm 2: Cấu hình bài toán & Thuật toán
        group_algo = QGroupBox("2. Cấu hình bài toán & Thuật toán")
        algo_layout = QFormLayout(group_algo)

        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["max_flow", "min_cost"])
        algo_layout.addRow("Dạng bài toán:", self.combo_mode)

        self.combo_algo = QComboBox()
        self.combo_algo.addItems(["RandomSearch (Dummy)", "GA", "WOA"])
        algo_layout.addRow("Thuật toán:", self.combo_algo)

        self.spin_pop_size = QSpinBox()
        self.spin_pop_size.setRange(5, 500)
        self.spin_pop_size.setValue(DEFAULT_POP_SIZE)
        algo_layout.addRow("Kích thước quần thể (pop_size):", self.spin_pop_size)

        self.spin_max_iter = QSpinBox()
        self.spin_max_iter.setRange(1, 50000)
        self.spin_max_iter.setValue(100)
        algo_layout.addRow("Số vòng lặp (max_iter):", self.spin_max_iter)

        self.spin_max_evals = QSpinBox()
        self.spin_max_evals.setRange(10, 500000)
        self.spin_max_evals.setValue(3000)
        algo_layout.addRow("Ngân sách đánh giá (max_evals):", self.spin_max_evals)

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

        left_layout.addStretch()

        # ==================== CỘT PHẢI: KẾT QUẢ & TRỰC QUAN ====================
        right_layout = QVBoxLayout()

        # Bảng số liệu kết quả
        group_metrics = QGroupBox("3. Kết quả tối ưu")
        metrics_layout = QVBoxLayout(group_metrics)

        self.table_metrics = QTableWidget(1, 6)
        self.table_metrics.setHorizontalHeaderLabels([
            "Trạng thái (Feasible)",
            "Tổng luồng (Total Flow)",
            "Tổng chi phí (Total Cost)",
            "Best Fitness",
            "Số lượt đánh giá",
            "Thời gian (giây)"
        ])
        self.table_metrics.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_metrics.verticalHeader().setVisible(False)
        self.table_metrics.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_metrics.setFixedHeight(65)
        metrics_layout.addWidget(self.table_metrics)

        # Vùng log chi tiết luồng trên từng cạnh
        self.txt_edge_flows = QTextEdit()
        self.txt_edge_flows.setReadOnly(True)
        self.txt_edge_flows.setMaximumHeight(110)
        self.txt_edge_flows.setPlaceholderText("Chi tiết phân bổ luồng trên các cạnh sẽ hiển thị ở đây...")
        metrics_layout.addWidget(self.txt_edge_flows)

        right_layout.addWidget(group_metrics)

        # Vùng Tab trực quan (Chừa sẵn cho giai đoạn 11/12)
        self.tab_visual = QTabWidget()
        lbl_graph_placeholder = QLabel("Khu vực vẽ đồ thị luồng NetworkX + Matplotlib\n(Sẽ hoàn thiện ở mốc 11/12)")
        lbl_graph_placeholder.setAlignment(Qt.AlignCenter)

        lbl_conv_placeholder = QLabel("Khu vực vẽ đường cong hội tụ Fitness theo history_evals\n(Sẽ hoàn thiện ở mốc 11/12)")
        lbl_conv_placeholder.setAlignment(Qt.AlignCenter)

        self.tab_visual.addTab(lbl_graph_placeholder, "Đồ thị mạng luồng")
        self.tab_visual.addTab(lbl_conv_placeholder, "Đường cong hội tụ")
        right_layout.addWidget(self.tab_visual, stretch=1)

        main_layout.addWidget(left_widget)
        main_layout.addLayout(right_layout, stretch=1)

    def _load_scenarios_from_folder(self):
        if not SCENARIOS_DIR.exists():
            self.lbl_graph_info.setText(f"Không tìm thấy thư mục:\n{SCENARIOS_DIR}")
            return
        json_files = sorted(SCENARIOS_DIR.glob("*.json"))
        for file_path in json_files:
            self.scenario_files[file_path.name] = file_path
            self.combo_scenario.addItem(file_path.name)

        # Tự động nạp kịch bản đầu tiên ngay khi mở app
        if json_files:
            first_name = json_files[0].name
            self.combo_scenario.setCurrentText(first_name)
            self._on_scenario_selected(first_name)

    def _browse_json_file(self):
        start_dir = str(SCENARIOS_DIR) if SCENARIOS_DIR.exists() else str(PROJECT_ROOT)
        file_str, _ = QFileDialog.getOpenFileName(
            self, "Chọn file kịch bản JSON", start_dir, "JSON Files (*.json)"
        )
        if file_str:
            path = Path(file_str)
            self.scenario_files[path.name] = path
            if self.combo_scenario.findText(path.name) == -1:
                self.combo_scenario.addItem(path.name)
            self.combo_scenario.setCurrentText(path.name)
            self._on_scenario_selected(path.name)

    def _on_scenario_selected(self, file_name: str):
        path = self.scenario_files.get(file_name)
        if not path:
            return
        try:
            g = Graph.from_json(path)
            self.current_graph = g
            req_str = f"{g.required_flow}" if g.required_flow is not None else "Không yêu cầu (Max Flow)"
            opt_str = f"{g.known_optimum}" if g.known_optimum else "Chưa có"
            self.lbl_graph_info.setText(
                f"<b>Tên mạng:</b> {g.name}<br>"
                f"<b>Số đỉnh / cạnh:</b> {g.num_nodes} đỉnh, {g.num_edges} cạnh<br>"
                f"<b>Nguồn -> Đích:</b> {g.source} → {g.sink}<br>"
                f"<b>Luồng yêu cầu:</b> {req_str}<br>"
                f"<b>Mốc tối ưu:</b> {opt_str}"
            )
            self.txt_edge_flows.clear()
        except Exception as exc:
            self.current_graph = None
            QMessageBox.warning(self, "Lỗi đọc kịch bản", f"Không thể nạp file {file_name}:\n{exc}")

    def _on_run_clicked(self):
        if self.current_graph is None:
            QMessageBox.warning(self, "Thiếu dữ liệu", "Vui lòng chọn một kịch bản đồ thị hợp lệ.")
            return

        mode = self.combo_mode.currentText()
        if mode == "min_cost" and self.current_graph.required_flow is None:
            QMessageBox.warning(
                self,
                "Thiếu tham số bài toán",
                "Kịch bản này không khai báo 'required_flow' nên không thể chạy chế độ min_cost."
            )
            return

        algo = self.combo_algo.currentText()
        pop_size = self.spin_pop_size.value()
        max_iter = self.spin_max_iter.value()
        max_evals = self.spin_max_evals.value()
        seed = self.spin_seed.value()

        params = {
            "pop_size": pop_size,
            "samples_per_iter": pop_size,  # Dùng cho RandomSolver đồng bộ số lần thử mỗi vòng
        }

        try:
            if algo == "RandomSearch (Dummy)":
                solver = RandomSolver(self.current_graph, mode=mode, params=params, seed=seed)
            elif algo == "GA":
                if GASolver is None:
                    QMessageBox.information(
                        self, "Chưa có module GA",
                        "Chưa tìm thấy file core/ga.py (hoặc lớp GASolver) từ TV2.\n"
                        "Hãy git pull nhánh mới nhất hoặc chạy thử với RandomSearch (Dummy)."
                    )
                    return
                solver = GASolver(self.current_graph, mode=mode, params=params, seed=seed)
            elif algo == "WOA":
                if WOASolver is None:
                    QMessageBox.information(
                        self, "Chưa có module WOA",
                        "Chưa tìm thấy file core/woa.py (hoặc lớp WOASolver) từ TV5.\n"
                        "Hãy git pull nhánh mới nhất hoặc chạy thử với RandomSearch (Dummy)."
                    )
                    return
                solver = WOASolver(self.current_graph, mode=mode, params=params, seed=seed)
            else:
                return
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi khởi tạo thuật toán", str(exc))
            return

        self.btn_run.setEnabled(False)
        self.btn_run.setText("Đang chạy tối ưu...")
        self.txt_edge_flows.setText(f"Đang giải bài toán {mode} bằng {algo} (seed={seed})...")

        self.worker = SolverWorker(solver, max_iter=max_iter, max_evals=max_evals)
        self.worker.finished.connect(self._on_solver_finished)
        self.worker.error.connect(self._on_solver_error)
        self.worker.start()

    def _on_solver_finished(self, result: Result):
        self.btn_run.setEnabled(True)
        self.btn_run.setText("Chạy tối ưu")

        ev = result.best_eval
        values = [
            "Hợp lệ (True)" if ev.feasible else f"Không hợp lệ (Vi phạm: {ev.violation:.2f})",
            f"{ev.total_flow:.4f}",
            f"{ev.total_cost:.4f}",
            f"{ev.fitness:.4f}",
            f"{result.evaluations}",
            f"{result.elapsed_s:.4f}",
        ]
        for col, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignCenter)
            self.table_metrics.setItem(0, col, item)

        # In danh sách các cạnh có luồng chạy qua (> 0)
        if self.current_graph is not None:
            lines = [f"Thuật toán: {result.algorithm_name} | Chế độ: {result.mode}"]
            active_edges = []
            for edge, flow in zip(self.current_graph.edges, result.best_flows):
                if flow > 1e-6:
                    active_edges.append(
                        f"  • {edge.u} → {edge.v}: {flow:.2f} / {edge.capacity:.2f} (cost={edge.cost})"
                    )
            if active_edges:
                lines.append("Luồng phân bổ trên các cạnh hoạt động:")
                lines.extend(active_edges)
            else:
                lines.append("Tất cả các cạnh hiện có luồng bằng 0.")
            self.txt_edge_flows.setText("\n".join(lines))

    def _on_solver_error(self, error_msg: str):
        self.btn_run.setEnabled(True)
        self.btn_run.setText("Chạy tối ưu")
        QMessageBox.critical(self, "Lỗi thực thi", f"Thuật toán gặp sự cố:\n{error_msg}")

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait()
        super().closeEvent(event)


def main():
    """Điểm khởi chạy ứng dụng GUI."""
    app = QApplication(sys.argv)
    window = NetworkFlowMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()