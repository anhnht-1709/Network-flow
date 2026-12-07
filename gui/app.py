"""
gui/app.py
Giao diện người dùng đồ họa dạng Form bằng PySide6 cho bài toán Network Flow.
Phụ trách: Thành viên 4 (TV4) - Hoàn thiện đầy đủ mốc 11/12.
"""

from __future__ import annotations
from collections import defaultdict, deque
from html import escape
import sys
from pathlib import Path

# Đảm bảo chạy trực tiếp `python gui/app.py` vẫn nhận diện được gói `core`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import networkx as nx
import matplotlib as mpl
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PySide6.QtCore import QPointF, QTimer, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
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

# Hệ màu Editorial Soft Luxury (Trắng Be · Xanh Nhạt · Đỏ Đô)
THEME = {
    "cream_bg": "#FBF4EC",          # Nền chính trắng be ấm
    "cream_surface": "#FFFDF9",     # Bề mặt card/input nổi nhẹ
    "cream_plot": "#FDF9F3",        # Nền biểu đồ Matplotlib
    "cream_muted": "#F3E9DD",       # Nền phụ/header bảng
    "burgundy": "#5E110B",          # Đỏ đô chủ đạo (CTA, Hero, Active tab, Sink)
    "burgundy_hover": "#470C07",    # Hover đỏ đô
    "burgundy_pressed": "#360804",  # Nhấn đỏ đô
    "burgundy_soft": "#7A1B14",     # Đỏ đô sáng hơn cho cạnh bão hòa & đường GA
    "burgundy_tint": "#F5E4E1",     # Nền nhấn đỏ nhạt cho trạng thái vô nghiệm/cảnh báo
    "ice_blue": "#C7D9E7",          # Xanh pastel đặc trưng (khối bảng kết quả, pill phụ)
    "ice_blue_light": "#DCE7F1",    # Xanh băng nhạt hơn (tab chưa chọn, hover)
    "ice_blue_hover": "#B5CBE0",    # Hover xanh nhạt
    "slate_blue": "#2E5B7C",        # Xanh slate đậm cùng họ (cạnh hoạt động, nguồn, đường WOA)
    "slate_blue_soft": "#4A6E8A",   # Viền nút trung gian
    "ink_primary": "#261E1A",       # Mực chữ chính (nâu than ấm)
    "ink_secondary": "#6B5E57",     # Mực chữ phụ
    "ink_on_red": "#FBF4EC",        # Chữ kem sáng trên nền đỏ đô
    "ink_on_red_muted": "#E9D6CA",  # Chữ phụ trên nền đỏ đô
    "border_warm": "#DFD4C8",       # Viền mảnh trên nền kem
    "border_blue": "#97ACB9",       # Viền mảnh trên nền xanh nhạt
    "closed_edge": "#B5A89C",       # Cạnh đóng nét đứt
    "success_text": "#1F5D46",      # Chữ trạng thái hợp lệ (xanh rêu trầm hài hòa)
    "success_bg": "#E3EFE9",        # Nền trạng thái hợp lệ
}

# Cấu hình font mặc định Matplotlib hỗ trợ đầy đủ tiếng Việt
mpl.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "DejaVu Sans", "Segoe UI", "Arial"]
mpl.rcParams["axes.unicode_minus"] = False


def _format_optimum(opt: dict | None) -> str:
    """Định dạng gọn gàng mốc tối ưu lý thuyết thay vì hiển thị raw dict."""
    if not opt:
        return "Chưa có"
    parts = []
    if "max_flow" in opt:
        parts.append(f"MaxFlow {opt['max_flow']:g}")
    if "min_cost" in opt:
        parts.append(f"MinCost {opt['min_cost']:g}")
    if not parts:
        return ", ".join(f"{k}: {v}" for k, v in opt.items())
    return " · ".join(parts)


def build_stylesheet() -> str:
    """Tạo QSS đồng bộ phong cách Editorial Trắng Be · Xanh Nhạt · Đỏ Đô."""
    t = THEME
    return f"""
    QMainWindow, QWidget#CentralRoot {{
        background-color: {t['cream_bg']};
        color: {t['ink_primary']};
        font-family: "Avenir Next", "Helvetica Neue", "Segoe UI", sans-serif;
        font-size: 13px;
    }}

    QWidget {{
        color: {t['ink_primary']};
        font-family: "Avenir Next", "Helvetica Neue", "Segoe UI", sans-serif;
    }}

    QScrollArea#SidebarScroll, QScrollArea#SidebarScroll > QWidget > QWidget {{
        background: transparent;
        border: none;
    }}

    /* ---- CÁC KHỐI CARD PHÂN MÀU CHỦ ĐẠO ---- */
    QFrame#HeroCard {{
        background-color: {t['burgundy']};
        border-radius: 18px;
        border: 1px solid #4E0D08;
    }}

    QFrame#SurfaceCard {{
        background-color: {t['cream_surface']};
        border: 1px solid {t['border_warm']};
        border-radius: 18px;
    }}

    QFrame#LegendCard {{
        background-color: {t['cream_muted']};
        border: 1px solid {t['border_warm']};
        border-radius: 16px;
    }}

    QFrame#MetricsSection {{
        background-color: {t['ice_blue']};
        border: 1px solid #B6CADB;
        border-radius: 18px;
    }}

    QFrame#TableContainer {{
        background-color: {t['cream_plot']};
        border: 1px solid {t['border_blue']};
        border-radius: 13px;
    }}

    QFrame#ReplayBar {{
        background-color: {t['cream_muted']};
        border: 1px solid {t['border_warm']};
        border-radius: 12px;
    }}

    QFrame#HeroDivider {{
        background-color: rgba(251, 244, 236, 0.22);
        max-height: 1px;
        min-height: 1px;
        border: none;
    }}

    /* ---- NHÃN & BADGE PILL ---- */
    QLabel {{
        background: transparent;
    }}

    QLabel#HeroPill {{
        background-color: {t['ice_blue']};
        color: {t['ink_primary']};
        border-radius: 10px;
        padding: 3px 10px;
        font-size: 10px;
        font-weight: 600;
    }}

    QLabel#HeroTitle {{
        color: {t['ink_on_red']};
        font-size: 19px;
        font-weight: 600;
    }}

    QLabel#HeroSubtitle {{
        color: {t['ice_blue']};
        font-family: "Georgia", "Palatino", serif;
        font-style: italic;
        font-size: 15px;
    }}

    QLabel#HeroSectionLabel {{
        color: {t['ink_on_red_muted']};
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.6px;
    }}

    QLabel#GraphInfoBox {{
        color: {t['ink_on_red']};
        background-color: rgba(251, 244, 236, 0.09);
        border: 1px solid rgba(251, 244, 236, 0.20);
        border-radius: 12px;
        padding: 9px 11px;
        font-size: 12px;
    }}

    QLabel#FieldLabel {{
        color: {t['ink_secondary']};
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#StatusBadge {{
        background-color: {t['cream_bg']};
        color: {t['burgundy']};
        border: 1px solid {t['border_blue']};
        border-radius: 11px;
        padding: 3px 11px;
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#StepBadge {{
        background-color: {t['ice_blue']};
        color: {t['ink_primary']};
        border-radius: 11px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#ReplayMetaBadge {{
        background-color: {t['cream_surface']};
        color: {t['burgundy']};
        border: 1px solid {t['border_warm']};
        border-radius: 11px;
        padding: 3px 9px;
        font-size: 10.5px;
        font-weight: 600;
    }}

    QPushButton#ReplayNavBtn {{
        background-color: {t['ice_blue']};
        color: {t['ink_primary']};
        border: none;
        border-radius: 13px;
        padding: 0px;
        min-width: 26px;
        max-width: 26px;
        min-height: 26px;
        max-height: 26px;
        font-size: 13px;
        font-weight: 700;
    }}
    QPushButton#ReplayNavBtn:hover {{
        background-color: {t['ice_blue_hover']};
    }}
    QPushButton#ReplayNavBtn:disabled {{
        background-color: #E5DCD2;
        color: #A89E95;
    }}

    QPushButton#ReplayPlayBtn {{
        background-color: {t['burgundy']};
        color: {t['ink_on_red']};
        border: none;
        border-radius: 13px;
        padding: 0px 12px;
        min-height: 26px;
        max-height: 26px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#ReplayPlayBtn:hover {{
        background-color: {t['burgundy_hover']};
    }}
    QPushButton#ReplayPlayBtn:disabled {{
        background-color: #C7B2AE;
        color: #F7EFEA;
    }}

    QLabel#LegendChipRed {{
        background-color: {t['ice_blue']};
        color: {t['burgundy_soft']};
        border-radius: 9px;
        padding: 1px 8px;
        font-size: 12px;
        font-weight: 800;
        min-width: 28px;
    }}

    QLabel#LegendChipBlue {{
        background-color: {t['ice_blue']};
        color: {t['slate_blue']};
        border-radius: 9px;
        padding: 1px 8px;
        font-size: 12px;
        font-weight: 800;
        min-width: 28px;
    }}

    QLabel#LegendChipMuted {{
        background-color: {t['ice_blue']};
        color: {t['ink_secondary']};
        border-radius: 9px;
        padding: 1px 8px;
        font-size: 12px;
        font-weight: 700;
        min-width: 28px;
    }}

    /* ---- NÚT BẤM DẠNG VIÊN THUỐC (PILL BUTTONS) ---- */
    QPushButton#PrimaryPillButton {{
        background-color: {t['burgundy']};
        color: {t['ink_on_red']};
        border: none;
        border-radius: 20px;
        padding: 8px 20px;
        font-size: 13.5px;
        font-weight: 600;
    }}
    QPushButton#PrimaryPillButton:hover {{
        background-color: {t['burgundy_hover']};
    }}
    QPushButton#PrimaryPillButton:pressed {{
        background-color: {t['burgundy_pressed']};
    }}
    QPushButton#PrimaryPillButton:disabled {{
        background-color: #B49490;
        color: #F6ECE6;
    }}

    QPushButton#SecondaryPillButton {{
        background-color: {t['ice_blue']};
        color: {t['ink_primary']};
        border: none;
        border-radius: 16px;
        padding: 6px 16px;
        font-size: 12px;
        font-weight: 600;
    }}
    QPushButton#SecondaryPillButton:hover {{
        background-color: {t['ice_blue_light']};
    }}
    QPushButton#SecondaryPillButton:pressed {{
        background-color: {t['ice_blue_hover']};
    }}
    QPushButton#SecondaryPillButton:disabled {{
        background-color: #8E9DAA;
        color: #E8EEF3;
    }}

    /* ---- INPUTS: COMBOBOX & SPINBOX ---- */
    QComboBox, QSpinBox {{
        background-color: {t['cream_bg']};
        color: {t['ink_primary']};
        border: 1px solid {t['border_warm']};
        border-radius: 10px;
        padding: 4px 26px 4px 10px;
        min-height: 21px;
        font-size: 12px;
        selection-background-color: {t['ice_blue']};
        selection-color: {t['ink_primary']};
    }}
    QComboBox:hover, QSpinBox:hover {{
        border-color: #C4B3A2;
    }}
    QComboBox:focus, QSpinBox:focus {{
        border: 1.5px solid {t['burgundy']};
        background-color: {t['cream_surface']};
    }}
    QComboBox:disabled, QSpinBox:disabled {{
        background-color: #EFE7DD;
        color: #9A8F86;
    }}

    QComboBox#HeroCombo {{
        background-color: {t['cream_bg']};
        color: {t['ink_primary']};
        border: 1px solid rgba(251, 244, 236, 0.55);
        border-radius: 10px;
        padding: 5px 28px 5px 11px;
    }}
    QComboBox#HeroCombo:focus {{
        border: 1.5px solid {t['ice_blue']};
    }}

    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 24px;
        border: none;
        background: transparent;
    }}
    QComboBox::down-arrow {{
        image: none;
        width: 0px;
        height: 0px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {t['cream_surface']};
        color: {t['ink_primary']};
        border: 1px solid {t['border_warm']};
        border-radius: 10px;
        padding: 4px;
        outline: 0;
        selection-background-color: {t['ice_blue']};
        selection-color: {t['ink_primary']};
    }}
    QComboBox QAbstractItemView::item {{
        padding: 5px 8px;
        border-radius: 6px;
        border: none;
    }}
    QComboBox QAbstractItemView::item:selected {{
        background-color: {t['ice_blue']};
        color: {t['ink_primary']};
        border: none;
    }}

    QSpinBox::up-button, QSpinBox::down-button {{
        subcontrol-origin: border;
        width: 22px;
        border: none;
        background: transparent;
    }}
    QSpinBox::up-arrow, QSpinBox::down-arrow {{
        image: none;
        width: 0px;
        height: 0px;
    }}
    QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
        background-color: {t['ice_blue_light']};
        border-radius: 4px;
    }}

    /* ---- BẢNG KẾT QUẢ ---- */
    QTableWidget#MetricsTable {{
        background-color: transparent;
        alternate-background-color: #F7EFE5;
        border: none;
        gridline-color: #E8DDD1;
        color: {t['ink_primary']};
        font-size: 12px;
        outline: 0;
    }}
    QTableWidget#MetricsTable::item {{
        padding: 5px 8px;
        border-bottom: 1px solid #EAE0D4;
    }}
    QTableWidget#MetricsTable::item:selected {{
        background-color: {t['ice_blue_light']};
        color: {t['ink_primary']};
    }}
    QHeaderView::section {{
        background-color: {t['cream_muted']};
        color: {t['ink_secondary']};
        border: none;
        border-bottom: 1px solid {t['border_warm']};
        padding: 7px 6px;
        font-size: 11px;
        font-weight: 700;
    }}

    /* ---- PILL TABS ---- */
    QTabWidget#VisualTabs::pane {{
        border: none;
        background: transparent;
        margin-top: 8px;
    }}
    QTabWidget#VisualTabs::tab-bar {{
        alignment: left;
    }}
    QTabWidget#VisualTabs QTabBar {{
        qproperty-drawBase: 0;
        background: transparent;
    }}
    QTabWidget#VisualTabs QTabBar::tab {{
        background-color: {t['ice_blue_light']};
        color: {t['ink_primary']};
        border: none;
        border-radius: 15px;
        padding: 7px 16px;
        margin-right: 8px;
        font-size: 12px;
        font-weight: 600;
    }}
    QTabWidget#VisualTabs QTabBar::tab:hover {{
        background-color: {t['ice_blue']};
    }}
    QTabWidget#VisualTabs QTabBar::tab:selected {{
        background-color: {t['burgundy']};
        color: {t['ink_on_red']};
    }}

    /* ---- SLIDER REPLAY ---- */
    QSlider#ReplaySlider::groove:horizontal {{
        height: 6px;
        background: {t['ice_blue']};
        border-radius: 3px;
    }}
    QSlider#ReplaySlider::sub-page:horizontal {{
        background: {t['burgundy']};
        border-radius: 3px;
    }}
    QSlider#ReplaySlider::handle:horizontal {{
        background: {t['burgundy']};
        border: 2px solid {t['cream_surface']};
        width: 14px;
        height: 14px;
        margin: -6px 0;
        border-radius: 7px;
    }}
    QSlider#ReplaySlider::handle:horizontal:disabled {{
        background: #B9ADA2;
        border-color: {t['cream_muted']};
    }}

    /* ---- CHI TIẾT LUỒNG ---- */
    QTextEdit#DetailsText {{
        background-color: {t['cream_plot']};
        color: {t['ink_primary']};
        border: 1px solid {t['border_warm']};
        border-radius: 12px;
        padding: 10px;
        font-size: 12px;
    }}

    /* ---- THANH CUỘN MẢNH ---- */
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 4px 1px 4px 1px;
    }}
    QScrollBar::handle:vertical {{
        background: #CFC2B5;
        border-radius: 4px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: #B2A192;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 1px 4px 1px 4px;
    }}
    QScrollBar::handle:horizontal {{
        background: #CFC2B5;
        border-radius: 4px;
        min-width: 28px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
    }}

    QMessageBox {{
        background-color: {t['cream_bg']};
    }}
    QMessageBox QPushButton {{
        background-color: {t['burgundy']};
        color: {t['ink_on_red']};
        border-radius: 14px;
        padding: 6px 18px;
        font-weight: 600;
        min-width: 72px;
    }}
    """


class ChevronComboBox(QComboBox):
    """QComboBox vẽ mũi tên chevron vector sắc nét đồng bộ bảng màu."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._style_popup()

    def _style_popup(self):
        view = self.view()
        if view is None:
            return
        view.setFrameShape(QFrame.NoFrame)
        view.viewport().setAutoFillBackground(False)
        popup = view.window()
        if popup is not None and popup is not self.window():
            popup.setObjectName("ComboPopupContainer")
            popup.setWindowFlags(
                Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint
            )
            popup.setAttribute(Qt.WA_TranslucentBackground, True)
            popup.setStyleSheet(
                "QFrame#ComboPopupContainer { background: transparent; border: none; }"
            )
            if isinstance(popup, QFrame):
                popup.setFrameShape(QFrame.NoFrame)
                popup.setLineWidth(0)
            if popup.layout() is not None:
                popup.layout().setContentsMargins(0, 0, 0, 0)

    def showPopup(self):
        self._style_popup()
        super().showPopup()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(THEME["burgundy"] if self.isEnabled() else "#A49990")
        pen = QPen(color, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(pen)
        cx = self.width() - 15.0
        cy = self.height() / 2.0
        painter.drawPolyline([
            QPointF(cx - 4.0, cy - 2.0),
            QPointF(cx, cy + 2.2),
            QPointF(cx + 4.0, cy - 2.0),
        ])
        painter.end()


class ChevronSpinBox(QSpinBox):
    """QSpinBox vẽ cặp mũi tên tăng/giảm vector sắc nét đồng bộ bảng màu."""

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(THEME["ink_secondary"] if self.isEnabled() else "#B0A59C")
        pen = QPen(color, 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(pen)
        cx = self.width() - 12.0
        cy_up = self.height() * 0.34
        cy_dn = self.height() * 0.68
        painter.drawPolyline([
            QPointF(cx - 3.2, cy_up + 1.5),
            QPointF(cx, cy_up - 1.8),
            QPointF(cx + 3.2, cy_up + 1.5),
        ])
        painter.drawPolyline([
            QPointF(cx - 3.2, cy_dn - 1.5),
            QPointF(cx, cy_dn + 1.8),
            QPointF(cx + 3.2, cy_dn - 1.5),
        ])
        painter.end()


class MplCanvas(FigureCanvas):
    """Canvas nhúng biểu đồ Matplotlib vào PySide6 đồng bộ nền kem ấm."""

    def __init__(self, width: float = 6.5, height: float = 4.5, dpi: int = 100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor=THEME["cream_plot"])
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(THEME["cream_plot"])
        super().__init__(self.fig)
        self.setStyleSheet(f"background-color: {THEME['cream_plot']}; border-radius: 12px;")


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
        self.setWindowTitle("Network Flow Optimization (GA & WOA) — Nhóm 8")
        self.resize(1320, 830)
        self.setMinimumSize(1120, 700)
        self.setStyleSheet(build_stylesheet())

        self.current_graph: Graph | None = None
        self.active_run_graph: Graph | None = None
        self.active_run_mode: str = "max_flow"
        self.graph_layout_pos: dict | None = None
        self.scenario_files: dict[str, Path] = {}
        self.last_results: list[Result] = []
        self.active_replay_result: Result | None = None
        self.active_change_steps: list[int] = []
        self.replay_timer = QTimer(self)
        self.replay_timer.timeout.connect(self._on_replay_timer_tick)
        self.worker: MultiSolverWorker | None = None

        self._setup_ui()
        self._load_scenarios_from_folder()

    @staticmethod
    def _make_section_heading(prefix: str, accent: str, size_px: int = 15) -> QLabel:
        """Tạo tiêu đề Editorial kết hợp Sans-serif gọn và Italic Đỏ Đô."""
        lbl = QLabel(
            f"<span style='font-size:{size_px}px; font-weight:700; color:{THEME['ink_primary']};'>"
            f"{escape(prefix)}</span>"
            f"<span style='font-family: Georgia, Palatino, serif; font-style: italic; "
            f"font-size:{size_px + 2}px; color:{THEME['burgundy']};'>{escape(accent)}</span>"
        )
        return lbl

    @staticmethod
    def _make_legend_row(chip_text: str, chip_object_name: str, desc_html: str) -> QWidget:
        row_w = QWidget()
        row_l = QHBoxLayout(row_w)
        row_l.setContentsMargins(0, 0, 0, 0)
        row_l.setSpacing(9)

        chip = QLabel(chip_text)
        chip.setObjectName(chip_object_name)
        chip.setAlignment(Qt.AlignCenter)
        chip.setFixedHeight(20)
        chip.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        desc = QLabel(desc_html)
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {THEME['ink_primary']}; font-size: 11.5px;")

        row_l.addWidget(chip, alignment=Qt.AlignTop)
        row_l.addWidget(desc, stretch=1)
        return row_w

    def _setup_ui(self):
        central_widget = QWidget()
        central_widget.setObjectName("CentralRoot")
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(18, 18, 18, 18)
        main_layout.setSpacing(18)

        # ==================== CỘT TRÁI: SIDEBAR ĐIỀU KHIỂN ====================
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setObjectName("SidebarScroll")
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QFrame.NoFrame)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar_scroll.setFixedWidth(415)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 2, 0)
        left_layout.setSpacing(11)

        # --- KHỐI 1: HERO CARD ĐỎ ĐÔ (NHẬN DIỆN + DỮ LIỆU MẠNG LUỒNG) ---
        hero_card = QFrame()
        hero_card.setObjectName("HeroCard")
        hero_layout = QVBoxLayout(hero_card)
        hero_layout.setContentsMargins(16, 14, 16, 14)
        hero_layout.setSpacing(8)

        # Dải pill xanh nhạt trên đầu (đặc trưng từ ảnh mẫu)
        pills_row = QHBoxLayout()
        pills_row.setSpacing(6)
        for tag in ("Nhóm 8 · AI", "GA & WOA", "Network Flow"):
            pill = QLabel(tag)
            pill.setObjectName("HeroPill")
            pills_row.addWidget(pill)
        pills_row.addStretch()
        hero_layout.addLayout(pills_row)

        # Tiêu đề 2 tầng Sans × Serif Italic
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        lbl_title = QLabel("Tối ưu Mạng Luồng")
        lbl_title.setObjectName("HeroTitle")
        lbl_subtitle = QLabel("Genetic Algorithm & Whale Optimization")
        lbl_subtitle.setObjectName("HeroSubtitle")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_subtitle)
        hero_layout.addLayout(title_box)

        div_top = QFrame()
        div_top.setObjectName("HeroDivider")
        hero_layout.addWidget(div_top)

        # Khu vực chọn kịch bản
        lbl_data_sec = QLabel("01 · DỮ LIỆU MẠNG LUỒNG")
        lbl_data_sec.setObjectName("HeroSectionLabel")
        hero_layout.addWidget(lbl_data_sec)

        # Nút phụ dạng Pill Xanh Nhạt nằm trên nền Đỏ Đô (signature detail)
        self.btn_browse = QPushButton("Mở file JSON khác   ↘")
        self.btn_browse.setObjectName("SecondaryPillButton")
        self.btn_browse.setCursor(Qt.PointingHandCursor)
        self.btn_browse.setMinimumHeight(32)
        self.btn_browse.clicked.connect(self._browse_json_file)
        hero_layout.addWidget(self.btn_browse)

        self.combo_scenario = ChevronComboBox()
        self.combo_scenario.setObjectName("HeroCombo")
        self.combo_scenario.setMinimumHeight(31)
        self.combo_scenario.currentTextChanged.connect(self._on_scenario_selected)
        hero_layout.addWidget(self.combo_scenario)

        self.lbl_graph_info = QLabel("Chưa nạp đồ thị.")
        self.lbl_graph_info.setObjectName("GraphInfoBox")
        self.lbl_graph_info.setWordWrap(True)
        hero_layout.addWidget(self.lbl_graph_info)

        left_layout.addWidget(hero_card)

        # --- KHỐI 2: CARD TRẮNG BE (CẤU HÌNH BÀI TOÁN & THUẬT TOÁN) ---
        config_card = QFrame()
        config_card.setObjectName("SurfaceCard")
        config_layout = QVBoxLayout(config_card)
        config_layout.setContentsMargins(16, 13, 16, 14)
        config_layout.setSpacing(8)

        config_layout.addWidget(self._make_section_heading("02 · Cấu hình ", "bài toán & thuật toán"))

        # Hàng chọn Mode và Thuật toán
        mode_grid = QGridLayout()
        mode_grid.setHorizontalSpacing(10)
        mode_grid.setVerticalSpacing(4)

        lbl_mode = QLabel("Dạng bài toán")
        lbl_mode.setObjectName("FieldLabel")
        self.combo_mode = ChevronComboBox()
        self.combo_mode.addItems(["max_flow", "min_cost"])
        self.combo_mode.setMinimumHeight(30)

        lbl_algo = QLabel("Chế độ chạy")
        lbl_algo.setObjectName("FieldLabel")
        self.combo_algo = ChevronComboBox()
        self.combo_algo.addItems([
            "So sánh song song (GA vs WOA)",
            "GA",
            "WOA",
            "RandomSearch (Dummy)",
        ])
        self.combo_algo.setMinimumHeight(30)

        mode_grid.addWidget(lbl_mode, 0, 0)
        mode_grid.addWidget(self.combo_mode, 1, 0)
        mode_grid.addWidget(lbl_algo, 0, 1)
        mode_grid.addWidget(self.combo_algo, 1, 1)
        mode_grid.setColumnStretch(0, 4)
        mode_grid.setColumnStretch(1, 6)
        config_layout.addLayout(mode_grid)

        # Lưới 2×2 tham số siêu tham số
        params_grid = QGridLayout()
        params_grid.setHorizontalSpacing(10)
        params_grid.setVerticalSpacing(4)

        lbl_pop = QLabel("Quần thể (pop_size)")
        lbl_pop.setObjectName("FieldLabel")
        self.spin_pop_size = ChevronSpinBox()
        self.spin_pop_size.setRange(5, 500)
        self.spin_pop_size.setValue(DEFAULT_POP_SIZE)
        self.spin_pop_size.setMinimumHeight(30)

        lbl_iter = QLabel("Số vòng lặp (max_iter)")
        lbl_iter.setObjectName("FieldLabel")
        self.spin_max_iter = ChevronSpinBox()
        self.spin_max_iter.setRange(1, 50000)
        self.spin_max_iter.setValue(100)
        self.spin_max_iter.setMinimumHeight(30)

        lbl_evals = QLabel("Ngân sách (max_evals)")
        lbl_evals.setObjectName("FieldLabel")
        self.spin_max_evals = ChevronSpinBox()
        self.spin_max_evals.setRange(10, 500000)
        self.spin_max_evals.setValue(3000)
        self.spin_max_evals.setMinimumHeight(30)

        lbl_seed = QLabel("Hạt giống (seed)")
        lbl_seed.setObjectName("FieldLabel")
        self.spin_seed = ChevronSpinBox()
        self.spin_seed.setRange(0, 999999)
        self.spin_seed.setValue(42)
        self.spin_seed.setMinimumHeight(30)

        params_grid.addWidget(lbl_pop, 0, 0)
        params_grid.addWidget(self.spin_pop_size, 1, 0)
        params_grid.addWidget(lbl_iter, 0, 1)
        params_grid.addWidget(self.spin_max_iter, 1, 1)
        params_grid.addWidget(lbl_evals, 2, 0)
        params_grid.addWidget(self.spin_max_evals, 3, 0)
        params_grid.addWidget(lbl_seed, 2, 1)
        params_grid.addWidget(self.spin_seed, 3, 1)
        config_layout.addLayout(params_grid)

        config_layout.addSpacing(3)

        # Nút CTA chính dạng Pill Đỏ Đô
        self.btn_run = QPushButton("Chạy tối ưu   ↘")
        self.btn_run.setObjectName("PrimaryPillButton")
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self._on_run_clicked)
        config_layout.addWidget(self.btn_run)

        left_layout.addWidget(config_card)

        # --- KHỐI CHÚ GIẢI TRỰC QUAN ---
        legend_card = QFrame()
        legend_card.setObjectName("LegendCard")
        legend_layout = QVBoxLayout(legend_card)
        legend_layout.setContentsMargins(15, 11, 15, 12)
        legend_layout.setSpacing(6)

        legend_layout.addWidget(self._make_section_heading("Chú giải ", "trực quan mạng", size_px=13))
        legend_layout.addWidget(
            self._make_legend_row(
                "━━",
                "LegendChipRed",
                "<b>Đỏ đô:</b> Cạnh bão hòa (flow = cap) · Đỉnh đích (sink)",
            )
        )
        legend_layout.addWidget(
            self._make_legend_row(
                "━━",
                "LegendChipBlue",
                "<b>Xanh slate:</b> Cạnh đang có luồng · Đỉnh nguồn (source)",
            )
        )
        legend_layout.addWidget(
            self._make_legend_row(
                "┄┄",
                "LegendChipMuted",
                "<b>Nét đứt be:</b> Cạnh đóng (flow = 0) · Nhãn: luồng/sức chứa",
            )
        )

        left_layout.addWidget(legend_card)
        left_layout.addStretch()

        sidebar_scroll.setWidget(left_widget)

        # ==================== CỘT PHẢI: KẾT QUẢ & TRỰC QUAN ====================
        right_layout = QVBoxLayout()
        right_layout.setSpacing(15)

        # --- KHỐI 3: BẢNG SO SÁNH KẾT QUẢ TRONG NỀN XANH NHẠT (SIGNATURE SECTION) ---
        metrics_section = QFrame()
        metrics_section.setObjectName("MetricsSection")
        metrics_outer = QVBoxLayout(metrics_section)
        metrics_outer.setContentsMargins(16, 12, 16, 14)
        metrics_outer.setSpacing(9)

        metrics_header = QHBoxLayout()
        metrics_header.addWidget(self._make_section_heading("03 · Bảng so sánh ", "kết quả tối ưu", size_px=15))
        metrics_header.addStretch()
        self.lbl_run_status = QLabel("Sẵn sàng")
        self.lbl_run_status.setObjectName("StatusBadge")
        metrics_header.addWidget(self.lbl_run_status)
        metrics_outer.addLayout(metrics_header)

        table_container = QFrame()
        table_container.setObjectName("TableContainer")
        table_box = QVBoxLayout(table_container)
        table_box.setContentsMargins(5, 5, 5, 5)

        self.table_metrics = QTableWidget(1, 7)
        self.table_metrics.setObjectName("MetricsTable")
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
        header.setHighlightSections(False)
        self.table_metrics.verticalHeader().setVisible(False)
        self.table_metrics.setShowGrid(False)
        self.table_metrics.setAlternatingRowColors(True)
        self.table_metrics.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_metrics.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._fit_metrics_table_height(1)
        table_box.addWidget(self.table_metrics)

        metrics_outer.addWidget(table_container)
        right_layout.addWidget(metrics_section)

        # --- KHỐI TRỰC QUAN CHÍNH (CARD TRẮNG BE + PILL TABS) ---
        visual_card = QFrame()
        visual_card.setObjectName("SurfaceCard")
        visual_layout = QVBoxLayout(visual_card)
        visual_layout.setContentsMargins(16, 14, 16, 14)
        visual_layout.setSpacing(8)

        self.tab_visual = QTabWidget()
        self.tab_visual.setObjectName("VisualTabs")
        self.tab_visual.tabBar().setDrawBase(False)

        # --- TAB 1: ĐỒ THỊ MẠNG LUỒNG + THANH TUA LẠI ---
        tab_network = QWidget()
        net_layout = QVBoxLayout(tab_network)
        net_layout.setContentsMargins(0, 6, 0, 0)
        net_layout.setSpacing(10)

        replay_frame = QFrame()
        replay_frame.setObjectName("ReplayBar")
        replay_bar = QHBoxLayout(replay_frame)
        replay_bar.setContentsMargins(10, 7, 10, 7)
        replay_bar.setSpacing(7)

        lbl_view_algo = QLabel("Hiển thị:")
        lbl_view_algo.setStyleSheet(f"color: {THEME['ink_secondary']}; font-weight: 600; font-size: 12px;")
        replay_bar.addWidget(lbl_view_algo)

        self.combo_view_algo = ChevronComboBox()
        self.combo_view_algo.setMinimumWidth(105)
        self.combo_view_algo.setMinimumHeight(28)
        self.combo_view_algo.currentIndexChanged.connect(self._on_view_algo_changed)
        replay_bar.addWidget(self.combo_view_algo)

        # Cụm nút điều khiển tua theo mốc thay đổi nghiệm
        self.btn_replay_prev = QPushButton("←")
        self.btn_replay_prev.setObjectName("ReplayNavBtn")
        self.btn_replay_prev.setCursor(Qt.PointingHandCursor)
        self.btn_replay_prev.setToolTip("Lùi về mốc thay đổi nghiệm trước đó")
        self.btn_replay_prev.setEnabled(False)
        self.btn_replay_prev.clicked.connect(self._on_replay_prev)
        replay_bar.addWidget(self.btn_replay_prev)

        self.btn_replay_play = QPushButton("Phát")
        self.btn_replay_play.setObjectName("ReplayPlayBtn")
        self.btn_replay_play.setCursor(Qt.PointingHandCursor)
        self.btn_replay_play.setToolTip("Tự động phát lần lượt qua các vòng lặp có thay đổi nghiệm")
        self.btn_replay_play.setEnabled(False)
        self.btn_replay_play.clicked.connect(self._on_replay_toggle_play)
        replay_bar.addWidget(self.btn_replay_play)

        self.btn_replay_next = QPushButton("→")
        self.btn_replay_next.setObjectName("ReplayNavBtn")
        self.btn_replay_next.setCursor(Qt.PointingHandCursor)
        self.btn_replay_next.setToolTip("Tiến tới mốc thay đổi nghiệm tiếp theo")
        self.btn_replay_next.setEnabled(False)
        self.btn_replay_next.clicked.connect(self._on_replay_next)
        replay_bar.addWidget(self.btn_replay_next)

        self.lbl_replay_step = QLabel("Vòng: 0/0")
        self.lbl_replay_step.setObjectName("StepBadge")
        replay_bar.addWidget(self.lbl_replay_step)

        self.slider_replay = QSlider(Qt.Horizontal)
        self.slider_replay.setObjectName("ReplaySlider")
        self.slider_replay.setEnabled(False)
        self.slider_replay.sliderPressed.connect(self._stop_replay_timer)
        self.slider_replay.valueChanged.connect(self._on_replay_slider_changed)
        replay_bar.addWidget(self.slider_replay, stretch=1)

        self.lbl_replay_meta = QLabel("Chưa chạy")
        self.lbl_replay_meta.setObjectName("ReplayMetaBadge")
        replay_bar.addWidget(self.lbl_replay_meta)

        net_layout.addWidget(replay_frame)

        self.canvas_network = MplCanvas(width=7, height=5)
        net_layout.addWidget(self.canvas_network, stretch=1)
        self.tab_visual.addTab(tab_network, "Đồ thị mạng luồng (Tua lại)")

        # --- TAB 2: ĐƯỜNG CONG HỘI TỤ ---
        tab_conv = QWidget()
        conv_layout = QVBoxLayout(tab_conv)
        conv_layout.setContentsMargins(0, 6, 0, 0)
        self.canvas_conv = MplCanvas(width=7, height=5)
        conv_layout.addWidget(self.canvas_conv)
        self.tab_visual.addTab(tab_conv, "Đường cong hội tụ")

        # --- TAB 3: CHI TIẾT LUỒNG & CHỨNG MINH VÔ NGHIỆM ---
        tab_details = QWidget()
        details_layout = QVBoxLayout(tab_details)
        details_layout.setContentsMargins(0, 6, 0, 0)
        self.txt_edge_flows = QTextEdit()
        self.txt_edge_flows.setObjectName("DetailsText")
        self.txt_edge_flows.setReadOnly(True)
        self.txt_edge_flows.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        details_layout.addWidget(self.txt_edge_flows)
        self.tab_visual.addTab(tab_details, "Chi tiết luồng && Chứng minh vô nghiệm")

        visual_layout.addWidget(self.tab_visual)
        right_layout.addWidget(visual_card, stretch=1)

        main_layout.addWidget(sidebar_scroll)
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

    def _fit_metrics_table_height(self, num_rows: int):
        """Điều chỉnh chiều cao bảng vừa khít số dòng kết quả để không thừa khoảng trống."""
        rows = max(1, min(num_rows, 4))
        header_h = max(34, self.table_metrics.horizontalHeader().sizeHint().height())
        row_h = 34
        self.table_metrics.setFixedHeight(header_h + rows * row_h + 6)
        self.table_metrics.updateGeometry()
        if self.table_metrics.parentWidget() is not None:
            self.table_metrics.parentWidget().updateGeometry()

    def _draw_empty_convergence(self):
        """Hiển thị trạng thái chờ thanh lịch trên biểu đồ hội tụ trước khi chạy."""
        ax = self.canvas_conv.ax
        ax.clear()
        ax.set_facecolor(THEME["cream_plot"])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5,
            0.53,
            "Chưa có dữ liệu hội tụ",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color=THEME["ink_primary"],
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.44,
            "Nhấn \"Chạy tối ưu\" ở bảng bên trái để so sánh tiến trình GA & WOA.",
            ha="center",
            va="center",
            fontsize=9.5,
            color=THEME["ink_secondary"],
            transform=ax.transAxes,
        )
        self.canvas_conv.draw()

    def _set_empty_details(self):
        self.txt_edge_flows.setHtml(
            f"<div style='color:{THEME['ink_secondary']}; padding:18px; text-align:center;'>"
            f"<div style='font-size:14px; font-weight:600; color:{THEME['ink_primary']}; margin-bottom:4px;'>"
            f"Chưa có kết quả luồng chi tiết</div>"
            f"<div>Sau khi chạy tối ưu, bảng phân bổ luồng từng cạnh và chứng minh lát cắt (nếu vô nghiệm) sẽ hiển thị tại đây.</div>"
            f"</div>"
        )

    def _on_scenario_selected(self, file_name: str):
        path = self.scenario_files.get(file_name)
        if not path:
            return
        try:
            self._stop_replay_timer()
            g = Graph.from_json(path)
            self.current_graph = g
            self.active_run_graph = None
            self.graph_layout_pos = self._compute_fixed_layout(g)
            self.last_results = []
            self.active_replay_result = None
            self.active_change_steps = []
            self.slider_replay.setEnabled(False)
            self.btn_replay_prev.setEnabled(False)
            self.btn_replay_play.setEnabled(False)
            self.btn_replay_next.setEnabled(False)
            self.lbl_replay_step.setText("Vòng: 0/0")
            self.lbl_replay_meta.setText("Chưa chạy")
            self.lbl_replay_meta.setToolTip("")
            self.lbl_run_status.setText("Sẵn sàng")
            self.combo_view_algo.clear()
            self.table_metrics.clearContents()
            self.table_metrics.setRowCount(1)
            self.table_metrics.setRowHeight(0, 34)
            self._fit_metrics_table_height(1)

            req_str = f"{g.required_flow:g}" if g.required_flow is not None else "Không yêu cầu"
            opt_str = _format_optimum(g.known_optimum)
            muted = THEME["ink_on_red_muted"]
            bright = THEME["ink_on_red"]
            accent = THEME["ice_blue"]
            self.lbl_graph_info.setText(
                f"<table cellspacing='2' cellpadding='1' width='100%'>"
                f"<tr><td style='color:{muted};'>Tên mạng</td>"
                f"<td align='right' style='color:{bright}; font-weight:600;'>{escape(g.name)}</td></tr>"
                f"<tr><td style='color:{muted};'>Quy mô · Tuyến</td>"
                f"<td align='right' style='color:{bright}; font-weight:600;'>"
                f"{g.num_nodes} đỉnh · {g.num_edges} cạnh &nbsp;|&nbsp; "
                f"<span style='color:{accent};'>{escape(g.source)} → {escape(g.sink)}</span></td></tr>"
                f"<tr><td style='color:{muted};'>Luồng yêu cầu</td>"
                f"<td align='right' style='color:{bright}; font-weight:600;'>{escape(req_str)}</td></tr>"
                f"<tr><td style='color:{muted};'>Mốc tối ưu</td>"
                f"<td align='right' style='color:{accent}; font-weight:600;'>{escape(opt_str)}</td></tr>"
                f"</table>"
            )
            zero_flows = np.zeros(g.num_edges, dtype=float)
            self._draw_network_graph(zero_flows, title=f"Cấu trúc mạng ban đầu — {g.name}")
            self._draw_empty_convergence()
            self._set_empty_details()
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

        self._stop_replay_timer()
        self.active_run_graph = self.current_graph
        self.active_run_mode = mode
        self._set_inputs_enabled(False)
        self.btn_run.setText("Đang chạy tối ưu...")
        self.lbl_run_status.setText("Đang tối ưu...")

        self.worker = MultiSolverWorker(solvers, max_iter=max_iter, max_evals=max_evals)
        self.worker.finished.connect(self._on_solvers_finished)
        self.worker.error.connect(self._on_solver_error)
        self.worker.start()

    def _on_solvers_finished(self, results: list[Result]):
        self._set_inputs_enabled(True)
        self.btn_run.setText("Chạy tối ưu   ↘")
        self.last_results = results

        graph = self.active_run_graph or self.current_graph
        mode = results[0].mode if results else self.active_run_mode
        proof = self._get_min_cut_proof(graph, mode, results)
        self.lbl_run_status.setText(f"Hoàn tất · {mode}")

        # 1. Cập nhật bảng số liệu kết quả
        self.table_metrics.setRowCount(len(results))
        self._fit_metrics_table_height(len(results))
        bold_font = QFont()
        bold_font.setBold(True)
        for row, res in enumerate(results):
            self.table_metrics.setRowHeight(row, 34)
            ev = res.best_eval
            if ev.feasible:
                status_str = "Hợp lệ"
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
            algo_upper = res.algorithm_name.upper()
            algo_color = (
                THEME["burgundy"]
                if "GA" in algo_upper
                else (THEME["slate_blue"] if "WOA" in algo_upper else THEME["ink_primary"])
            )
            for col, text in enumerate(row_vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 0:
                    item.setFont(bold_font)
                    item.setForeground(QColor(algo_color))
                elif col == 1:
                    item.setFont(bold_font)
                    if ev.feasible:
                        item.setForeground(QColor(THEME["success_text"]))
                        item.setBackground(QColor(THEME["success_bg"]))
                    else:
                        item.setForeground(QColor(THEME["burgundy_soft"]))
                        item.setBackground(QColor(THEME["burgundy_tint"]))
                elif col == 4:
                    item.setFont(bold_font)
                    item.setForeground(QColor(THEME["ink_primary"]))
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

    @staticmethod
    def _compute_change_steps(history_flows: list[np.ndarray]) -> list[int]:
        """Trả về danh sách các mốc vòng lặp có thay đổi nghiệm (luôn gồm mốc 0)."""
        if not history_flows:
            return []
        steps = [0]
        for idx in range(1, len(history_flows)):
            if not np.allclose(history_flows[idx], history_flows[idx - 1], atol=1e-6):
                steps.append(idx)
        return steps

    def _stop_replay_timer(self):
        if self.replay_timer.isActive():
            self.replay_timer.stop()
        if hasattr(self, "btn_replay_play"):
            self.btn_replay_play.setText("Phát")

    def _update_replay_nav_buttons(self, step_idx: int):
        """Bật/tắt các nút lùi, tiến, phát theo vị trí hiện tại trên các mốc thay đổi."""
        changes = self.active_change_steps
        has_changes = len(changes) > 1
        self.btn_replay_play.setEnabled(has_changes)
        if not has_changes:
            self.btn_replay_prev.setEnabled(False)
            self.btn_replay_next.setEnabled(False)
            return

        # Mốc thay đổi hiệu lực hiện tại (vòng gần nhất <= step_idx)
        cur_milestone = max((s for s in changes if s <= step_idx), default=changes[0])
        self.btn_replay_prev.setEnabled(cur_milestone > changes[0])
        self.btn_replay_next.setEnabled(any(s > step_idx for s in changes))

    def _on_replay_prev(self):
        self._stop_replay_timer()
        if len(self.active_change_steps) <= 1:
            return
        cur = self.slider_replay.value()
        cur_milestone = max((s for s in self.active_change_steps if s <= cur), default=0)
        prev_candidates = [s for s in self.active_change_steps if s < cur_milestone]
        if prev_candidates:
            self.slider_replay.setValue(prev_candidates[-1])

    def _on_replay_next(self):
        self._stop_replay_timer()
        if len(self.active_change_steps) <= 1:
            return
        cur = self.slider_replay.value()
        next_candidates = [s for s in self.active_change_steps if s > cur]
        if next_candidates:
            self.slider_replay.setValue(next_candidates[0])

    def _on_replay_toggle_play(self):
        if self.replay_timer.isActive():
            self._stop_replay_timer()
            return
        if len(self.active_change_steps) <= 1:
            return

        # Nếu đang ở hoặc vượt quá mốc hội tụ cuối thì quay về mốc 0 để phát lại từ đầu
        if self.slider_replay.value() >= self.active_change_steps[-1]:
            self.slider_replay.setValue(self.active_change_steps[0])

        num_steps = len(self.active_change_steps)
        interval_ms = 650 if num_steps <= 8 else (420 if num_steps <= 25 else 240)
        self.btn_replay_play.setText("Dừng")
        self.replay_timer.start(interval_ms)

    def _on_replay_timer_tick(self):
        if len(self.active_change_steps) <= 1:
            self._stop_replay_timer()
            return
        cur = self.slider_replay.value()
        next_candidates = [s for s in self.active_change_steps if s > cur]
        if not next_candidates:
            self._stop_replay_timer()
            return
        next_step = next_candidates[0]
        self.slider_replay.setValue(next_step)
        if next_step >= self.active_change_steps[-1]:
            self._stop_replay_timer()

    def _on_view_algo_changed(self, index: int):
        self._stop_replay_timer()
        if index < 0 or index >= len(self.last_results):
            return
        res = self.last_results[index]
        self.active_replay_result = res

        total_steps = len(res.history_flows)
        if total_steps > 0:
            self.active_change_steps = self._compute_change_steps(res.history_flows)
            num_improvements = len(self.active_change_steps) - 1
            last_change = self.active_change_steps[-1]
            if num_improvements == 0:
                self.lbl_replay_meta.setText("Hội tụ ngay vòng 0")
                self.lbl_replay_meta.setToolTip(
                    "Thuật toán đạt nghiệm tốt nhất ngay từ quần thể khởi tạo (vòng 0)."
                )
            else:
                self.lbl_replay_meta.setText(f"{num_improvements} lần đổi · Hội tụ @{last_change}")
                preview = ", ".join(str(s) for s in self.active_change_steps[:15])
                if len(self.active_change_steps) > 15:
                    preview += ", ..."
                self.lbl_replay_meta.setToolTip(f"Các vòng có thay đổi nghiệm: {preview}")

            self.slider_replay.blockSignals(True)
            self.slider_replay.setEnabled(True)
            self.slider_replay.setRange(0, total_steps - 1)
            self.slider_replay.setValue(total_steps - 1)
            self.slider_replay.blockSignals(False)
            self._on_replay_slider_changed(total_steps - 1)
        else:
            self.active_change_steps = []
            self.slider_replay.setEnabled(False)
            self.btn_replay_prev.setEnabled(False)
            self.btn_replay_play.setEnabled(False)
            self.btn_replay_next.setEnabled(False)
            self.lbl_replay_step.setText("Vòng: 0/0")
            self.lbl_replay_meta.setText("Không có lịch sử")
            self.lbl_replay_meta.setToolTip("")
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
            step_label = f"Khởi tạo 0/{max_step} (Evals: {evals_val})"
            title_step = f"Khởi tạo (0/{max_step})"
        else:
            step_label = f"Vòng {step_idx}/{max_step} (Evals: {evals_val})"
            title_step = f"Vòng {step_idx}/{max_step}"

        self.lbl_replay_step.setText(step_label)
        self._update_replay_nav_buttons(step_idx)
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
        ax.set_facecolor(THEME["cream_plot"])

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
        node_edge_colors = []
        dark_label_nodes = {}
        light_label_nodes = {}
        for n in g.nodes:
            if n == g.source:
                node_colors.append(THEME["slate_blue"])
                node_edge_colors.append("#1E3E56")
                light_label_nodes[n] = n
            elif n == g.sink:
                node_colors.append(THEME["burgundy"])
                node_edge_colors.append("#3A0805")
                light_label_nodes[n] = n
            else:
                node_colors.append(THEME["ice_blue"])
                node_edge_colors.append(THEME["slate_blue_soft"])
                dark_label_nodes[n] = n

        if g.num_nodes <= 12:
            node_size, font_size, arrow_scale = 760, 9.5, 1.0
        elif g.num_nodes <= 25:
            node_size, font_size, arrow_scale = 480, 8, 0.85
        else:
            node_size, font_size, arrow_scale = 260, 6.5, 0.65

        if closed_edges:
            nx.draw_networkx_edges(
                nx_g, pos, ax=ax, edgelist=closed_edges, node_size=node_size,
                edge_color=THEME["closed_edge"], style="dashed", width=1.25, arrows=True,
                arrowsize=int(14 * arrow_scale),
            )
        if active_edges:
            nx.draw_networkx_edges(
                nx_g, pos, ax=ax, edgelist=active_edges, node_size=node_size,
                edge_color=THEME["slate_blue"], style="solid", width=2.2, arrows=True,
                arrowsize=int(16 * arrow_scale),
            )
        if saturated_edges:
            nx.draw_networkx_edges(
                nx_g, pos, ax=ax, edgelist=saturated_edges, node_size=node_size,
                edge_color=THEME["burgundy_soft"], style="solid", width=2.9, arrows=True,
                arrowsize=int(18 * arrow_scale),
            )

        nx.draw_networkx_nodes(
            nx_g, pos, ax=ax, nodelist=g.nodes,
            node_color=node_colors, node_size=node_size,
            edgecolors=node_edge_colors, linewidths=1.8,
        )
        if dark_label_nodes:
            nx.draw_networkx_labels(
                nx_g, pos, ax=ax, labels=dark_label_nodes,
                font_size=font_size, font_weight="bold", font_color=THEME["ink_primary"],
            )
        if light_label_nodes:
            nx.draw_networkx_labels(
                nx_g, pos, ax=ax, labels=light_label_nodes,
                font_size=font_size, font_weight="bold", font_color=THEME["ink_on_red"],
            )

        if g.num_edges <= 30:
            nx.draw_networkx_edge_labels(
                nx_g,
                pos,
                ax=ax,
                edge_labels=edge_labels,
                font_size=7.3,
                font_color=THEME["ink_primary"],
                label_pos=0.53,
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor=THEME["cream_plot"],
                    edgecolor=THEME["border_warm"],
                    linewidth=0.7,
                    alpha=0.94,
                ),
            )
        elif title:
            title = f"{title}\n(Ẩn nhãn cạnh do mạng lớn — xem chi tiết tại tab 3)"

        ax.set_title(title, fontsize=10.5, fontweight="bold", color=THEME["ink_primary"], pad=10)
        ax.margins(0.10)
        ax.axis("off")
        self.canvas_network.fig.tight_layout()
        self.canvas_network.draw()

    def _draw_convergence_chart(self, results: list[Result]):
        ax = self.canvas_conv.ax
        ax.clear()
        ax.set_facecolor(THEME["cream_plot"])

        fallback_palette = [
            THEME["burgundy_soft"],
            THEME["slate_blue"],
            "#9C6644",
            "#4A7466",
        ]
        for idx, res in enumerate(results):
            x_axis = (
                res.history_evals
                if len(res.history_evals) == len(res.history)
                else list(range(1, len(res.history) + 1))
            )
            name_upper = res.algorithm_name.upper()
            if "GA" in name_upper:
                color = THEME["burgundy_soft"]
            elif "WOA" in name_upper:
                color = THEME["slate_blue"]
            else:
                color = fallback_palette[idx % len(fallback_palette)]

            markevery = max(1, len(x_axis) // 18) if len(x_axis) > 25 else 1
            ax.plot(
                x_axis,
                res.history,
                color=color,
                marker="o",
                markevery=markevery,
                markersize=4.5,
                markerfacecolor=color,
                markeredgecolor=THEME["cream_plot"],
                markeredgewidth=0.9,
                linewidth=2.3,
                label=res.algorithm_name,
            )

        mode_label = results[0].mode if results else self.active_run_mode
        ax.set_title(
            f"Đường cong hội tụ ({mode_label})",
            fontsize=11.5,
            fontweight="bold",
            color=THEME["ink_primary"],
            pad=12,
        )
        ax.set_xlabel("Số lượt gọi hàm đánh giá (Evaluations)", fontsize=9.5, color=THEME["ink_secondary"], labelpad=6)
        ax.set_ylabel("Best Fitness (Càng cao càng tốt)", fontsize=9.5, color=THEME["ink_secondary"], labelpad=6)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#C9BCB0")
        ax.spines["bottom"].set_color("#C9BCB0")
        ax.tick_params(colors=THEME["ink_secondary"], labelsize=9)
        ax.grid(True, linestyle="--", linewidth=0.8, color="#E3D7CA", alpha=0.85)

        legend = ax.legend(
            frameon=True,
            facecolor=THEME["cream_bg"],
            edgecolor=THEME["border_warm"],
            fontsize=9.5,
        )
        for text in legend.get_texts():
            text.set_color(THEME["ink_primary"])

        self.canvas_conv.fig.tight_layout()
        self.canvas_conv.draw()

    def _update_details_text(self, results: list[Result], proof: dict | None = None):
        graph = self.active_run_graph or self.current_graph
        if graph is None:
            return
        t = THEME
        blocks: list[str] = [
            f"<div style='font-family: \"Avenir Next\", \"Helvetica Neue\", \"Segoe UI\", sans-serif; "
            f"color:{t['ink_primary']}; font-size:12px;'>"
        ]

        if proof is not None:
            cut_edges_str = escape(", ".join(proof.get("cut_edges", [])))
            source_side_str = escape(", ".join(proof.get("source_side", [])))
            blocks.append(
                f"<table width='100%' cellspacing='0' cellpadding='10' "
                f"style='background:{t['burgundy_tint']}; border:1px solid #DFC2BE; border-collapse:collapse;'>"
                f"<tr><td style='border-left:4px solid {t['burgundy']};'>"
                f"<div style='font-size:13px; font-weight:700; color:{t['burgundy']};'>"
                f"CHỨNG MINH VÔ NGHIỆM (MIN-CUT PROOF)</div>"
                f"<p style='margin:6px 0 0 0; line-height:1.5;'>"
                f"• <b>Luồng yêu cầu (required_flow):</b> {proof['required_flow']:.2f}<br>"
                f"• <b>Sức chứa lát cắt cực tiểu (max_flow):</b> {proof['cut_capacity']:.2f}<br>"
                f"• <b>Thiếu hụt tối thiểu (shortfall):</b> {proof['shortfall']:.2f}<br>"
                f"• <b>Tập đỉnh phía nguồn (S):</b> {source_side_str}<br>"
                f"• <b>Các cạnh thuộc lát cắt:</b> {cut_edges_str}"
                f"</p></td></tr></table>"
                f"<p style='margin:8px 0;'></p>"
            )

        for idx, res in enumerate(results):
            ev = res.best_eval
            name_upper = res.algorithm_name.upper()
            header_bg = t["burgundy"] if "GA" in name_upper else (t["slate_blue"] if "WOA" in name_upper else "#5E534C")
            feas_color = t["success_text"] if ev.feasible else t["burgundy_soft"]
            feas_label = "Hợp lệ" if ev.feasible else "Chưa hợp lệ"

            if idx > 0:
                blocks.append("<p style='margin:12px 0;'></p>")

            blocks.append(
                f"<table width='100%' cellspacing='0' cellpadding='8' "
                f"style='background:{t['cream_surface']}; border:1px solid {t['border_warm']}; border-collapse:collapse;'>"
                f"<tr style='background:{header_bg}; color:{t['ink_on_red']};'>"
                f"<td colspan='4' style='font-weight:700; font-size:13px;'>"
                f"{escape(res.algorithm_name)} &nbsp;·&nbsp; {escape(res.mode)}</td></tr>"
                f"<tr style='background:{t['cream_bg']};'>"
                f"<td colspan='4' style='color:{t['ink_secondary']}; border-bottom:1px solid {t['border_warm']};'>"
                f"<b>Trạng thái:</b> <span style='color:{feas_color}; font-weight:700;'>{feas_label}</span>"
                f" &nbsp;|&nbsp; <b>Flow:</b> <span style='color:{t['ink_primary']};'>{ev.total_flow:.4f}</span>"
                f" &nbsp;|&nbsp; <b>Cost:</b> <span style='color:{t['ink_primary']};'>{ev.total_cost:.4f}</span>"
                f" &nbsp;|&nbsp; <b>Fitness:</b> <span style='color:{t['ink_primary']}; font-weight:700;'>{ev.fitness:.4f}</span>"
                f"</td></tr>"
            )

            if not ev.feasible and res.mode == "min_cost" and proof is None:
                blocks.append(
                    f"<tr style='background:{t['ice_blue_light']};'>"
                    f"<td colspan='4' style='color:{t['ink_primary']};'>"
                    f"<b>Ghi chú:</b> Bài toán vẫn khả thi (required_flow ≤ max_flow), "
                    f"thuật toán hiện thiếu {ev.shortfall:.4f} / thừa {ev.excess:.4f} "
                    f"đơn vị luồng — hãy thử tăng max_iter hoặc max_evals.</td></tr>"
                )

            blocks.append(
                f"<tr style='background:{t['cream_muted']}; color:{t['ink_secondary']}; font-size:11px;'>"
                f"<th align='left' style='padding:6px 8px;'>Cạnh</th>"
                f"<th align='right' style='padding:6px 8px;'>Luồng / Sức chứa</th>"
                f"<th align='right' style='padding:6px 8px;'>Chi phí đơn vị</th>"
                f"<th align='center' style='padding:6px 8px;'>Trạng thái</th>"
                f"</tr>"
            )
            for edge, f_val in zip(graph.edges, res.best_flows):
                if f_val >= edge.capacity - 1e-6 and f_val > 0:
                    st_text, st_bg, st_fg = "BÃO HÒA", t["burgundy_tint"], t["burgundy_soft"]
                elif f_val <= 1e-6:
                    st_text, st_bg, st_fg = "ĐÓNG", t["cream_muted"], t["ink_secondary"]
                else:
                    st_text, st_bg, st_fg = "HOẠT ĐỘNG", t["ice_blue_light"], t["slate_blue"]
                blocks.append(
                    f"<tr>"
                    f"<td style='border-top:1px solid #EFE5D9;'><b>{escape(edge.u)} → {escape(edge.v)}</b></td>"
                    f"<td align='right' style='border-top:1px solid #EFE5D9;'>{f_val:.2f} / {edge.capacity:.2f}</td>"
                    f"<td align='right' style='border-top:1px solid #EFE5D9;'>{edge.cost:g}</td>"
                    f"<td align='center' style='border-top:1px solid #EFE5D9;'>"
                    f"<span style='background:{st_bg}; color:{st_fg}; padding:2px 8px; "
                    f"font-size:10.5px; font-weight:700;'>&nbsp;{st_text}&nbsp;</span></td>"
                    f"</tr>"
                )
            blocks.append("</table>")

        blocks.append("</div>")
        self.txt_edge_flows.setHtml("".join(blocks))

    def _on_solver_error(self, error_msg: str):
        self._set_inputs_enabled(True)
        self.btn_run.setText("Chạy tối ưu   ↘")
        self.lbl_run_status.setText("Gặp sự cố")
        QMessageBox.critical(self, "Lỗi thực thi", f"Thuật toán gặp sự cố:\n{error_msg}")

    def closeEvent(self, event):
        """Dừng và chờ luồng nền kết thúc an toàn khi người dùng đóng cửa sổ."""
        self._stop_replay_timer()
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
    app.setStyle("Fusion")
    app.setStyleSheet(build_stylesheet())
    window = NetworkFlowMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()