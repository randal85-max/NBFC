"""Reusable PySide6 widgets and dark theme."""
from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QFrame, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QHBoxLayout, QWidget, QSizePolicy)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

NAVY, PANEL, ACCENT, TEXT, MUTED = "#0F1B2D", "#16263D", "#2E86DE", "#E8EEF6", "#8FA3BF"

QSS = f"""
* {{ font-family: 'Segoe UI', 'Inter', 'DejaVu Sans'; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QWidget#page, QDialog {{ background: {NAVY}; }}
QWidget#sidebar {{ background: #0A1424; }}
QPushButton#nav {{ text-align: left; padding: 9px 14px; border: none; border-radius: 6px; background: transparent; color: {MUTED}; }}
QPushButton#nav:hover {{ background: #15233A; color: {TEXT}; }}
QPushButton#nav:checked {{ background: {ACCENT}; color: white; font-weight: 600; }}
QPushButton {{ background: {ACCENT}; border: none; border-radius: 5px; padding: 7px 14px; color: white; }}
QPushButton:hover {{ background: #4A9AE8; }} QPushButton:disabled {{ background: #34445C; color: #7B8CA6; }}
QFrame#card {{ background: {PANEL}; border-radius: 10px; border: 1px solid #22344F; }}
QLabel#kpi {{ font-size: 18pt; font-weight: 700; }} QLabel#kpisub {{ color: {MUTED}; font-size: 9pt; }}
QLabel#h1 {{ font-size: 16pt; font-weight: 700; }} QLabel#banner {{ color: #F5B041; font-size: 9pt; }}
QTableWidget {{ background: {PANEL}; gridline-color: #22344F; alternate-background-color: #1A2D49; border: 1px solid #22344F; }}
QHeaderView::section {{ background: #1F3556; padding: 5px; border: none; font-weight: 600; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {{ background: #0C1727; border: 1px solid #2B4166; border-radius: 4px; padding: 4px; }}
QTabWidget::pane {{ border: 1px solid #22344F; }} QTabBar::tab {{ padding: 7px 14px; background: #12213A; }} QTabBar::tab:selected {{ background: {ACCENT}; }}
QProgressBar {{ border: 1px solid #2B4166; border-radius: 4px; text-align: center; }} QProgressBar::chunk {{ background: {ACCENT}; }}
QStatusBar {{ background: #0A1424; color: {MUTED}; }}
QScrollArea {{ border: none; }}
"""


class KPICard(QFrame):
    def __init__(self, title: str, value: str = "-", sub: str = ""):
        super().__init__()
        self.setObjectName("card")
        self.setMinimumSize(150, 84)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        v = QVBoxLayout(self)
        self.t, self.v, self.s = QLabel(title), QLabel(value), QLabel(sub)
        self.v.setObjectName("kpi"); self.s.setObjectName("kpisub"); self.t.setObjectName("kpisub")
        for w in (self.t, self.v, self.s):
            v.addWidget(w)

    def set(self, value, sub=""):
        self.v.setText(value); self.s.setText(sub)


def fmt(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, float):
        return f"{v:,.2f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def fill_table(tb: QTableWidget, df: pd.DataFrame, max_rows: int = 3000, color_col: str | None = None):
    d = df.reset_index() if (df.index.name is not None or isinstance(df.index, pd.MultiIndex)) else df
    d = d.head(max_rows)
    tb.clear()
    tb.setColumnCount(len(d.columns)); tb.setRowCount(len(d))
    tb.setHorizontalHeaderLabels([str(c) for c in d.columns])
    tb.setAlternatingRowColors(True)
    tb.setEditTriggers(QTableWidget.NoEditTriggers)
    tb.setSelectionBehavior(QTableWidget.SelectRows)
    for i, row in enumerate(d.itertuples(index=False)):
        for j, v in enumerate(row):
            it = QTableWidgetItem(fmt(v))
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if color_col and d.columns[j] == color_col:
                col = {"Low": "#1E8449", "Medium": "#B7950B", "High": "#CA6F1E", "Critical": "#B03A2E"}.get(str(v))
                if col:
                    it.setBackground(QColor(col))
            tb.setItem(i, j, it)
    tb.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    tb.resizeColumnsToContents()
    for j in range(tb.columnCount()):
        tb.setColumnWidth(j, min(max(tb.columnWidth(j), 70), 320))
    tb.horizontalHeader().setStretchLastSection(True)
    tb.verticalHeader().setVisible(False)


def make_table() -> QTableWidget:
    t = QTableWidget()
    t.setMinimumHeight(140)
    return t


class Chart(FigureCanvasQTAgg):
    def __init__(self, w=5, h=3):
        self.fig = Figure(figsize=(w, h), dpi=72, facecolor=PANEL)
        super().__init__(self.fig)
        self.setFixedHeight(290)

    def draw_bars(self, series: pd.Series, title: str, color="#2E86DE", horizontal=False):
        self.fig.clear()
        ax = self.fig.add_subplot(111, facecolor=PANEL)
        (ax.barh if horizontal else ax.bar)([str(i) for i in series.index], series.values, color=color)
        ax.set_title(title, color=TEXT, fontsize=10)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ax.spines.values():
            s.set_color("#2B4166")
        if not horizontal:
            for l in ax.get_xticklabels():
                l.set_rotation(30); l.set_ha("right")
        self.fig.tight_layout(); self.draw()

    def draw_heat(self, df: pd.DataFrame, title: str):
        self.fig.clear()
        ax = self.fig.add_subplot(111, facecolor=PANEL)
        im = ax.imshow(df.values, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(df.columns)), [str(c) for c in df.columns], color=MUTED, fontsize=8, rotation=30, ha="right")
        ax.set_yticks(range(len(df.index)), [str(c) for c in df.index], color=MUTED, fontsize=8)
        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                ax.text(j, i, f"{df.values[i, j]:.0f}", ha="center", va="center", fontsize=7, color="black")
        ax.set_title(title, color=TEXT, fontsize=10)
        self.fig.tight_layout(); self.draw()

    def draw_lines(self, df: pd.DataFrame, title: str):
        self.fig.clear()
        ax = self.fig.add_subplot(111, facecolor=PANEL)
        for c in df.columns:
            ax.plot(df.index, df[c], marker="o", label=str(c))
        ax.legend(fontsize=8, facecolor=PANEL, labelcolor=TEXT)
        ax.set_title(title, color=TEXT, fontsize=10); ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(alpha=.2)
        self.fig.tight_layout(); self.draw()


def header(title: str, banner: str = "") -> QWidget:
    w = QWidget(); l = QVBoxLayout(w); l.setContentsMargins(0, 0, 0, 4)
    h = QLabel(title); h.setObjectName("h1"); l.addWidget(h)
    if banner:
        b = QLabel(banner); b.setObjectName("banner"); b.setWordWrap(True); l.addWidget(b)
    return w
