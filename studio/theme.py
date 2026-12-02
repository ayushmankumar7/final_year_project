"""Colours and the Qt stylesheet for the dark theme."""
from pathlib import Path

CHEVRON = (Path(__file__).resolve().parent / "assets" / "chevron.svg").as_posix()

BG = "#0d0f14"
PANEL = "#141821"
CARD = "#1a1f2b"
CARD_HI = "#222838"
BORDER = "#2a3142"
CANVAS = "#080a0e"
TEXT = "#e8ebf2"
MUTED = "#8a93a8"
ACCENT = "#22d3ee"      # FSRCNN
ACCENT_2 = "#8b5cf6"    # brand
BASE = "#f59e0b"        # baseline (bicubic etc.)
GOOD = "#34d399"
BAD = "#f87171"

FONT = "Segoe UI"

STYLESHEET = f"""
* {{ font-family: "{FONT}", "Inter", "Helvetica Neue", Arial; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QWidget#sidebar, QWidget#statsbar {{ background: {PANEL}; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; }}
QLabel {{ background: transparent; }}
QLabel#brand {{ font-size: 15pt; font-weight: 700; }}
QLabel#brandSub {{ color: {MUTED}; font-size: 8.5pt; }}
QLabel#section {{ color: {MUTED}; font-size: 8pt; font-weight: 700; letter-spacing: 1px; padding-top: 6px; }}
QLabel#cardTitle {{ color: {MUTED}; font-size: 7.5pt; font-weight: 700; letter-spacing: 1px; }}
QLabel#bigValue {{ font-size: 24pt; font-weight: 700; }}
QLabel#value {{ font-size: 15pt; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; font-size: 8.5pt; }}
QLabel#hint {{ color: {MUTED}; font-size: 8.5pt; }}
QLabel#chip {{ background: {CARD_HI}; border: 1px solid {BORDER}; border-radius: 10px; padding: 3px 10px;
               color: {MUTED}; font-size: 8.5pt; }}

QComboBox, QSpinBox, QLineEdit {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 10px; min-height: 18px; }}
QComboBox:hover, QSpinBox:hover {{ border-color: #3a4358; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url("{CHEVRON}"); width: 12px; height: 8px; margin-right: 10px; }}
QComboBox QAbstractItemView {{ background: {CARD}; border: 1px solid {BORDER}; selection-background-color: {CARD_HI};
                               outline: none; padding: 4px; }}

QPushButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 7px 14px; }}
QPushButton:hover {{ background: {CARD_HI}; border-color: #3a4358; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled {{ color: #566074; border-color: #222838; }}
QPushButton#primary {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT_2}, stop:1 #6d4ee6);
                       border: none; font-weight: 600; }}
QPushButton#primary:hover {{ background: #9b72ff; }}
QPushButton#record[recording="true"] {{ background: {BAD}; border: none; color: #1a0606; font-weight: 700; }}
QPushButton#icon {{ padding: 6px 10px; min-width: 18px; }}
QPushButton#seg {{ border-radius: 0; padding: 6px 14px; background: {CARD}; color: {MUTED}; }}
QPushButton#seg[pos="first"] {{ border-top-left-radius: 8px; border-bottom-left-radius: 8px; }}
QPushButton#seg[pos="last"] {{ border-top-right-radius: 8px; border-bottom-right-radius: 8px; }}
QPushButton#seg:checked {{ background: {CARD_HI}; color: {TEXT}; border-color: {ACCENT_2}; }}
QPushButton#tab {{ border: none; background: transparent; color: {MUTED}; font-weight: 600; padding: 8px 14px;
                   border-bottom: 2px solid transparent; border-radius: 0; }}
QPushButton#tab:checked {{ color: {TEXT}; border-bottom: 2px solid {ACCENT_2}; }}

QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT_2}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}

QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 5px; border: 1px solid {BORDER}; background: {CARD}; }}
QCheckBox::indicator:checked {{ background: {ACCENT_2}; border-color: {ACCENT_2}; }}

QProgressBar {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px; height: 10px; text-align: center;
                color: transparent; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT_2}, stop:1 {ACCENT});
                       border-radius: 6px; }}

QTableWidget {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; gridline-color: {BORDER};
                alternate-background-color: #1d2230; }}
QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
                        padding: 6px; font-size: 8.5pt; font-weight: 700; }}
QTableCornerButton::section {{ background: {PANEL}; border: none; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 30px; }}
QToolTip {{ background: {CARD_HI}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
QMessageBox {{ background: {PANEL}; }}
"""
