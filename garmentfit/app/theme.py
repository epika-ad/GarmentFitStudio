"""Look of GarmentFit Studio: colours, the style sheet and line icons (drawn from SVG at runtime, no image files)."""
from __future__ import annotations

from PySide6 import QtCore, QtGui

C = dict(bg="#0e1014", panel="#14171d", card="#1a1e26", card2="#20252e", line="#2a303b", line2="#363d4a", text="#e8ebf1", muted="#8b93a3",
         dim="#5d6575", accent="#7c9cff", accent2="#9db4ff", ok="#4fd18b", warn="#ffb547", bad="#ff6464", sel="#26304a")

QSS = """
* {{ font-family: "Segoe UI Variable Text", "Segoe UI", sans-serif; font-size: 13px; color: {text}; }}
QMainWindow, QWidget#Root {{ background: {bg}; }}
QWidget {{ background: transparent; }}
QDialog, QMessageBox, QInputDialog, QFileDialog {{ background: {bg}; }}
QToolTip {{ background: {card2}; color: {text}; border: 1px solid {line2}; padding: 6px 8px; border-radius: 6px; }}
QFrame#Nav {{ background: {panel}; border-right: 1px solid {line}; }}
QFrame#SidePanel {{ background: {panel}; border-left: 1px solid {line}; }}
QFrame#Card {{ background: {card}; border: 1px solid {line}; border-radius: 12px; }}
QFrame#Tile {{ background: {card}; border: 1px solid {line}; border-radius: 14px; }}
QFrame#Tile:hover {{ border: 1px solid {accent}; background: {card2}; }}
QLabel#AppName {{ font-size: 15px; font-weight: 700; letter-spacing: 0.3px; }}
QLabel#AppSub {{ color: {muted}; font-size: 11px; }}
QLabel#H1 {{ font-size: 24px; font-weight: 700; }}
QLabel#H2 {{ font-size: 16px; font-weight: 650; }}
QLabel#Muted, QLabel#Hint {{ color: {muted}; }}
QLabel#Hint {{ font-size: 14px; }}
QLabel#SectionLabel {{ color: {dim}; font-size: 11px; font-weight: 700; letter-spacing: 1.2px; padding-top: 6px; }}
QLabel#Toast {{ background: rgba(20,23,29,0.92); border: 1px solid {line2}; border-radius: 8px; padding: 8px 12px; }}
QLabel#Pill {{ background: {card2}; border: 1px solid {line2}; border-radius: 10px; padding: 2px 9px; color: {muted}; font-size: 11px; }}
QLabel#PillOk {{ background: rgba(79,209,139,0.14); border: 1px solid rgba(79,209,139,0.45); border-radius: 10px; padding: 2px 9px; color: {ok}; font-size: 11px; }}
QLabel#PillBad {{ background: rgba(255,100,100,0.14); border: 1px solid rgba(255,100,100,0.45); border-radius: 10px; padding: 2px 9px; color: {bad}; font-size: 11px; }}
QLabel#PillWarn {{ background: rgba(255,181,71,0.14); border: 1px solid rgba(255,181,71,0.45); border-radius: 10px; padding: 2px 9px; color: {warn}; font-size: 11px; }}
QPushButton {{ background: {card2}; border: 1px solid {line2}; border-radius: 8px; padding: 7px 13px; }}
QPushButton:hover {{ background: #2a303b; border-color: #4a5262; }}
QPushButton:pressed {{ background: #232833; }}
QPushButton:disabled {{ color: {dim}; border-color: {line}; }}
QPushButton:checked {{ background: {sel}; border-color: {accent}; }}
QPushButton#Primary {{ background: {accent}; color: #0b0d12; border: none; font-weight: 700; padding: 9px 18px; }}
QPushButton#Primary:hover {{ background: {accent2}; }}
QPushButton#Primary:disabled {{ background: #3a4256; color: #7d8496; }}
QPushButton#Ghost {{ background: transparent; border: 1px solid transparent; color: {muted}; }}
QPushButton#Ghost:hover {{ background: {card2}; color: {text}; }}
QPushButton#NavBtn {{ background: transparent; border: none; border-radius: 9px; padding: 9px 12px; text-align: left; color: {muted}; font-weight: 600; }}
QPushButton#NavBtn:hover {{ background: {card}; color: {text}; }}
QPushButton#NavBtn:checked {{ background: {sel}; color: {text}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit, QListWidget, QTableWidget, QTreeWidget, QTextBrowser {{
    background: {panel}; border: 1px solid {line2}; border-radius: 8px; padding: 5px 8px; selection-background-color: {sel}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {{ border-color: {accent}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {card}; border: 1px solid {line2}; selection-background-color: {sel}; outline: none; padding: 4px; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 16px; border: none; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {line2}; background: {panel}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; image: url(:/gf/check.svg); }}
QListWidget::item, QTreeWidget::item {{ padding: 5px 4px; border-radius: 6px; }}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected {{ background: {sel}; color: {text}; }}
QHeaderView::section {{ background: {card}; color: {muted}; border: none; border-bottom: 1px solid {line}; padding: 6px; font-weight: 600; }}
QTableWidget {{ gridline-color: {line}; }}
QTabWidget::pane {{ border: 1px solid {line}; border-radius: 10px; top: -1px; background: {card}; }}
QTabBar::tab {{ background: transparent; color: {muted}; padding: 8px 14px; margin-right: 2px; border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {text}; border-bottom: 2px solid {accent}; }}
QTabBar::tab:hover {{ color: {text}; }}
QProgressBar {{ background: {panel}; border: 1px solid {line}; border-radius: 6px; height: 10px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {accent}, stop:1 #a98bff); border-radius: 5px; }}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {line2}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #4a5262; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {line2}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QSlider::groove:horizontal {{ height: 4px; background: {line2}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {accent}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QGroupBox {{ border: 1px solid {line}; border-radius: 10px; margin-top: 14px; padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {muted}; font-weight: 600; }}
QSplitter::handle {{ background: {line}; }}
QStatusBar {{ background: {panel}; border-top: 1px solid {line}; color: {muted}; }}
QMenu {{ background: {card}; border: 1px solid {line2}; padding: 4px; border-radius: 8px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 5px; }}
QMenu::item:selected {{ background: {sel}; }}
""".format(**C)

# 24x24 line icons (stroke = currentColor, replaced at render time)
_S = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{p}</svg>'
ICONS = {
    "home": '<path d="M3 11l9-7 9 7"/><path d="M5 10v10h5v-6h4v6h5V10"/>',
    "shirt": '<path d="M8 3l-5 3 2 5 3-1v11h8V10l3 1 2-5-5-3c-1 2-2.4 3-4 3S9 5 8 3z"/>',
    "suit": '<path d="M8 3l4 6 4-6"/><path d="M8 3L4 6v15h16V6l-4-3"/><path d="M12 9v12"/><path d="M9 13h1M14 13h1"/>',
    "hat": '<path d="M7 16c0-6 2-10 5-10s5 4 5 10"/><path d="M3 17c3 2 15 2 18 0"/><path d="M7 13c3 1 7 1 10 0"/>',
    "shoe": '<path d="M3 17V8h5l2 4 7 2c2 .5 4 1.5 4 3v1H3z"/><path d="M3 20h18"/><path d="M9 12l-1 2M12 13l-1 2"/>',
    "mask": '<circle cx="12" cy="5" r="2.5"/><path d="M8 21l1-9-3-3 3-1h6l3 1-3 3 1 9"/><path d="M9.5 14h5" stroke-dasharray="1.5 1.8"/>',
    "queue": '<rect x="3" y="4" width="18" height="4" rx="1.5"/><rect x="3" y="10" width="18" height="4" rx="1.5"/><rect x="3" y="16" width="11" height="4" rx="1.5"/>',
    "cube": '<path d="M12 2l9 5v10l-9 5-9-5V7z"/><path d="M12 12l9-5M12 12L3 7M12 12v10"/>',
    "people": '<circle cx="9" cy="8" r="3.2"/><path d="M3 20c0-3.5 2.7-6 6-6s6 2.5 6 6"/><circle cx="17" cy="9" r="2.5"/><path d="M16 14.2c2.8.2 5 2.4 5 5.3"/>',
    "gear": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M4.9 19.1L7 17M17 7l2.1-2.1"/>',
    "play": '<path d="M7 4l13 8-13 8z"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "folder": '<path d="M3 6a2 2 0 012-2h4l2 2h8a2 2 0 012 2v10a2 2 0 01-2 2H5a2 2 0 01-2-2z"/>',
    "unreal": '<circle cx="12" cy="12" r="9"/><path d="M9 16V9.5c0-1 1-1.5 1.8-.9L12 9.5V16M12 9.5l2-1.3c.8-.5 1.8 0 1.8 1V15"/>',
    "check": '<path d="M5 12l5 5 9-10"/>',
    "x": '<path d="M6 6l12 12M18 6L6 18"/>',
    "doc": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M9 12h6M9 16h6"/>',
    "spark": '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z"/>',
    "refresh": '<path d="M20 11a8 8 0 10-2.3 5.7"/><path d="M20 4v7h-7"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3M6 7l1 14h10l1-14"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    "camera": '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
}


def icon(name, color=None, size=24) -> QtGui.QIcon:
    from PySide6.QtSvg import QSvgRenderer
    ic = QtGui.QIcon()
    for mode, col in ((QtGui.QIcon.Normal, color or C["muted"]), (QtGui.QIcon.Active, C["text"]), (QtGui.QIcon.Selected, C["text"]),
                      (QtGui.QIcon.Disabled, C["dim"])):
        svg = _S.format(c=col, p=ICONS[name]).encode()
        r = QSvgRenderer(QtCore.QByteArray(svg))
        for s in (size, size * 2):
            pm = QtGui.QPixmap(s, s); pm.fill(QtCore.Qt.transparent)
            p = QtGui.QPainter(pm); p.setRenderHint(QtGui.QPainter.Antialiasing); r.render(p); p.end()
            ic.addPixmap(pm, mode, QtGui.QIcon.Off); ic.addPixmap(pm, mode, QtGui.QIcon.On)
    return ic


def app_icon() -> QtGui.QIcon:
    """The app's logo: a hanger over a gradient tile."""
    ic = QtGui.QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(logo_pixmap(s))
    return ic


def logo_pixmap(s) -> QtGui.QPixmap:
    pm = QtGui.QPixmap(s, s); pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm); p.setRenderHint(QtGui.QPainter.Antialiasing)
    g = QtGui.QLinearGradient(0, 0, s, s); g.setColorAt(0, QtGui.QColor("#7c9cff")); g.setColorAt(1, QtGui.QColor("#b07cff"))
    p.setBrush(g); p.setPen(QtCore.Qt.NoPen); p.drawRoundedRect(QtCore.QRectF(0, 0, s, s), s * 0.22, s * 0.22)
    pen = QtGui.QPen(QtGui.QColor("#0d1018")); pen.setWidthF(max(1.2, s * 0.075)); pen.setCapStyle(QtCore.Qt.RoundCap); pen.setJoinStyle(QtCore.Qt.RoundJoin)
    p.setPen(pen); p.setBrush(QtCore.Qt.NoBrush)
    path = QtGui.QPainterPath()
    path.moveTo(s * 0.43, s * 0.30); path.cubicTo(s * 0.43, s * 0.20, s * 0.57, s * 0.20, s * 0.57, s * 0.30)
    path.cubicTo(s * 0.57, s * 0.36, s * 0.50, s * 0.37, s * 0.50, s * 0.43)
    path.lineTo(s * 0.18, s * 0.66); path.lineTo(s * 0.82, s * 0.66); path.lineTo(s * 0.50, s * 0.43)
    p.drawPath(path)
    p.end()
    return pm


def register_resources():
    """Small images used from the style sheet (checkbox tick)."""
    import os
    import tempfile
    d = os.path.join(tempfile.gettempdir(), "garmentfit_ui"); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, "check.svg")
    open(f, "w").write(_S.format(c="#0b0d12", p=ICONS["check"]).replace('stroke-width="1.7"', 'stroke-width="3"'))
    return QSS.replace(":/gf/check.svg", f.replace("\\", "/"))
