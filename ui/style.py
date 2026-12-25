"""
ui/style.py — EstateLens visual theme: design tokens, Qt palette and stylesheet.

Contains ONLY colours, fonts and a Qt stylesheet (QSS). Zero processing logic
lives here. Nothing in this file touches ChromaRaw, LumaMerge, TrueVertical,
AeroSwap, SceneSense, ToneSync, EchoLearn, IronCore, or DataShield.

Look: black ground, light text, thin lines, 2 px corners. The only accent colour marks
the steps that use AI. Text colours meet WCAG AA contrast (4.5:1); tests/test_ui_widgets.py checks.

Usage (already wired into main_window.py):
    from ui.style import apply_theme
    app = QApplication(sys.argv)
    apply_theme(app)
"""

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"


class T:
    """Design tokens. Use these names, never raw hex, in widget code."""

    # One black ground; areas are separated by lines, not by shades.
    CANVAS = APP = PANEL = "#000000"
    RAISED = "#000000"         # buttons and inputs: black with a line around them
    HOVER = "#1C1C1C"
    PRESSED = "#2A2A2A"
    BORDER = BORDER_STRONG = "#333333"

    TEXT = "#F2F2F2"
    TEXT_2 = TEXT_3 = "#A8A8A8"
    TEXT_OFF = "#6A6A6A"       # disabled controls only (exempt from contrast rules)

    AI = "#9CC9F2"             # the one accent: only for the "AI" label

    # The main button, keyboard focus and selection are white.
    ACCENT = "#FFFFFF"
    ACCENT_HOVER = "#E2E2E2"
    ACCENT_PRESSED = "#C8C8C8"
    ACCENT_INK = "#000000"     # text and icons on ACCENT
    ACCENT_TEXT = "#F2F2F2"
    ACCENT_SOFT = "#1C1C1C"    # ground of a selected item

    # Finished is plain text; only a problem gets a muted colour, always beside words.
    SUCCESS = "#F2F2F2"
    WARNING = "#D9B38C"
    DANGER = "#E58F8F"
    SUCCESS_SOFT = WARNING_SOFT = DANGER_SOFT = "#000000"

    # Archivo ships in ui/assets/fonts with its licence.
    FONT_FAMILIES = ["Archivo", "Segoe UI Variable Text", "Segoe UI", "Arial"]
    FONT_DISPLAY = FONT_LABEL = FONT_FAMILIES
    FONT_PX = 13               # 13 px body, 12 px secondary

    RADIUS = RADIUS_LG = 2


def label_font(px=11, base=None):
    """Small labels: captions and module names."""
    font = QFont(base) if base is not None else QFont()
    font.setFamilies(T.FONT_LABEL)
    font.setPixelSize(px)
    return font


def display_font(px, weight=QFont.DemiBold, base=None):
    """The heading face."""
    font = QFont(base) if base is not None else QFont()
    font.setFamilies(T.FONT_DISPLAY)
    font.setPixelSize(px)
    font.setWeight(weight)
    return font


_QSS = f"""
/* ---------- Base ---------- */
QMainWindow, QWidget {{
    background-color: {T.PANEL};
    color: {T.TEXT};
    font-family: {", ".join(f'"{name}"' for name in T.FONT_FAMILIES)};   /* lists and menus have their own font on Windows */
    font-size: {T.FONT_PX}px;
}}

QToolTip {{
    background-color: {T.RAISED};
    color: {T.TEXT};
    border: 1px solid {T.BORDER_STRONG};
    border-radius: {T.RADIUS}px;
    padding: 6px 8px;
}}

/* ---------- Top bar and step strip ---------- */
#AppHeader, #StepStrip {{ border-bottom: 1px solid {T.BORDER}; }}
#AppHeader QLabel {{ background: transparent; }}
#AppTitleLabel, #ShootLabel, #StepTitle {{ font-size: 16px; font-weight: 600; }}
#StartTitle {{ font-size: 22px; font-weight: 600; }}
#StartLine {{ color: {T.TEXT_2}; font-size: 13px; }}
#CountLabel {{ color: {T.TEXT_2}; font-size: 12px; }}
#StepTitle {{ font-size: 18px; }}
#AiLabel {{ color: {T.AI}; font-size: 14px; font-weight: 600; }}
#FactName, #ModuleLabel {{ color: {T.TEXT_2}; font-size: 12px; }}
#FactValue {{ font-size: 12px; }}

/* ---------- Side panels ---------- */
#Sidebar, #Inspector, #InspectorBody, #ViewerPanel {{
    background-color: {T.PANEL};
}}
QScrollArea#Inspector {{ border: none; }}

QLabel#SectionTitle {{
    color: {T.TEXT};
    font-size: 13px;
    font-weight: 600;
    padding: 0px;
}}
QLabel#FieldLabel {{
    color: {T.TEXT_2};
    font-size: 12px;
    font-weight: 500;
}}
QLabel#PathLabel {{
    color: {T.TEXT};
    background-color: {T.CANVAS};
    border: 1px solid {T.BORDER};
    border-radius: {T.RADIUS}px;
    padding: 6px 8px;
    font-size: 12px;
}}
QLabel#HelpText {{
    color: {T.TEXT_3};
    font-size: 12px;
}}
QLabel#WarningText {{
    color: {T.WARNING};
    font-size: 12px;
}}
QLabel#ValueLabel {{
    color: {T.ACCENT_TEXT};
    font-size: 12px;
    font-weight: 600;
}}
QFrame#Divider {{
    background-color: {T.BORDER};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}

/* ---------- Bracket list (rows are drawn by BracketDelegate) ---------- */
QListWidget#BracketList {{
    background-color: {T.PANEL};
    border: none;
    outline: none;
}}

/* ---------- Viewer ---------- */
QLabel#PreviewImageLabel {{
    background-color: {T.CANVAS};
    border: 1px solid {T.BORDER};
    border-radius: {T.RADIUS_LG}px;
    color: {T.TEXT_3};
}}
QLabel#PaneCaption {{
    color: {T.TEXT_2};
    font-size: 12px;
    font-weight: 600;
    padding: 0px 4px 8px 4px;
}}
QLabel#PreviewCaptionLabel {{
    color: {T.TEXT_2};
    font-size: 12px;
}}

/* ---------- Status bar ---------- */
#StatusBar {{
    background-color: {T.APP};
    border-top: 1px solid {T.BORDER};
}}
#StatusBar QLabel {{ background: transparent; }}
QLabel#StatusLabel {{
    color: {T.TEXT_2};
    font-size: 12px;
}}
QLabel#ProgressLabel {{
    color: {T.TEXT_3};
    font-size: 12px;
}}

/* ---------- Splitter ---------- */
QSplitter#MainSplitter::handle {{
    background-color: {T.BORDER};
}}
QSplitter#MainSplitter::handle:hover {{
    background-color: {T.ACCENT_PRESSED};
}}

/* ---------- Buttons ---------- */
QPushButton {{
    background-color: {T.RAISED};
    color: {T.TEXT};
    border: 1px solid {T.BORDER_STRONG};
    border-radius: {T.RADIUS}px;
    padding: 6px 12px;
    min-height: 18px;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton:hover {{ background-color: {T.HOVER}; }}
QPushButton:pressed {{ background-color: {T.PRESSED}; }}
QPushButton:focus {{ border: 1px solid {T.ACCENT_TEXT}; }}
QPushButton:disabled {{
    background-color: transparent;
    color: {T.TEXT_OFF};
    border: 1px solid {T.BORDER};
}}
QPushButton[role="choice"] {{ padding: 6px 4px; }}
QPushButton[role="choice"]:checked {{ background: {T.TEXT}; color: {T.CANVAS}; border-color: {T.TEXT}; }}
QPushButton[role="choice"]:checked:disabled {{ background: {T.BORDER}; color: {T.TEXT_2}; border-color: {T.BORDER}; }}
QPushButton[role="tool"] {{
    text-align: left;
    padding: 7px 10px;
}}

QPushButton#PrimaryButton {{
    background-color: {T.ACCENT};
    color: {T.ACCENT_INK};
    border: 1px solid {T.ACCENT};
    font-weight: 600;
    font-size: 13px;
    padding: 7px 18px;
}}
QPushButton#PrimaryButton:hover {{ background-color: {T.ACCENT_HOVER}; border-color: {T.ACCENT_HOVER}; }}
QPushButton#PrimaryButton:pressed {{ background-color: {T.ACCENT_PRESSED}; border-color: {T.ACCENT_PRESSED}; }}
QPushButton#PrimaryButton:focus {{ border: 1px solid {T.TEXT}; }}
QPushButton#PrimaryButton:disabled {{
    background-color: {T.RAISED};
    color: {T.TEXT_OFF};
    border: 1px solid {T.BORDER};
}}
/* ---------- Spin box ---------- */
QSpinBox {{
    background-color: {T.RAISED};
    color: {T.TEXT};
    border: 1px solid {T.BORDER_STRONG};
    border-radius: {T.RADIUS}px;
    padding: 5px 8px;
    min-height: 20px;
    selection-background-color: {T.ACCENT};
}}
QSpinBox:focus {{ border: 1px solid {T.ACCENT_TEXT}; }}
QSpinBox:disabled {{ color: {T.TEXT_OFF}; border-color: {T.BORDER}; }}

/* ---------- Progress bar ---------- */
QProgressBar#MainProgress {{
    background-color: {T.RAISED};
    border: none;
    border-radius: 2px;
    max-height: 6px;
    min-height: 6px;
}}
QProgressBar#MainProgress::chunk {{
    background-color: {T.ACCENT};
    border-radius: 2px;
}}

/* ---------- Sliders ---------- */
QSlider {{ min-height: 22px; }}
QSlider::groove:horizontal {{
    background: {T.PRESSED};
    height: 4px;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {T.ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {T.ACCENT};
    border: 1px solid {T.ACCENT};
    width: 10px;
    height: 10px;
    margin: -6px 0;
    border-radius: 2px;
}}
QSlider::handle:horizontal:hover {{ background: {T.ACCENT_HOVER}; border-color: {T.ACCENT_HOVER}; }}
QSlider:focus::handle:horizontal {{ border-color: {T.ACCENT_TEXT}; }}
QSlider::sub-page:horizontal:disabled {{ background: {T.BORDER_STRONG}; }}
QSlider::handle:horizontal:disabled {{ background: {T.TEXT_OFF}; border-color: {T.BORDER_STRONG}; }}

/* ---------- Check boxes (fallback; options use ToggleSwitch) ---------- */
QCheckBox {{ color: {T.TEXT}; spacing: 8px; }}
QCheckBox:disabled {{ color: {T.TEXT_OFF}; }}

/* ---------- Scrollbars ---------- */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background: {T.BORDER_STRONG};
    border-radius: 2px;
}}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{ background: {T.TEXT_OFF}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0px; height: 0px; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def _palette():
    """Dark palette for the parts QSS does not reach: dialogs, menus, text selection."""
    p = QPalette()
    roles = {
        QPalette.Window: T.PANEL, QPalette.WindowText: T.TEXT,
        QPalette.Base: T.RAISED, QPalette.AlternateBase: T.HOVER,
        QPalette.ToolTipBase: T.RAISED, QPalette.ToolTipText: T.TEXT,
        QPalette.Text: T.TEXT, QPalette.Button: T.RAISED, QPalette.ButtonText: T.TEXT,
        QPalette.BrightText: "#FFFFFF", QPalette.Highlight: T.ACCENT,
        QPalette.HighlightedText: T.ACCENT_INK, QPalette.Link: T.ACCENT_TEXT,
        QPalette.PlaceholderText: T.TEXT_3, QPalette.Mid: T.BORDER_STRONG,
        QPalette.Dark: T.APP, QPalette.Light: T.HOVER, QPalette.Shadow: "#000000",
    }
    for role, colour in roles.items():
        p.setColor(role, QColor(colour))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(T.TEXT_OFF))
    return p


def apply_theme(app) -> None:
    """
    Applies the EstateLens visual theme to the whole application.
    Purely cosmetic — cannot alter any widget's behavior, signals,
    or slots. If anything goes wrong reading the stylesheet, the app
    still runs, just unstyled, rather than crashing the demo.
    """
    try:
        # Optional brand fonts: any .ttf/.otf in ui/assets/fonts is registered first.
        if FONT_DIR.is_dir():
            for font_file in sorted(FONT_DIR.glob("*.[ot]tf")):
                QFontDatabase.addApplicationFont(str(font_file))
        # Fusion draws every control the same way on every Windows version,
        # so the stylesheet and palette look as designed.
        app.setStyle("Fusion")
        font = QFont()
        font.setFamilies(T.FONT_FAMILIES)
        font.setPixelSize(T.FONT_PX)
        app.setFont(font)
        app.setPalette(_palette())
        app.setStyleSheet(_QSS)
    except Exception as e:
        print(f"[style] Could not apply theme: {e}")
