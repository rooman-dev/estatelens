"""
ui/style.py — EstateLens visual theme: design tokens, Qt palette and stylesheet.

Contains ONLY colours, fonts and a Qt stylesheet (QSS). Zero processing logic lives here.

Look (docs/ui/design/estatelens_final.html, then docs/ui/built/v2_*.png): near-black ground, dark grey panels with slightly
rounded corners, white for whatever is selected. Green, yellow and red are only for the state of a
photo; the gradient is only for the AI tag. Text colours meet WCAG AA contrast (4.5:1);
tests/test_ui_widgets.py checks.

Usage (already wired into main_window.py):
    from ui.style import apply_theme
    app = QApplication(sys.argv)
    apply_theme(app)
"""

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette

FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
ICON_DIR = Path(__file__).resolve().parent / "assets" / "icons"


class T:
    """Design tokens. Use these names, never raw hex, in widget code."""

    MENU = "#08090C"           # the menu bar, and Windows' title bar above it
    CANVAS = APP = "#0B0C0F"   # behind the photos
    PANEL = "#17181C"          # tools, photo list, module bar, right panel
    SECTION = "#22242A"        # a group inside a panel
    WELL = "#0E1015"           # the ground of a two-way switch or a histogram

    RAISED = "#30333B"         # buttons, inputs and the selected row
    HOVER = "#414654"
    PRESSED = "#525869"
    ROW_HOVER = "#22252C"
    TRACK = "#3A4050"          # an empty slider, progress bar or switch
    BORDER = BORDER_STRONG = "#2E3138"

    TEXT = "#F4F5F8"
    TEXT_2 = TEXT_3 = "#B0B5C3"
    TEXT_OFF = "#747A8A"       # disabled controls only (exempt from contrast rules)
    ICON = "#9EA4B3"           # a module or tool that is not selected
    ICON_HOVER = "#E2E5EC"

    AI = ("#5CB3FF", "#B18CFF", "#FF7EB6")      # the one gradient: only for the AI tag

    # The main button, keyboard focus and selection are white.
    ACCENT = "#FFFFFF"
    ACCENT_HOVER = "#E3E6ED"
    ACCENT_PRESSED = "#C9CED9"
    ACCENT_INK = "#0B0C0F"     # text and icons on ACCENT and on the AI tag
    ACCENT_TEXT = "#F4F5F8"
    ACCENT_SOFT = "#30333B"    # ground of a selected item

    SUCCESS = "#3FD69B"
    WARNING = "#FFC24D"
    DANGER = "#FF9A9A"
    NOTE, NOTE_TEXT = "#3B2D10", "#FFDC94"      # a warning in the right panel

    # Outfit ships in ui/assets/fonts with its licence. Its file calls itself "Outfit Thin", after its
    # lightest weight; asking Windows for "Outfit" would give Tahoma. All weights are in it.
    FONT_FAMILIES = ["Outfit Thin", "Segoe UI Variable Text", "Segoe UI", "Arial"]
    FONT_DISPLAY = FONT_LABEL = FONT_FAMILIES
    FONT_PX = 14.5             # 14.5 px body, 13.5 px secondary
    SMALL_PX = 13.5

    RADIUS = 6                 # buttons, inputs, sections. Photos stay square.
    RADIUS_LG = 9              # panels


def pt(px):
    """Pixels as points. Qt only takes whole numbers for pixel sizes, and the design uses 14.5 px."""
    return px * 0.75


def sized(font, px, weight=None):
    """A copy of `font` at `px` pixels."""
    font = QFont(font)
    font.setPointSizeF(pt(px))
    if weight is not None:
        font.setWeight(weight)
    return font


def label_font(px=T.SMALL_PX, base=None):
    """Small labels: captions and module names."""
    font = sized(base if base is not None else QFont(), px)
    font.setFamilies(T.FONT_LABEL)
    return font


def display_font(px, weight=QFont.DemiBold, base=None):
    """The heading face."""
    font = sized(base if base is not None else QFont(), px, weight)
    font.setFamilies(T.FONT_DISPLAY)
    return font


_BODY, _SMALL = f"{pt(T.FONT_PX)}pt", f"{pt(T.SMALL_PX)}pt"

_QSS = f"""
/* ---------- Base ---------- */
QWidget {{
    color: {T.TEXT};
    font-family: {", ".join(f'"{name}"' for name in T.FONT_FAMILIES)};   /* lists and menus have their own font on Windows */
    font-size: {_BODY};
}}
QMainWindow, #StartPage {{ background-color: {T.CANVAS}; }}
QDialog, QMessageBox {{ background-color: {T.PANEL}; }}
QLabel {{ background: transparent; }}

QToolTip {{
    background-color: {T.ACCENT};
    color: {T.ACCENT_INK};
    border: none;
    padding: 5px 9px;
}}

/* ---------- Menu bar and menus ---------- */
QMenuBar {{ background-color: {T.MENU}; padding: 5px 6px; }}
QMenuBar::item {{ background: transparent; padding: 5px 11px; border-radius: 5px; }}
QMenuBar::item:selected, QMenuBar::item:pressed {{ background: #2F333D; }}
QMenu {{
    background-color: {T.SECTION};
    border: 1px solid #36383E;
    border-radius: 8px;
    padding: 6px;
}}
QMenu::item {{ padding: 7px 26px 7px 10px; border-radius: 5px; min-width: 190px; }}
QMenu::item:selected {{ background: {T.HOVER}; }}
QMenu::item:disabled {{ color: {T.TEXT_OFF}; background: transparent; }}
QMenu::separator {{ height: 1px; background: #383A40; margin: 6px 0; }}

/* ---------- Text ---------- */
QLabel#SectionTitle {{ font-size: {pt(15)}pt; font-weight: 600; }}
#StartTitle {{ font-size: {pt(50)}pt; font-weight: 600; }}
#ScanTitle {{ font-size: {pt(44)}pt; font-weight: 600; }}
#StartLine {{ color: {T.TEXT_2}; font-size: {pt(16)}pt; }}
#StepTitle {{ font-size: {pt(21)}pt; font-weight: 600; }}
#FactName, #ModuleLabel, #StatText, #CountLabel, #PhotoCount {{ color: {T.TEXT_2}; }}
#PhotoCount {{ font-size: {pt(14)}pt; }}
QLabel#FieldLabel {{ color: {T.TEXT}; }}
QLabel#HelpText, QLabel#PreviewCaptionLabel {{ color: {T.TEXT_2}; font-size: {_SMALL}; }}
QLabel#StepSentence {{ color: #C9CDD9; }}
QLabel#WarningText {{ color: {T.WARNING}; font-size: {_SMALL}; }}
QLabel#Note {{
    color: {T.NOTE_TEXT};
    background-color: {T.NOTE};
    border-radius: {T.RADIUS}px;
    padding: 10px 12px;
}}
QLabel#ValueLabel {{ font-weight: 600; }}
QLabel#StatusLabel {{ font-weight: 500; }}
QFrame#Divider {{ background-color: #36383E; border: none; max-height: 1px; min-height: 1px; }}

/* ---------- Panels ---------- */
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QListWidget {{ background: transparent; border: none; outline: none; }}
QLabel#PreviewImageLabel {{ background: transparent; border: none; color: {T.TEXT_2}; }}
#Section {{ background-color: {T.SECTION}; border-radius: {T.RADIUS}px; }}

#Suggestion {{ background-color: {T.PANEL}; border-radius: {T.RADIUS}px; }}

/* ---------- Buttons ---------- */
QPushButton {{
    background-color: {T.RAISED};
    color: {T.TEXT};
    border: none;
    border-radius: {T.RADIUS}px;
    padding: 6px 14px;
    min-height: 24px;
    font-weight: 500;
}}
QPushButton:hover {{ background-color: {T.HOVER}; }}
QPushButton:pressed {{ background-color: {T.PRESSED}; }}
QPushButton:focus {{ border: 1px solid {T.ACCENT}; }}
QPushButton:disabled {{ color: {T.TEXT_OFF}; }}

/* ---------- Number and choice boxes ---------- */
QSpinBox, QComboBox {{
    background-color: {T.RAISED};
    border: 1px solid {T.RAISED};
    border-radius: {T.RADIUS}px;
    padding: 5px 10px;
    min-height: 24px;
    selection-background-color: {T.ACCENT};
    selection-color: {T.ACCENT_INK};
}}
QSpinBox:hover, QComboBox:hover {{ background-color: {T.HOVER}; }}
QSpinBox:focus, QComboBox:focus {{ border: 1px solid {T.ACCENT}; }}
QSpinBox:disabled, QComboBox:disabled {{ color: {T.TEXT_OFF}; }}

QComboBox QAbstractItemView {{
    background-color: {T.RAISED};
    border: 1px solid {T.HOVER};
    padding: 4px;
    outline: none;
    selection-background-color: {T.HOVER};
    selection-color: {T.TEXT};
}}
QComboBox QAbstractItemView::item {{ min-height: 30px; padding-left: 6px; }}

/* ---------- Sliders: only their measures, ui.widgets.Slider paints them ---------- */
QSlider {{ min-height: 24px; }}
QSlider::groove:horizontal {{ height: 6px; }}
QSlider::handle:horizontal {{ width: 10px; height: 20px; margin: -7px 0; }}

/* ---------- Check boxes (fallback; options use ToggleSwitch) ---------- */
QCheckBox {{ spacing: 8px; background: transparent; }}
QCheckBox:disabled {{ color: {T.TEXT_OFF}; }}

/* ---------- Scrollbars ---------- */
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px 1px; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 1px 2px; }}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{ background: {T.TRACK}; border-radius: 3px; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{ background: {T.PRESSED}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0px; height: 0px; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def _palette():
    """Dark palette for the parts QSS does not reach: dialogs, menus, text selection."""
    p = QPalette()
    roles = {
        QPalette.Window: T.PANEL, QPalette.WindowText: T.TEXT,
        QPalette.Base: T.PANEL, QPalette.AlternateBase: T.SECTION,
        QPalette.ToolTipBase: T.ACCENT, QPalette.ToolTipText: T.ACCENT_INK,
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
        font.setPointSizeF(pt(T.FONT_PX))
        app.setFont(font)
        app.setPalette(_palette())
        app.setStyleSheet(_QSS)
    except Exception as e:
        print(f"[style] Could not apply theme: {e}")


def dark_title_bar(window):
    """Windows' own title bar in the window's colours. Look only: it still moves, snaps and resizes."""
    if QGuiApplication.platformName() != "windows":
        return
    try:
        import ctypes
        from ctypes import wintypes
        set_attribute = ctypes.windll.dwmapi.DwmSetWindowAttribute
        set_attribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        colour = QColor(T.MENU)
        DARK_MODE, CAPTION_COLOUR = 20, 35          # the colour needs Windows 11; Windows 10 keeps its dark grey
        for attribute, value in ((DARK_MODE, 1),
                                 (CAPTION_COLOUR, colour.red() | colour.green() << 8 | colour.blue() << 16)):
            value = ctypes.c_int(value)
            set_attribute(int(window.winId()), attribute, ctypes.byref(value), ctypes.sizeof(value))
    except Exception as e:
        print(f"[style] Windows kept its own title bar colour: {e}")
