"""
ui/style.py — EstateLens visual theme: design tokens, Qt palette and stylesheet.

Contains ONLY colours, fonts and a Qt stylesheet (QSS). Zero processing logic
lives here. Nothing in this file touches ChromaRaw, LumaMerge, TrueVertical,
AeroSwap, SceneSense, ToneSync, EchoLearn, IronCore, or DataShield.

Look: warm black and gold for the colours; shapes, type and motion after
governex.vercel.app (the user's reference): pill-shaped buttons, rounded cards,
condensed uppercase labels, one soft ease-out. The chrome stays dark and close to
neutral so the photos carry the colour, with one gold accent. Colour is kept for
meaning: gold for the main action and selection, green done, peach warning, red
failed. Text colours meet WCAG AA contrast (4.5:1); tests/test_ui_widgets.py checks.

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

    # Surfaces, darkest to lightest. Graphite with the faintest warm tint (R-B at most 7).
    CANVAS = "#0A0908"         # image wells: darkest, so the photo carries the contrast
    APP = "#0F0D0B"            # header and status bar
    PANEL = "#151311"          # sidebar, viewer, inspector
    RAISED = "#1E1B18"         # buttons, inputs, cards
    HOVER = "#27231F"
    PRESSED = "#312C27"
    BORDER = "#2B2723"
    BORDER_STRONG = "#3D3731"

    # Warm off-white text.
    TEXT = "#F5F1EA"
    TEXT_2 = "#B5AEA4"
    TEXT_3 = "#948D84"         # hints and placeholders
    TEXT_OFF = "#5E5850"       # disabled controls only (exempt from contrast rules)

    # One accent: gold, with dark ink on it.
    ACCENT = "#C9A45A"
    ACCENT_HOVER = "#D8B56C"
    ACCENT_PRESSED = "#B38F48"
    ACCENT_INK = "#14100A"     # text and icons on ACCENT
    ACCENT_TEXT = "#E0BE74"    # gold used as text or a thin line on dark
    ACCENT_SOFT = "#2B2316"    # tinted ground for selected and "working" states
    ACCENT_GLOW = "#C9A45A"    # the soft light under the main button

    # States: the text colour, and a dark tint behind it for pills. Warnings are peach,
    # not amber, so they never read as the gold accent.
    SUCCESS = "#7FD69A"
    SUCCESS_SOFT = "#17261B"
    WARNING = "#F4A26B"
    WARNING_SOFT = "#33210F"
    DANGER = "#F27B7B"
    DANGER_SOFT = "#331818"
    DANGER_SOLID = "#B93A30"   # white text on it

    # Type. The reference uses Plus Jakarta Sans and Archivo Narrow; if their .ttf files are put
    # in ui/assets/fonts they are loaded and used, otherwise Windows' own Segoe UI Variable and
    # Bahnschrift SemiCondensed (a close condensed match for the small uppercase labels).
    FONT_FAMILIES = ["Plus Jakarta Sans", "Segoe UI Variable Text", "Segoe UI", "Arial"]
    FONT_DISPLAY = ["Plus Jakarta Sans", "Segoe UI Variable Display", "Segoe UI Semibold", "Segoe UI"]
    FONT_LABEL = ["Archivo Narrow", "Bahnschrift SemiBold SemiCondensed", "Bahnschrift", "Segoe UI"]
    FONT_MONO = ["Cascadia Mono", "Consolas", "Courier New"]
    FONT_PX = 13               # dense desktop tool: 13 px body, 12 px secondary, 11 px labels

    RADIUS = 10                # buttons' inner shapes, inputs, list rows
    RADIUS_LG = 16             # cards and image wells
    PILL = 999                 # buttons and tabs are fully rounded


def _families(names):
    return ", ".join(f'"{n}"' for n in names)


def label_font(px=11, base=None):
    """The condensed uppercase label face (section titles, captions, module tags)."""
    font = QFont(base) if base is not None else QFont()
    font.setFamilies(T.FONT_LABEL)
    font.setPixelSize(px)
    font.setWeight(QFont.DemiBold)
    font.setLetterSpacing(QFont.AbsoluteSpacing, 0.9)
    return font


def display_font(px, weight=QFont.Bold, base=None):
    """The heading face: heavy and slightly tight, like the reference's headlines."""
    font = QFont(base) if base is not None else QFont()
    font.setFamilies(T.FONT_DISPLAY)
    font.setPixelSize(px)
    font.setWeight(weight)
    font.setLetterSpacing(QFont.AbsoluteSpacing, -0.3)
    return font


_QSS = f"""
/* ---------- Base ---------- */
QMainWindow, QWidget {{
    background-color: {T.PANEL};
    color: {T.TEXT};
    font-size: {T.FONT_PX}px;
}}

QToolTip {{
    background-color: {T.RAISED};
    color: {T.TEXT};
    border: 1px solid {T.BORDER_STRONG};
    border-radius: {T.RADIUS}px;
    padding: 6px 8px;
}}

/* ---------- Header ---------- */
#AppHeader {{
    background-color: {T.APP};
    border-bottom: 1px solid {T.BORDER};
}}
#AppHeader QWidget, #AppHeader QLabel {{ background: transparent; }}
#AppTitleLabel {{
    color: {T.TEXT};
    font-family: {_families(T.FONT_DISPLAY)};
    font-size: 17px;
    font-weight: 800;
    letter-spacing: -0.4px;
}}
#AppSubtitleLabel {{
    color: {T.TEXT_3};
    font-size: 12px;
}}

/* ---------- Side panels ---------- */
#Sidebar, #Inspector, #InspectorBody, #ViewerPanel {{
    background-color: {T.PANEL};
}}
QScrollArea#Inspector {{ border: none; }}

QLabel#SectionTitle {{
    color: {T.TEXT_3};
    font-family: {_families(T.FONT_LABEL)};
    font-size: 12px;
    letter-spacing: 1.2px;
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
    background-color: {T.APP};
    border: 1px solid {T.BORDER};
    border-radius: {T.RADIUS}px;
    padding: 9px 14px;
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
QPushButton#PrimaryButton[danger="true"] {{
    background-color: {T.DANGER_SOLID};
    border-color: {T.DANGER_SOLID};
    color: #FFFFFF;
}}
QPushButton#PrimaryButton[danger="true"]:hover {{ background-color: #C9463B; border-color: #C9463B; }}

/* ---------- Segmented tabs (Settings | Pipeline) ----------
   SegmentBar paints the track and the sliding pill itself; the buttons only carry the text. */
QPushButton[segment="true"] {{
    background-color: transparent;
    color: {T.TEXT_3};
    border: none;
    border-radius: 15px;
    padding: 7px 12px;
    font-weight: 700;
}}
QPushButton[segment="true"]:hover {{ color: {T.TEXT_2}; }}
QPushButton[segment="true"]:checked {{ color: {T.ACCENT_INK}; }}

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
    border-radius: 3px;
    max-height: 6px;
    min-height: 6px;
}}
QProgressBar#MainProgress::chunk {{
    background-color: {T.ACCENT};
    border-radius: 3px;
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
    background: {T.ACCENT_INK};
    border: 3px solid {T.ACCENT};
    width: 10px;
    height: 10px;
    margin: -6px 0;
    border-radius: 8px;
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
    border-radius: 3px;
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
