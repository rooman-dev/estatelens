"""The nine steps one photo goes through, as the window shows them.

`tell()` turns what is already known about a photo (its quality check, the reports the worker
sent, the saved row of an earlier run) into the words on screen. It never guesses: a step with
no report is "Not run", and a step of an earlier session without a picture is "No preview saved".
StepStrip and StepPanel only draw and hold controls.
"""

import time
from dataclasses import dataclass, field

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton, QButtonGroup, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from core.truevertical import CROPPED
from ui.style import T, sized
from ui.widgets import AiTag, ElidedLabel, IconView, draw_ai_tag, draw_icon
from ui.work_page import Histogram, Panel, Section


@dataclass(frozen=True)
class Step:
    id: str
    name: str
    module: str
    sentence: str
    reports: tuple = ()         # the pipeline steps (see widgets.PIPELINE_STEPS) this one stands for
    ai: bool = False


STEPS = (
    Step("exposures", "Exposures", "ChromaRaw",
         "Reads the RAW files and groups the frames that belong to one photo.", ("read",)),
    Step("check", "Check", "Quality gate",
         "Finds blur, damaged files and missing frames before any work starts.", ("memory",)),
    Step("merge", "Merge", "LumaMerge",
         "Joins the exposures so bright lights and dark corners both show.", ("align", "merge")),
    Step("straighten", "Straighten", "TrueVertical", "Makes walls and door frames stand upright.", ("straighten",)),
    Step("colour", "Colour", "EchoLearn",
         "Sets light and colour, and learns what you choose for each kind of room.", ("enhance",)),
    Step("scene", "Scene", "SceneSense",
         "A neural network on your computer works out what the photo shows.", ("scene",), ai=True),
    Step("sky", "Sky", "AeroSwap",
         "A neural network finds the sky, replaces it, and matches the light on the building.", ("sky",), ai=True),
    Step("match", "Match", "ToneSync",
         "Brings all photos of a shoot to the same brightness and colour.", ("tone",)),
    Step("export", "Export", "DataShield",
         "Saves the finished photos and can remove the location.", ("web",)),
)
BY_ID = {step.id: step for step in STEPS}
# Which pages show a warning about a photo, by words in it; the first that fits counts. A photo that failed says so on every page.
SKY_KEPT, EVERY_PAGE = ("scene", "sky", "export"), tuple(BY_ID)
WARNING_PAGES = (("adjustment not applied", EVERY_PAGE), ("left out: taken with another lens", ("exposures",)),
                 ("sky kept", SKY_KEPT), ("This sky may not match", ("sky",)), ("sky replacement failed", ("sky",)),
                 ("web copy failed", ("export",)), ("an older copy", ("export",)), ("tone matching", ("match",)),
                 ("not straightened", ("straighten",)), ("failed: ", EVERY_PAGE))


def warning_pages(warning):
    """The pages a warning from a photo's row belongs to. The merge's own warnings are all others."""
    return next((pages for words, pages in WARNING_PAGES if words in warning), ("merge",))


NOT_RUN = "Not run"
NO_PREVIEW = "No preview saved"
NOT_KEPT = "Not kept from last time.\nPress Run on this photo to see it."
# The preview each step leaves behind, in order (see StepPreviews); a step that changed nothing leaves none.
PICTURES = (("merge", "merge"), ("straighten", "straighten"), ("colour", "enhance"), ("scene", None),
            ("sky", "sky"), ("match", "tone"), ("export", "web"))


@dataclass
class Photo:
    """What the window knows about one photo. Everything may be missing."""
    frames: list = field(default_factory=list)      # [(exposure label, file name)], dark to bright
    quality: object = None                          # (verdict, [reasons in plain words]), or None while checking
    ev_spread: object = None
    check_secs: object = None                       # how long the quality check took
    check_since: object = None                      # when the running check started
    steps: object = None                            # step reports of this session, or None
    earlier: bool = False                           # finished in an earlier session; `steps` then has only what ran since
    warnings: list = field(default_factory=list)    # what the merge warned about
    sliders: object = None                          # (contrast, colour) its file was made with
    adjusted: list = field(default_factory=list)    # [(name, value)]: brightness, warmth, shadows, if not 0
    angle: float = 0.0                              # how far Straighten turned it, with its direction
    angle_known: bool = False                       # False: an earlier session did not save it
    cut: str = ""                                   # what a crop by hand cut off: "left 2.5%, bottom 8%"
    scene: str = ""                                 # "Kitchen 97%"
    detail: str = ""                                # the more specific type, only shown: "Bedroom 92%"
    outdoors: object = None                         # the answer the sky step used: True, False, None
    sizes: tuple = ()                               # real sizes of the first and the finished photo: "2268 × 4032"
    output: str = ""
    web: str = ""                                   # name of the web copy, if it is on disk
    web_facts: list = field(default_factory=list)   # [(name, value)], read from the web copy itself


@dataclass
class Told:
    status: str                 # none, running, waiting, done, idle (ran or was off, changed nothing), failed, earlier
    result: str                 # a few words
    facts: list = field(default_factory=list)       # [(name, value)], or (name, value, full text shown on hover)

    @property
    def dimmed(self):
        return self.status in ("none", "idle")


def first_upper(text):
    return text[:1].upper() + text[1:]


def changed(step_id, report):
    """Whether a finished step made a new picture, from its own report."""
    status, note = report["status"], report["note"]
    if status != "done":
        return False
    if step_id == "straighten":
        return note.startswith("straightened") or CROPPED in note
    if step_id == "sky":
        return not note.startswith("kept")
    if step_id == "match":
        return note.startswith(("tone matched", "matched"))
    return step_id in ("merge", "colour", "export")


def step_time(step, photo, running=False):
    """(seconds measured so far or None, when the part that runs now started or None).
    `running`: something is really working on this photo; without it no clock ticks."""
    if photo is None:
        return None, None
    reports = [photo.steps[r] for r in step.reports] if photo.steps else []
    times = [r["secs"] for r in reports if r["secs"] is not None]
    if step.id == "check" and photo.check_secs is not None:
        times.append(photo.check_secs)
    since = next((r["t0"] for r in reports if r["status"] == "running"), None) if running else None
    if step.id == "check" and photo.check_since is not None:
        since = photo.check_since
    return sum(times) if times else None, since


def time_words(seconds):
    return "under 0.1 s" if seconds < 0.05 else f"{seconds:.1f} s"


def _seconds(photo, step):
    seconds, _since = step_time(step, photo)
    return [] if seconds is None else [("Time", time_words(seconds))]


def _scene(text, detail=""):
    """"Other 64%" as two facts; a scene corrected by the user has no percentage. `detail`: "Dining room 92%"."""
    kind, _, share = text.rpartition(" ")
    more = f" · {detail}" if detail else ""
    return ([("Kind of photo", kind + more), ("Confidence", share)] if share.endswith("%") else
            [("Kind of photo", text + more)])


def _files(photo):
    """What Export left on disk."""
    facts = [("Finished size", photo.sizes[1])] if photo.sizes else []
    facts.append(("File", photo.output, photo.output))
    if photo.web:
        facts.append(("Web copy", photo.web, photo.web))
    return facts + photo.web_facts


def _words(step_id, note, photo):
    """A finished step's report in a few words."""
    if step_id == "straighten":
        if note.startswith("straightened"):
            return f"Turned {'-' if photo.angle < 0 else ''}{note.split()[1].lstrip('-')}" + (" by hand" if note.endswith("by hand") else "")
        if note == "already straight":
            return "Already straight"
        return first_upper(note.replace("not straightened: ", "Left alone, ").replace("not straightened", "Left alone"))
    if step_id == "sky" and note.startswith("kept: "):
        reason = note[6:]
        return "Indoors, left alone" if reason == "interior" else f"Left alone, {reason}"
    if step_id == "sky" and note.startswith("sky replaced"):
        return "Sky replaced"
    if step_id == "colour" and photo.sliders:
        return f"Contrast {photo.sliders[0]:.1f}, colour {photo.sliders[1]:.2f}"
    if step_id == "scene" and photo.scene:
        return photo.scene
    return first_upper(note)


def _with_crop(words, facts, cut):
    """The straighten step's words and facts, with what a crop by hand cut off."""
    if not cut:
        return words, facts
    return f"{words}, cropped" if words.startswith("Turned") else "Cropped", [*facts, ("Cut off", first_upper(cut))]


def tell(step_id, photo):
    """The state, short result and facts of one step for one photo."""
    if photo is None:
        return Told("none", NOT_RUN)
    step, count = BY_ID[step_id], len(photo.frames)
    reports = [photo.steps[r] for r in step.reports] if photo.steps else []
    status = next((s for s in ("failed", "running", "waiting", "done", "skipped")
                   if any(r["status"] == s for r in reports)), "pending")
    note = next((r["note"] for r in reversed(reports) if r["status"] == status), "")
    if status in ("done", "skipped") and reports[-1]["status"] == "pending":
        status = "running"                              # lined up, not merged yet
    facts = []
    if step_id == "exposures":
        facts = [(*(label.split(" · ", 1) if " · " in label else (label, name)), name) for label, name in photo.frames]
        facts = [(role, value.replace(" ISO", ", ISO "), name) for role, value, name in facts]
        if photo.sizes:
            facts.append(("Size", photo.sizes[0]))
        if status == "done":
            facts += _seconds(photo, step)
        if status in ("running", "failed"):
            return Told(status, first_upper(note) or "Reading", facts)
        return Told("done", "Single photo" if count == 1 else f"{count} exposures", facts)
    if step_id == "check":
        if photo.quality is None:
            return Told("running", "Checking")
        verdict, reasons = photo.quality
        facts = [("Focus and files", {"ok": "Passed", "warn": "Warning", "reject": "Rejected, not processed"}[verdict])]
        if photo.ev_spread is not None:
            facts.append(("Exposure range", f"{photo.ev_spread:g} stops"))
        if status in ("done", "failed", "running") and note:
            facts.append(("Memory", first_upper(note)))
        facts += _seconds(photo, step)
        if status == "failed":
            return Told("failed", first_upper(note), facts)
        words = {"ok": "Passed", "warn": "Warning", "reject": "Rejected"}[verdict]
        return Told("failed" if verdict == "reject" else "done",
                    f"{words}: {reasons[0]}" if reasons else words, facts)

    if not photo.steps or photo.earlier and status == "pending":
        if not photo.earlier:
            return Told("none", NOT_RUN)
        if step_id == "scene" and photo.scene:
            return Told("earlier", photo.scene, _scene(photo.scene, photo.detail))
        if step_id == "straighten" and (photo.angle_known or photo.cut):
            words = f"Turned {photo.angle:.1f}°" if photo.angle else "Not turned"
            facts = [("Turned", f"{photo.angle:.1f}°" if photo.angle else "No")] if photo.angle_known else []
            return Told("earlier", *_with_crop(words, facts, photo.cut))
        if step_id == "colour" and photo.sliders:
            return Told("earlier", _words("colour", "", photo), [("File", photo.output, photo.output)])
        facts = []
        if step_id == "export":
            facts = _files(photo)
            return Told("earlier", "Web copy saved" if photo.web else NO_PREVIEW, facts)
        return Told("earlier", NO_PREVIEW, facts)

    if status == "pending":
        return Told("none", NOT_RUN)
    if status == "running":
        return Told("running", first_upper(note) or "Working")
    if status == "waiting":
        return Told("waiting", "Waits for the whole shoot")
    if status == "failed":
        return Told("failed", f"Failed: {note}", [("Problem", first_upper(note))])
    if status == "skipped":
        words = {"off": "Off", "couldn't classify": "Couldn't classify"}.get(note, first_upper(note) or "Skipped")
        facts = [("Matching", words), ("Needs", "3 similar photos")] if step_id == "match" else [("Result", words)]
        return Told("idle", words, facts)

    cut = ""
    if step_id == "straighten":
        note, _, cut = note.partition(CROPPED)
    words = _words(step_id, note, photo)
    if step_id == "merge":
        align = photo.steps["align"]
        lined_up = "Yes" if align["note"] == "frames line up" else first_upper(align["note"]) or align["status"]
        facts = [("Merged", first_upper(note).removesuffix(" merged")), ("Frames lined up", lined_up)]
    elif step_id == "colour" and photo.sliders:
        facts = [("File", note, note)]
    elif step_id == "scene":
        facts = [*_scene(photo.scene or words, photo.detail),
                 ("For the sky", {True: "Outdoors", False: "Indoors", None: "Unsure, so left alone"}[photo.outdoors])]
    elif step_id == "export":
        facts = _files(photo)
        if not photo.web or "without" in note:
            facts.append(("Result", first_upper(note)))
    else:
        name = {"sky": "Sky", "match": "Matching"}.get(step_id, "Result")
        facts = [("Turned", words[7:])] if words.startswith("Turned ") else [(name, words)]
        if words == "Sky replaced":
            facts = [("Sky", "Replaced")]
        if step_id == "sky" and changed("sky", reports[0]) and not note.startswith("sky replaced"):
            facts, words = [("Sky", "Replaced"), ("Look at", note)], "Sky replaced, check the light"
    words, facts = _with_crop(words, facts, cut)
    facts += _seconds(photo, step)
    works = step_id == "scene" or changed(step_id, reports[-1])
    return Told("done" if works else "idle", words, facts)


# --- the strip ------------------------------------------------------------------

class StepCell(QAbstractButton):
    """One module in the bar: its icon, name and AI tag, the time it took for the photo on screen, and a
    line under it while that photo is processed."""

    hovered = Signal(bool)

    def __init__(self, step):
        super().__init__()
        self.step = step
        self.told = Told("none", NOT_RUN)
        self.live = False                         # the photo on screen is being processed
        self.seconds = self.since = None          # see step_time()
        self.share = 0.0                          # of its parts, how many are done
        self.setCheckable(True)
        self.setFocusPolicy(Qt.TabFocus)          # focus ring for keyboard users only
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(84)
        self.setAttribute(Qt.WA_Hover, True)
        self.set_told(self.told)

    def sizeHint(self):
        return QSize(96, 84)

    def minimumSizeHint(self):
        return QSize(60, 84)

    def set_told(self, told, live=False, taken=(None, None), share=0.0):
        self.told, self.live, self.share = told, live, share
        self.seconds, self.since = taken
        self.setAccessibleName(f"{self.step.name}{' (AI)' if self.step.ai else ''}: {told.result}")
        self.update()

    def time_text(self):
        """The real time: counting while the module runs, nothing if it was not measured."""
        if self.seconds is None and self.since is None:
            return ""
        if self.since is None:
            return time_words(self.seconds)
        return f"{(self.seconds or 0) + time.perf_counter() - self.since:.1f} s"

    def enterEvent(self, event):
        self.hovered.emit(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.hovered.emit(False)
        super().leaveEvent(event)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        chosen, over = self.isChecked(), self.underMouse()
        colour = T.ACCENT if chosen or self.isDown() else T.ICON_HOVER if over else T.ICON
        middle = self.width() / 2
        draw_icon(p, middle - 14.5, 9, f"module_{self.step.id}", colour, 29)
        p.setFont(sized(self.font(), T.FONT_PX, QFont.DemiBold))
        p.setPen(QColor(T.ACCENT if chosen else "#D5D9E3" if over else "#B3B8C5"))
        p.drawText(QRectF(0, 40, self.width(), 22), Qt.AlignCenter, self.step.name)
        p.setFont(sized(self.font(), 12.5))
        p.setPen(QColor(T.SUCCESS if self.since is not None else "#D5D9E3" if chosen else "#8F95A4"))
        p.drawText(QRectF(0, 61, self.width(), 18), Qt.AlignCenter, self.time_text())
        if self.step.ai:
            draw_ai_tag(p, QRectF(min(middle + 21, self.width() - 20), 3, 19, 17), self.font(), 1.0 if chosen else 0.9 if over else 0.8)
        if self.live:
            line = QRectF(14, 80, self.width() - 28, 3)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(T.SUCCESS if self.told.status in ("done", "idle") else T.DANGER
                              if self.told.status == "failed" else T.TRACK))
            if self.told.status != "none":
                p.drawRoundedRect(line, 1.5, 1.5)
            if self.told.status == "running" and self.share:
                p.setBrush(QColor(T.SUCCESS))
                line.setWidth(line.width() * self.share)
                p.drawRoundedRect(line, 1.5, 1.5)
        if self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT), 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), T.RADIUS, T.RADIUS)


class StepStrip(Panel):
    """The module bar. The main button stands at its right end."""

    picked = Signal(str)        # step id the user clicked
    hovered = Signal(object)    # the cell under the mouse, or None

    def __init__(self, button):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 7, 10, 7)
        row.setSpacing(4)
        group = QButtonGroup(self)
        self.cells = {}
        for step in STEPS:
            cell = self.cells[step.id] = StepCell(step)
            group.addButton(cell)
            row.addWidget(cell, 1)
            cell.clicked.connect(lambda _on=False, name=step.id: self.picked.emit(name))
            cell.hovered.connect(lambda on, cell=cell: self.hovered.emit(cell if on and not cell.isChecked() else None))
        row.addSpacing(4)
        row.addWidget(button)
        self._clock = QTimer(self)
        self._clock.setInterval(100)
        self._clock.timeout.connect(self._tick)
        self.select(STEPS[0].id)

    def show_photo(self, photo, live=False, running=False):
        """Every module's state and time for one photo. `running`: it is being worked on now."""
        for step in STEPS:
            reports = [photo.steps[r]["status"] for r in step.reports] if photo and photo.steps else []
            share = sum(status in ("done", "skipped") for status in reports) / max(1, len(reports))
            self.cells[step.id].set_told(tell(step.id, photo), live, step_time(step, photo, running), share)
        if any(cell.since is not None for cell in self.cells.values()):
            self._clock.start()
        else:
            self._clock.stop()

    def _tick(self):
        for cell in self.cells.values():
            if cell.since is not None:
                cell.update()

    def select(self, step_id):
        self.cells[step_id].setChecked(True)


# --- the settings and results of the selected step ------------------------------

class StepPanel(Panel):
    """Histogram, the module's name and sentence, warnings about the photo, its settings and result."""

    def __init__(self, message):
        """`message`: a label for what the window has to say about the picture on screen."""
        super().__init__()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(10, 14, 10, 0)
        column.setSpacing(10)
        self.histogram = Histogram()
        shelf = QHBoxLayout()
        shelf.setContentsMargins(4, 0, 4, 0)
        shelf.addWidget(self.histogram)
        column.addLayout(shelf)

        self.icon, self.title, self.ai, self.module = IconView(34), QLabel(), AiTag(), QLabel()
        self.title.setObjectName("StepTitle")
        self.module.setObjectName("ModuleLabel")
        names = QHBoxLayout()
        names.setSpacing(8)
        names.addWidget(self.title)
        names.addWidget(self.ai)
        names.addStretch(1)
        words = QVBoxLayout()
        words.setSpacing(0)
        words.addLayout(names)
        words.addWidget(self.module)
        head = QHBoxLayout()
        head.setContentsMargins(6, 5, 6, 2)
        head.setSpacing(12)
        head.addWidget(self.icon)
        head.addLayout(words, 1)
        column.addLayout(head)
        self.sentence = QLabel()
        self.sentence.setObjectName("StepSentence")
        self.sentence.setWordWrap(True)
        self.sentence.setContentsMargins(6, 0, 6, 2)
        column.addWidget(self.sentence)
        self.note = QLabel()                        # every warning about the photo, in full
        self.note.setObjectName("Note")
        self.note.setWordWrap(True)
        self.note.hide()
        column.addWidget(self.note)

        self.settings, self.result = Section("Settings"), Section("Result")
        self.scope = QWidget()                      # whose values these are: one photo's or the shoot's
        QHBoxLayout(self.scope).setContentsMargins(0, 0, 0, 0)
        self.scope.layout().setSpacing(2)
        self.settings.aside.addWidget(self.scope)
        self.pages, self.feet = {}, {}
        foot = QHBoxLayout()
        foot.setContentsMargins(10, 10, 10, 10)
        for step in STEPS:                          # one group of controls per step; only one is visible
            page = self.pages[step.id] = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(6)
            self.settings.box.addWidget(page)
            feet = self.feet[step.id] = QWidget()
            QHBoxLayout(feet).setContentsMargins(0, 0, 0, 0)
            feet.layout().setSpacing(8)
            foot.addWidget(feet)
        column.addWidget(self.settings)
        facts = QWidget()
        self._grid = QGridLayout(facts)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(14)
        self._grid.setVerticalSpacing(10)
        self._grid.setColumnStretch(1, 1)
        self.result.box.addWidget(facts)
        self.result.box.addWidget(message)
        column.addWidget(self.result)
        column.addStretch(1)
        self.scroll.setWidget(body)
        # The scroll bar takes its room from the margin, so nothing moves when it comes.
        self.scroll.verticalScrollBar().rangeChanged.connect(
            lambda _low, high: column.setContentsMargins(10, 14, 2 if high else 10, 0))
        whole = QVBoxLayout(self)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.setSpacing(0)
        whole.addWidget(self.scroll, 1)
        whole.addLayout(foot)
        self._facts = None
        self.show_step(STEPS[0].id, Told("none", NOT_RUN))

    def set_buttons(self, step_id, *buttons):
        """The buttons under a step's page. They share its width."""
        for button in buttons:
            self.feet[step_id].layout().addWidget(button, 1)

    def set_low(self, low):
        self.histogram.setFixedHeight(52 if low else 84)

    def set_note(self, warnings):
        text = "\n".join(first_upper(warning).rstrip(".") + "." for warning in warnings)
        self.note.setText(text)
        self.note.setVisible(bool(text))

    def show_step(self, step_id, told):
        step = BY_ID[step_id]
        self.icon.show_icon(f"module_{step_id}", T.ACCENT)
        self.title.setText(step.name)
        self.ai.setVisible(step.ai)
        self.sentence.setText(step.sentence)
        self.module.setText(step.module)
        for name, page in self.pages.items():
            page.setVisible(name == step_id)
            self.feet[name].setVisible(name == step_id and self.feet[name].layout().count() > 0)
        self.settings.setVisible(self.pages[step_id].layout().count() > 0)
        self.scope.setVisible(step_id in ("colour", "export"))
        facts = told.facts or [("Result", told.result)]
        if facts == self._facts:
            return
        self._facts = facts
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for row, (name, value, *full) in enumerate(facts):
            label, text = QLabel(name), ElidedLabel(value) if full else QLabel(value)
            label.setObjectName("FactName")
            text.setObjectName("FactValue")
            if full:                                # a file name: shortened, in full on hover
                text.setToolTip(full[0])
            else:
                text.setWordWrap(True)
                text.setMinimumWidth(60)
            text.setAlignment(Qt.AlignRight | Qt.AlignTop)
            self._grid.addWidget(label, row, 0, Qt.AlignTop)
            self._grid.addWidget(text, row, 1)
