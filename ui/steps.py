"""The nine steps one photo goes through, as the window shows them.

`tell()` turns what is already known about a photo (its quality check, the reports the worker
sent, the saved row of an earlier run) into the words on screen. It never guesses: a step with
no report is "Not run", and a step of an earlier session without a picture is "No preview saved".
StepStrip and StepPanel only draw and hold controls.
"""

from dataclasses import dataclass, field

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton, QButtonGroup, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from ui.style import T


@dataclass(frozen=True)
class Step:
    id: str
    name: str
    module: str
    sentence: str
    intro: str                  # what it does, before a folder is open
    reports: tuple = ()         # the pipeline steps (see widgets.PIPELINE_STEPS) this one stands for
    ai: bool = False


STEPS = (
    Step("exposures", "Exposures", "ChromaRaw", "The photos taken of this view, from dark to bright.",
         "Reads every shot of a photo", ("read",)),
    Step("check", "Check", "Quality gate, IronCore",
         "Looks for blurred, too dark, too bright or missing shots before any work starts.",
         "Finds blurred or missing shots", ("memory",)),
    Step("merge", "Merge", "LumaMerge", "Lines up the exposures and merges them, so windows and dark corners both show.",
         "Combines dark and bright shots", ("align", "merge")),
    Step("straighten", "Straighten", "TrueVertical", "Makes walls and door frames vertical.",
         "Makes walls upright", ("straighten",)),
    Step("colour", "Colour", "Enhance, EchoLearn", "Adds local contrast and colour, then saves the full-size photo.",
         "Adds contrast and colour", ("enhance",)),
    Step("scene", "Scene", "SceneSense", "Recognises the room or the outside, so only outdoor skies are touched.",
         "Tells rooms from outdoors", ("scene",), ai=True),
    Step("sky", "Sky", "AeroSwap", "Replaces a real, visible sky and leaves every other photo alone.",
         "Replaces dull skies", ("sky",), ai=True),
    Step("match", "Match", "ToneSync", "Evens out brightness and colour across the shoot.",
         "Evens out the whole shoot", ("tone",)),
    Step("export", "Export", "DataShield", "Saves a copy for the web, with the size and quality you choose.",
         "Saves a copy for the web", ("web",)),
)
BY_ID = {step.id: step for step in STEPS}
NOT_RUN = "Not run"
NO_PREVIEW = "No preview saved"
# The preview each step leaves behind, in order (see StepPreviews); a step that changed nothing leaves none.
PICTURES = (("merge", "merge"), ("straighten", "straighten"), ("colour", "enhance"), ("scene", None),
            ("sky", "sky"), ("match", "tone"), ("export", "web"))


@dataclass
class Photo:
    """What the window knows about one photo. Everything may be missing."""
    frames: list = field(default_factory=list)      # [(exposure label, file name)], dark to bright
    quality: object = None                          # (verdict, [reasons in plain words]), or None while checking
    ev_spread: object = None
    steps: object = None                            # step reports of this session, or None
    earlier: bool = False                           # finished in an earlier session
    warnings: list = field(default_factory=list)    # what the merge warned about
    sliders: object = None                          # (contrast, colour) its file was made with
    adjusted: list = field(default_factory=list)    # [(name, value)]: brightness, warmth, shadows, if not 0
    scene: str = ""                                 # "Kitchen 97%"
    outdoors: object = None                         # the answer the sky step used: True, False, None
    sizes: str = ""                                 # real pixel sizes of the first and the finished photo
    output: str = ""
    web: str = ""                                   # name of the web copy, if it is on disk
    web_facts: list = field(default_factory=list)   # [(name, value)], read from the web copy itself
    row: str = ""                                   # what an earlier session saved about it


@dataclass
class Told:
    status: str                 # none, running, waiting, done, idle (ran or was off, changed nothing), failed, earlier
    result: str                 # a few words
    facts: list = field(default_factory=list)       # [(name, value)]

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
        return note.startswith("straightened")
    if step_id == "sky":
        return not note.startswith("kept")
    if step_id == "match":
        return note.startswith(("tone matched", "matched"))
    return step_id in ("merge", "colour", "export")


def _seconds(steps, step):
    times = [steps[r]["secs"] for r in step.reports if steps[r]["secs"] is not None]
    return [("Time", f"{sum(times):.1f} s")] if times else []


def _words(step_id, note, photo):
    """A finished step's report in a few words."""
    if step_id == "straighten":
        if note.startswith("straightened"):
            return f"Turned {note.split()[1]}" + (" by hand" if note.endswith("by hand") else "")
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
        facts = [(label, name) for label, name in photo.frames]
        if status == "done":
            facts += [("Read", note)] + _seconds(photo.steps, step)
        if status in ("running", "failed"):
            return Told(status, first_upper(note) or "Reading", facts)
        return Told("done", "Single photo" if count == 1 else f"{count} exposures", facts)
    if step_id == "check":
        if photo.quality is None:
            return Told("running", "Checking")
        verdict, reasons = photo.quality
        facts = [("Result", {"ok": "Passed", "warn": "Warning", "reject": "Rejected, not processed"}[verdict])]
        facts += [("Found", reason) for reason in reasons]
        if photo.ev_spread is not None:
            facts.append(("Exposure range", f"{photo.ev_spread:g} stops"))
        if status in ("done", "failed", "running") and note:
            facts.append(("Memory", first_upper(note)))
        if status == "failed":
            return Told("failed", first_upper(note), facts)
        words = {"ok": "Passed", "warn": "Warning", "reject": "Rejected"}[verdict]
        return Told("failed" if verdict == "reject" else "done",
                    f"{words}: {reasons[0]}" if reasons else words, facts)

    if not photo.steps:
        if not photo.earlier:
            return Told("none", NOT_RUN)
        if step_id == "scene" and photo.scene:
            return Told("earlier", photo.scene, [("Scene", photo.scene)])
        if step_id == "colour" and photo.sliders:
            return Told("earlier", _words("colour", "", photo), [("Contrast", f"{photo.sliders[0]:.1f}"),
                                                                 ("Colour", f"{photo.sliders[1]:.2f}"), *photo.adjusted])
        facts = [("Saved result", photo.row)] if photo.row and step_id == "merge" else []
        if step_id == "export":
            facts = [("Photo", photo.output)] + ([("Web copy", photo.web)] if photo.web else []) + photo.web_facts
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
        return Told("idle", words, [("Result", words)])

    words = _words(step_id, note, photo)
    if step_id == "merge":
        align = photo.steps["align"]
        facts = [("Merged", first_upper(note)), ("Lined up", first_upper(align["note"]) or align["status"])]
        facts += [("Warning", first_upper(w)) for w in photo.warnings]
    elif step_id == "colour" and photo.sliders:
        facts = [("Contrast", f"{photo.sliders[0]:.1f}"), ("Colour", f"{photo.sliders[1]:.2f}"),
                 *photo.adjusted, ("Saved as", note)]
    elif step_id == "scene":
        facts = [("Scene", photo.scene or words),
                 ("For the sky", {True: "Outdoors", False: "Indoors", None: "Unsure, so left alone"}[photo.outdoors])]
    elif step_id == "export":
        facts = [("Photo", photo.output)] + ([("Web copy", photo.web)] if photo.web else []) + photo.web_facts
        if not photo.web or "without" in note:
            facts.append(("Result", first_upper(note)))
        if photo.sizes:
            facts.append(("Full photo", photo.sizes))
    else:
        facts = [("Result", words)]
        if step_id == "sky" and changed("sky", reports[0]) and not note.startswith("sky replaced"):
            facts, words = [("Result", "Sky replaced"), ("Look at", note)], "Sky replaced, check the light"
    facts += _seconds(photo.steps, step)
    works = step_id == "scene" or changed(step_id, reports[-1])
    return Told("done" if works else "idle", words, facts)


# --- the strip ------------------------------------------------------------------

class StepCell(QAbstractButton):
    """One step: its picture, name, AI label and result."""

    def __init__(self, step):
        super().__init__()
        self.step = step
        self.told = Told("none", NOT_RUN)
        self.intro = False                        # no folder open: only the name and what it does
        self._image = self._scaled = None
        self._key = None
        self.setCheckable(True)
        self.setFocusPolicy(Qt.TabFocus)          # focus ring for keyboard users only
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(150)
        self.setAttribute(Qt.WA_Hover, True)
        self.set_step(None, self.told)

    def sizeHint(self):
        return QSize(140, 150)

    def set_intro(self, on):
        self.intro = on
        self.setFixedHeight(68 if on else 150)
        self.setEnabled(not on)                   # nothing to look at yet
        self.set_step(self._image, self.told)

    def set_step(self, image, told):
        self._image, self.told = image, told
        name = f"{self.step.name}{' (AI)' if self.step.ai else ''}"
        words = self.step.intro if self.intro else told.result
        self.setAccessibleName(f"{name}: {words}")
        self.setToolTip(f"{name}: {words}")
        self.update()

    def _picture(self, size):
        """The preview, filling the cell; scaled again only when it or the size changes."""
        ratio = self.devicePixelRatioF()
        key = (self._image.cacheKey(), size, ratio)
        if key != self._key:
            want = (size * ratio).toSize()
            big = self._image.scaled(want, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            crop = big.copy((big.width() - want.width()) // 2, (big.height() - want.height()) // 2,
                            want.width(), want.height())
            self._scaled = QPixmap.fromImage(crop)
            self._scaled.setDevicePixelRatio(ratio)
            self._key = key
        return self._scaled

    def paintEvent(self, _event):
        p = QPainter(self)
        area = QRectF(self.rect())
        chosen, told = self.isChecked() and not self.intro, self.told
        if chosen or (self.underMouse() and not self.intro):
            p.fillRect(area, QColor(T.ACCENT_SOFT if chosen else "#0E0E0E"))
        if chosen:
            p.fillRect(QRectF(0, 0, area.width(), 2), QColor(T.ACCENT))
        p.setPen(QColor(T.BORDER))
        p.drawLine(area.topRight(), area.bottomRight())
        well = QRectF(8, 10, area.width() - 16, 78)
        if self.intro:
            self._draw_words(p, 8, T.TEXT, self.step.intro, T.TEXT_2)
            return
        if self._image is not None:
            p.setOpacity(0.35 if told.dimmed else 1.0)
            p.drawPixmap(well.topLeft(), self._picture(well.size()))
            p.setOpacity(1.0)
        else:
            p.drawRect(well.adjusted(0.5, 0.5, -0.5, -0.5))
        if told.status == "running":
            p.fillRect(QRectF(well.left(), well.bottom() - 3, well.width(), 3), QColor(T.ACCENT))

        self._draw_words(p, 94, T.TEXT_2 if told.dimmed else T.TEXT, told.result,
                         T.DANGER if told.status == "failed" else
                         T.WARNING if told.result.startswith("Warning") or "check the light" in told.result else T.TEXT_2)
        if self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT), 1))
            p.drawRect(area.adjusted(3.5, 4.5, -4.5, -3.5))

    def _draw_words(self, p, top, name_colour, text, colour):
        """The step's name (with its AI label) and up to two lines under it."""
        width = self.width() - 16
        name = QFont(self.font())
        name.setPixelSize(13)
        name.setWeight(QFont.DemiBold)
        p.setFont(name)
        p.setPen(QColor(name_colour))
        line = QRectF(8, top, width, 18)
        p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter, self.step.name)
        if self.step.ai:
            p.setPen(QColor(T.AI))
            p.drawText(line.adjusted(QFontMetrics(name).horizontalAdvance(self.step.name) + 6, 0, 0, 0),
                       Qt.AlignLeft | Qt.AlignVCenter, "AI")
        small = QFont(self.font())
        small.setPixelSize(12)
        p.setFont(small)
        p.setPen(QColor(colour))
        for n, part in enumerate(two_lines(text, QFontMetrics(small), int(width))):
            p.drawText(QRectF(8, top + 19 + 15 * n, width, 15), Qt.AlignLeft | Qt.AlignVCenter, part)


def two_lines(text, metrics, width):
    """`text` on at most two lines, the second shortened with '…' if needed."""
    words, first = text.split(), ""
    while words and metrics.horizontalAdvance(f"{first} {words[0]}".strip()) <= width:
        first = f"{first} {words.pop(0)}".strip()
    if not first:
        return [metrics.elidedText(text, Qt.ElideRight, width)]
    return [first] + ([metrics.elidedText(" ".join(words), Qt.ElideRight, width)] if words else [])


class StepStrip(QWidget):
    picked = Signal(str)        # step id the user clicked

    def __init__(self):
        super().__init__()
        self.setObjectName("StepStrip")
        self.setAttribute(Qt.WA_StyledBackground, True)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        group = QButtonGroup(self)
        self.cells = {}
        for step in STEPS:
            cell = self.cells[step.id] = StepCell(step)
            group.addButton(cell)
            row.addWidget(cell, 1)
            cell.clicked.connect(lambda _on=False, name=step.id: self.picked.emit(name))
        self.select(STEPS[0].id)
        self.set_intro(True)

    def set_intro(self, on):
        """Before a folder is open: the nine names and what each does, without pictures or results."""
        for cell in self.cells.values():
            cell.set_intro(on)

    def select(self, step_id):
        self.cells[step_id].setChecked(True)


# --- the details of the selected step -------------------------------------------

class StepPanel(QScrollArea):
    """Name, one sentence, the facts, that step's controls and the module name."""

    def __init__(self):
        super().__init__()
        self.setObjectName("Inspector")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("InspectorBody")
        column = QVBoxLayout(body)
        column.setContentsMargins(16, 14, 16, 16)
        column.setSpacing(8)
        title = QHBoxLayout()
        title.setSpacing(8)
        self.title, self.ai = QLabel(), QLabel("AI")
        self.title.setObjectName("StepTitle")
        self.ai.setObjectName("AiLabel")
        title.addWidget(self.title)
        title.addWidget(self.ai)
        title.addStretch(1)
        column.addLayout(title)
        self.sentence = QLabel()
        self.sentence.setObjectName("HelpText")
        self.sentence.setWordWrap(True)
        column.addWidget(self.sentence)
        self.facts_box = QWidget()
        self._grid = QGridLayout(self.facts_box)
        self._grid.setContentsMargins(0, 6, 0, 6)
        self._grid.setHorizontalSpacing(12)
        self._grid.setVerticalSpacing(5)
        self._grid.setColumnStretch(1, 1)
        column.addWidget(self.facts_box)
        self.pages = {}
        for step in STEPS:                          # one group of controls per step; only one is visible
            page = self.pages[step.id] = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 4, 0, 4)
            layout.setSpacing(6)
            column.addWidget(page)
        self.module = QLabel()
        self.module.setObjectName("ModuleLabel")
        column.addWidget(self.module)
        column.addStretch(1)
        self.setWidget(body)
        self._facts = None
        self.show_step(STEPS[0].id, Told("none", NOT_RUN))

    def show_step(self, step_id, told):
        step = BY_ID[step_id]
        self.title.setText(step.name)
        self.ai.setVisible(step.ai)
        self.sentence.setText(step.sentence)
        self.module.setText(f"Module: {step.module}")
        for name, page in self.pages.items():
            page.setVisible(name == step_id)
        facts = told.facts or [("Result", told.result)]
        if facts == self._facts:
            return
        self._facts = facts
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for row, (name, value) in enumerate(facts):
            # A break is allowed after "_" and ".", so a long file name can wrap.
            label, text = QLabel(name), QLabel(value.replace("_", "_\u200b").replace(".", ".\u200b"))
            label.setObjectName("FactName")
            text.setObjectName("FactValue")
            text.setWordWrap(True)
            text.setMinimumWidth(60)
            self._grid.addWidget(label, row, 0, Qt.AlignTop)
            self._grid.addWidget(text, row, 1)
