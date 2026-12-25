"""The controls that change one value of a step by hand. MainWindow decides what a change means.

Each kind has `step` and `name` (the value it changes, as in core.manual), `value`, `display(value)`,
`enable(on)` and `add_to(layout)`.
"""

from dataclasses import dataclass, field

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout

from ui.widgets import AnimatedButton, AutoSwitch, PickBox, Slider, ToggleSwitch, field_label, help_text


@dataclass(eq=False)
class Control:
    step: str                   # "straighten", "colour" or "export"
    name: str                   # the value it changes, as in core.manual
    title: str
    low: float
    high: float
    increment: float
    show: object                # value -> text beside the slider
    scale: int = 1              # QSlider holds whole numbers: slider = value * scale
    tip: str = ""
    ramp: tuple = ()            # colours of the track that show what each end means
    slider: Slider = field(init=False)
    label: QLabel = field(init=False)

    def __post_init__(self):
        self.slider = Slider(self.ramp)
        self.slider.setRange(round(self.low * self.scale), round(self.high * self.scale))
        self.snap = round(self.increment * self.scale)
        self.slider.setSingleStep(self.snap)
        self.slider.setPageStep(self.snap * 5)
        self.slider.setMinimumWidth(120)
        self.slider.setAccessibleName(self.title)
        self.slider.setToolTip(self.tip)
        self.label = QLabel()
        self.label.setObjectName("ValueLabel")
        self.label.setMinimumWidth(32)
        self.label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

    @property
    def value(self):
        return self.slider.value() if self.scale == 1 else self.slider.value() / self.scale

    def display(self, value):
        """Show a value without that counting as a change by the user."""
        self.slider.blockSignals(True)
        self.slider.setValue(round(value * self.scale))
        self.slider.blockSignals(False)
        self.label.setText(self.show(value))

    def enable(self, on):
        self.slider.setEnabled(on)

    def add_to(self, layout):
        row = QHBoxLayout()
        row.addWidget(field_label(self.title))
        row.addStretch(1)
        row.addWidget(self.label)
        both = QVBoxLayout()
        both.setSpacing(4)
        both.addLayout(row)
        both.addWidget(self.slider)
        layout.addLayout(both)


class Choice:
    """One of a few fixed values. `on_change` is called when the user picks one."""

    def __init__(self, step, name, title, options):
        self.step, self.name, self.title = step, name, title
        self.on_change = lambda: None
        self.box = PickBox()
        self.box.setAccessibleName(title)
        for value, text, tip in options:
            self.box.addItem(text, value)
            self.box.setItemData(self.box.count() - 1, tip, Qt.ToolTipRole)
        self.box.activated.connect(lambda _row: self.on_change())

    @property
    def value(self):
        return self.box.currentData()

    def display(self, value):
        self.box.setCurrentIndex(max(0, self.box.findData(value)))

    def enable(self, on):
        self.box.setEnabled(on)

    def add_to(self, layout):
        layout.addWidget(field_label(self.title))
        layout.addWidget(self.box)


class Removal:
    """A switch that is on while something is taken out, with a line that shows when it is not.
    Its value is the opposite of the switch: True keeps it in."""

    def __init__(self, step, name, title, tip, kept):
        self.step, self.name = step, name
        self.on_change = lambda: None
        self.switch = ToggleSwitch(title)
        self.switch.setChecked(True)
        self.switch.setToolTip(tip)
        self.warning = help_text(kept)
        self.warning.setObjectName("WarningText")
        self.warning.setVisible(False)
        self.switch.toggled.connect(lambda on: self.warning.setVisible(not on))
        self.switch.clicked.connect(lambda: self.on_change())

    @property
    def value(self):
        return not self.switch.isChecked()

    def display(self, value):
        self.switch.setChecked(not value)

    def enable(self, on):
        self.switch.setEnabled(on)

    def add_to(self, layout):
        layout.addWidget(self.switch)
        layout.addWidget(self.warning)


class StepTools:
    """What each step with manual values has: the Auto switch, Reset and Copy to all."""

    def __init__(self, step, name):
        self.step = step
        self.auto = AutoSwitch()
        self.auto.setAccessibleName(f"{name}: Auto")
        self.auto.setToolTip("Auto: the app decides for this photo. Moving a slider switches to Manual.")
        self.reset = AnimatedButton("Reset")
        self.reset.setToolTip("Go back to automatic and forget the values set by hand for this photo. "
                              "The switch on this page goes back too.")
        self.copy = AnimatedButton("Copy to all")
        self.copy.setToolTip("Give every other photo of this shoot these values. Asks first.")
        for button in (self.reset, self.copy):
            button.setProperty("role", "tool")
            button.setFixedHeight(40 if button is self.reset else 36)
            button.setCursor(Qt.PointingHandCursor)
            button.setFocusPolicy(Qt.TabFocus)
        self.reset.setAccessibleName(f"{name}: Reset")
        self.copy.setAccessibleName(f"{name}: Copy to all photos")

    def add_to(self, layout):
        """Auto or Manual, and beside it the way to give this photo's manual values to the others."""
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.auto, 1)
        row.addWidget(self.copy)
        layout.addLayout(row)

