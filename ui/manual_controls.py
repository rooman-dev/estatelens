"""The controls that change one value of a step by hand. MainWindow decides what a change means.

Each kind has `step` and `name` (the value it changes, as in core.manual), `value`, `display(value)`,
`enable(on)` and `add_to(layout)`.
"""

from dataclasses import dataclass, field

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QSlider

from ui.widgets import AnimatedButton, ToggleSwitch, field_label, help_text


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
    hint: str = ""              # a line under the slider
    slider: QSlider = field(init=False)
    label: QLabel = field(init=False)

    def __post_init__(self):
        self.slider = QSlider(Qt.Horizontal)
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
        layout.addLayout(row)
        layout.addWidget(self.slider)
        if self.hint:
            layout.addWidget(help_text(self.hint))


class Choice:
    """A few fixed values as a row of buttons. `on_change` is called when the user picks one."""

    def __init__(self, step, name, title, options):
        self.step, self.name, self.title = step, name, title
        self.on_change = lambda: None
        self.buttons = {}
        self._group = QButtonGroup()
        for value, text, tip in options:
            button = self.buttons[value] = QPushButton(text)
            button.setCheckable(True)
            button.setProperty("role", "choice")
            button.setCursor(Qt.PointingHandCursor)
            button.setFocusPolicy(Qt.TabFocus)
            button.setAccessibleName(f"{title}: {text}")
            button.setToolTip(tip)
            button.clicked.connect(lambda: self.on_change())
            self._group.addButton(button)

    @property
    def value(self):
        return next(value for value, button in self.buttons.items() if button.isChecked())

    def display(self, value):
        self.buttons.get(value, next(iter(self.buttons.values()))).setChecked(True)

    def enable(self, on):
        for button in self.buttons.values():
            button.setEnabled(on)

    def add_to(self, layout):
        layout.addWidget(field_label(self.title))
        row = QHBoxLayout()
        row.setSpacing(6)
        for button in self.buttons.values():
            row.addWidget(button, 1)
        layout.addLayout(row)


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
        self.auto = ToggleSwitch("Auto")
        self.auto.setAccessibleName(f"{name}: Auto")
        self.auto.setToolTip("On: the app decides for this photo. Moving a slider turns it off.")
        self.reset = AnimatedButton("Reset")
        self.reset.setToolTip("Go back to automatic and forget the values set by hand for this photo.")
        self.copy = AnimatedButton("Copy to all")
        self.copy.setToolTip("Give every other photo of this shoot these values. Asks first.")
        for button in (self.reset, self.copy):
            button.setProperty("role", "tool")
            button.setCursor(Qt.PointingHandCursor)
            button.setFocusPolicy(Qt.TabFocus)
            button.setAccessibleName(f"{name}: {button.text()}")

    def add_buttons_to(self, layout):
        row = QHBoxLayout()
        row.setContentsMargins(0, 6, 0, 0)
        row.setSpacing(6)
        row.addWidget(self.reset, 1)
        row.addWidget(self.copy, 1)
        layout.addLayout(row)
