"""The sliders that change one value of a step by hand. MainWindow decides what a change means."""

from dataclasses import dataclass, field

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider

from ui.widgets import field_label, help_text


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

    def add_to(self, layout):
        row = QHBoxLayout()
        row.addWidget(field_label(self.title))
        row.addStretch(1)
        row.addWidget(self.label)
        layout.addLayout(row)
        layout.addWidget(self.slider)
        if self.hint:
            layout.addWidget(help_text(self.hint))
