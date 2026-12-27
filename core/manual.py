"""Values the user sets by hand, photo by photo. The app decides first; a manual value wins.

A photo's manual values are a small dict, saved with its job: {step: {name: value}}. A step that
is not in it is automatic. `effective()` fills in the rest from the values of the whole shoot,
and `first_change()` says from which step a finished photo has to be made again.
"""

import json

from core.prototype import CLAHE_CLIP, SATURATION
from core.truevertical import SIDES

COLOUR = {"clahe_clip": CLAHE_CLIP, "saturation": SATURATION, "brightness": 0, "warmth": 0, "shadows": 0}
EXPORT = {"web_size": 2048, "web_quality": 85, "keep_gps": False}      # web_size 0: full size
ROOM = {"brighten_rooms": False}      # LumaMerge's dark-room lift: for the whole shoot, never one photo's own value
CROP = dict.fromkeys(SIDES, 0)        # percent cut off each side: always one photo's own, never the shoot's
ORDER = ("straighten", "crop", "colour", "export")


def defaults():
    return {"colour": dict(COLOUR), "export": dict(EXPORT), "room": dict(ROOM)}


def shoot_options(shoot):
    """The shoot's values as they are saved with every job, flat beside the other options."""
    return {**shoot["colour"], **shoot["export"], **shoot["room"]}


def shoot_values(options):
    """The other way round. A run saved before a value existed used its default."""
    return {step: {name: options.get(name, value) for name, value in group.items()}
            for step, group in defaults().items()}


def effective(shoot, by_hand=None):
    """All values of one photo: its own where it has them, the shoot's otherwise."""
    by_hand = by_hand or {}
    return {"straighten": {"angle": None, **by_hand.get("straighten", {})},
            "crop": {**CROP, **by_hand.get("crop", {})},
            "colour": {**shoot["colour"], **by_hand.get("colour", {})},
            "export": {**shoot["export"], **by_hand.get("export", {})},
            "room": dict(shoot["room"])}


def web_options(export):
    """The Export values as datashield.web_step() takes them. Nothing at the defaults: they are its own."""
    if export == EXPORT:
        return {}
    return {"max_long_edge": export["web_size"] or None, "quality": export["web_quality"],
            "keep_gps": export["keep_gps"]}


def first_change(old, new):
    """The earliest step whose values differ, or None. Everything after it has to run again."""
    steps = (("straighten", "straighten"), ("crop", "straighten"), ("room", "colour"), ("colour", "colour"), ("export", "export"))
    return next((step for values, step in steps if old[values] != new[values]), None)


def copy(by_hand):
    return json.loads(json.dumps(by_hand or {}))


def copy_all(photos):
    return {i: copy(by_hand) for i, by_hand in photos.items()}


def difference(shoot, values):
    """The manual values that turn the shoot's values into `values`."""
    auto = effective(shoot)
    return {step: dict(values[step]) for step in ORDER if values[step] != auto[step]}
