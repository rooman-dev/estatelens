"""SceneSense's network: a frozen ResNet18 that learned places (Places365), with two small learned layers.

    scene_probabilities(bgr_uint8) -> (P(exterior), {room: P}) or None if the weights can't be used

Only the two layers on top (interior/exterior, and room type) were trained, by
models/train_scenesense.py. The frozen part is stored in the same file at half
precision, so nothing is downloaded when the app runs. If the v4 file can't be used, v3
(a frozen ImageNet MobileNetV3-Small) answers instead.

    scene_detail(bgr_uint8) -> {type: P} or {}

A third layer, in its own file (models/train_scene_detail.py), names the scene more exactly: "bedroom", "stairs".
Its answer is only shown on screen, and only through detail_shown(), which keeps it in line with the main type.
"""

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

V1_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "scenesense_v1.pt"   # ADE20K only
# v3: inside/outside layer from v2 (ADE20K + Places365), room layer on house rooms from ADE20K,
# Places365 and MIT Indoor-67. See models/checkpoints/README.md for how it was made and scored.
V3_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "scenesense_v3.pt"
# v4: the same recipe on a ResNet18 taught on Places365 by its makers (CC BY).
V4_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "scenesense_v4.pt"
CHECKPOINT = V4_CHECKPOINT
FALLBACK = V3_CHECKPOINT
DETAIL_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "scenesense_detail_v1.pt"
DETAIL_MIN_PROB = 0.60
ELSE = "something else"         # taught as well, never shown
# Which more specific types each main type can have. A kitchen can never be shown as a bedroom.
DETAIL_FITS = {"kitchen": ("kitchen",), "bathroom": ("bathroom",), "bedroom-living": ("bedroom", "living room"),
               "other": ("dining room", "office", "corridor", "stairs", "classroom"),
               "exterior": ("house front", "garden", "balcony", "pool")}
INPUT_SIZE = 224
ROOMS = ("kitchen", "bathroom", "bedroom-living", "other")
MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])

_loaded = {}


def to_input(bgr):
    """BGR uint8 -> normalised (3, 224, 224) float32. The whole frame is used: the top edge matters."""
    small = cv2.resize(bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    rgb = small[:, :, ::-1].astype(np.float32) / 255
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


def build_backbone(pretrained=False, network="mobilenet_v3_small"):
    """The frozen part, without its own answer layer. Each network ends in a feature map."""
    if network == "resnet18":
        from torch.nn import Sequential
        from torchvision.models import resnet18
        return Sequential(*list(resnet18(weights=None).children())[:-2]).eval()
    if network != "mobilenet_v3_small":
        raise ValueError(f"unknown network {network}")
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    return mobilenet_v3_small(weights=weights).features.eval()


def embed(backbone, inputs):
    """(N, 3, 224, 224) float32 array -> (N, features) array: 576 for MobileNetV3-Small, 512 for ResNet18."""
    import torch
    with torch.no_grad():
        return backbone(torch.from_numpy(np.ascontiguousarray(inputs))).mean(dim=(2, 3)).numpy()


def _load(path):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(state["rooms"]) != ROOMS:
        raise ValueError("checkpoint was trained for other room types")
    backbone = build_backbone(network=state.get("network", "mobilenet_v3_small"))      # v1 and v3 have no name
    backbone.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state["backbone"].items()})
    return backbone, {k: state[k].numpy() for k in ("mean", "std", "scene_w", "scene_b", "room_w", "room_b")}


def _softmax(values):
    e = np.exp(values - values.max())
    return e / e.sum()


def scene_probabilities(bgr, checkpoint=None):
    """None means "no answer" (missing or broken weights): callers must treat it as unsure.
    Without `checkpoint` the app's own is used, or FALLBACK if that one can't be."""
    if checkpoint is None:
        answer = scene_probabilities(bgr, CHECKPOINT)
        return answer if answer is not None else scene_probabilities(bgr, FALLBACK)
    path = Path(checkpoint)
    if path not in _loaded:
        try:
            _loaded[path] = _load(path)
        except Exception as e:       # missing, corrupt or wrong file must never stop the pipeline
            log.warning("SceneSense weights %s not usable (%s)", path.name, e)
            _loaded[path] = None
    if _loaded[path] is None:
        return None
    backbone, head = _loaded[path]
    features = (embed(backbone, to_input(bgr)[None])[0] - head["mean"]) / head["std"]
    exterior = float(_softmax(features @ head["scene_w"] + head["scene_b"])[1])
    rooms = _softmax(features @ head["room_w"] + head["room_b"])
    if not np.isfinite(exterior) or not np.isfinite(rooms).all():
        return None
    return exterior, {name: float(p) for name, p in zip(ROOMS, rooms)}


def scene_detail(bgr):
    """{type: probability} from the detail layer, or {} if there is none for the weights in use. Never raises."""
    main = _loaded.get(CHECKPOINT)
    if main is None:                # the main network gave no answer, so there is nothing to refine
        return {}
    if DETAIL_CHECKPOINT not in _loaded:
        try:
            import torch
            state = torch.load(DETAIL_CHECKPOINT, map_location="cpu", weights_only=True)
            _loaded[DETAIL_CHECKPOINT] = {**{k: state[k].numpy() for k in ("mean", "std", "w", "b")},
                                          "types": state["types"], "hidden": set(state["hidden"]) | {ELSE},
                                          "backbone": state["backbone"]}
        except Exception as e:
            log.warning("SceneSense detail weights not usable (%s)", e)
            _loaded[DETAIL_CHECKPOINT] = None
    layer = _loaded[DETAIL_CHECKPOINT]
    if layer is None or layer["backbone"] != CHECKPOINT.name:
        return {}                   # it was taught on the numbers of one network only
    features = (embed(main[0], to_input(bgr)[None])[0] - layer["mean"]) / layer["std"]
    values = _softmax(features @ layer["w"] + layer["b"])
    if not np.isfinite(values).all():
        return {}
    return {name: float(v) for name, v in zip(layer["types"], values) if name not in layer["hidden"]}


def detail_shown(main_type, detail):
    """(type, probability) to show beside `main_type`, or None: not sure enough, or it does not fit."""
    if not detail:
        return None
    best = max(detail, key=detail.get)
    return (best, detail[best]) if detail[best] >= DETAIL_MIN_PROB and best in DETAIL_FITS.get(main_type, ()) else None
