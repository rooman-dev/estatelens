"""How near each part of a photo is, for Room Light: Depth Anything V2 Small (see models/depth_anything).

    depth_map(rgb)  -> float32 map, larger is nearer, about 518 px on its short side

The weights are in models/checkpoints and nothing is downloaded. Only the Small model may be used here: its
licence is Apache 2.0, while the Base and Large models are for non-commercial use.
"""

import gc
from pathlib import Path

import cv2
import numpy as np
import torch

from models.depth_anything.dinov2 import PATCH
from models.depth_anything.dpt import DepthAnythingV2

CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "depth_anything_v2_small.pt"
SHORT_SIDE = 518                    # px: the size the network was taught at
LONGEST = 1540                      # px: a very wide panorama must not fill the memory
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


def load(device="cpu", checkpoint=CHECKPOINT):
    """The network, ready to run. The weights are kept as 16-bit numbers and used as 32-bit ones."""
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = DepthAnythingV2()
    model.load_state_dict({name: value.float() for name, value in weights.items()})
    return model.eval().to(device)


def prepare(rgb):
    """The photo as the network was taught to see it: short side 518 px, both sides a multiple of 14."""
    height, width = rgb.shape[:2]
    scale = min(SHORT_SIDE / min(height, width), LONGEST / max(height, width))
    size = [max(PATCH, round(side * scale / PATCH) * PATCH) for side in (width, height)]
    small = rgb
    if max(height, width) > 2 * max(size):          # cubic alone would skip most pixels of a large photo
        small = cv2.resize(rgb, [2 * side for side in size], interpolation=cv2.INTER_AREA)
    small = cv2.resize(small.astype(np.float32) / 255, size, interpolation=cv2.INTER_CUBIC)
    return torch.from_numpy(((small - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0)


def depth_map(rgb, checkpoint=CHECKPOINT):
    """Depth of an RGB photo, on the GPU if there is one that works, otherwise on the processor."""
    photo = prepare(rgb)
    for device in ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",):
        model = None
        try:
            model = load(device, checkpoint)
            with torch.inference_mode():
                depth = model(photo.to(device))[0].float().cpu().numpy()
            break
        except RuntimeError:                        # the GPU is full, or too new or old for this PyTorch
            if device == "cpu":
                raise
        finally:
            del model                               # one photo, one run: don't hold on to the memory
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    if not np.isfinite(depth).all() or depth.max() <= depth.min():
        raise ValueError("no depth was found in this photo")
    return depth
