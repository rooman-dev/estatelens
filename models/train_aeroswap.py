"""Train AeroSwap on camera-separated SkyFinder data and export TorchScript.

The test split is never used for training or checkpoint selection. A best model
and a resumable last checkpoint are written after each epoch.

Usage:
    python -m models.train_aeroswap --epochs 10 --batch-size 2
    python -m models.train_aeroswap --resume data/aeroswap/last.pt
"""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from models.aeroswap import AeroSwapNet
from models.aeroswap_data import SkyFinderDataset


def add_haze(image, strength, airlight):
    """Haze model I = J*t + A*(1 - t). t falls towards the top of the frame (far away = more haze).

    image [3, H, W] in 0-1; strength 0-1 is how much is lost at the top; airlight [3] in 0-1.
    The sky mask does not change: hazy sky is still sky.
    """
    height = image.shape[-2]
    rows = torch.linspace(1.0, 0.0, height).view(1, height, 1)      # 1 at the top, 0 at the bottom
    t = 1.0 - strength * (0.4 + 0.6 * rows)                          # some haze everywhere, most at the top
    return (image * t + airlight.view(3, 1, 1) * (1 - t)).clamp(0, 1)


def sky_crops(dataset, count, seed, min_rows=None):
    """Real skies for --sky-swap: the top rows of training photos whose top block is all sky.

    -> list of [3, rows, W] tensors. Taken from the training split only. min_rows defaults
    to an eighth of the photo height (64 rows at 512 px).
    """
    rng = random.Random(seed)
    order = list(range(len(dataset)))
    rng.shuffle(order)
    crops = []
    for i in order:
        image, mask = dataset[i]
        full = (mask[0].mean(dim=1) > 0.995).int()                  # rows that are entirely sky
        rows = int(full.cumprod(0).sum())                            # from the top, until a row is not
        if rows >= (min_rows or max(8, mask.shape[-2] // 8)):
            crops.append(image[:, :rows].clone())
        if len(crops) >= count:
            break
    return crops


def sky_bank_images(folder):
    """Extra skies from a folder (JPEG/PNG, sky only) -> list of [3, H, W] tensors."""
    crops = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                crops.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255))
    return crops


def swap_sky(image, mask, sky, feather=2):
    """Put another sky where the mask says sky. The mask stays exact; the seam is softened by
    `feather` px so the network cannot learn to find skies by spotting a hard paste line."""
    height, width = image.shape[-2:]
    sky = F.interpolate(sky[None], size=(height, width), mode="bilinear", align_corners=False)[0]
    alpha = mask
    if feather > 0:
        size = 2 * feather + 1
        alpha = F.avg_pool2d(mask[None], size, stride=1, padding=feather, count_include_pad=False)[0]
        alpha = torch.minimum(alpha, mask)                           # soften only inside the sky
    return (image * (1 - alpha) + sky * alpha).clamp(0, 1)


class TrainTransform:
    def __init__(self, haze=0.0, sky_swap=0.0, skies=()):
        self.haze, self.sky_swap, self.skies = haze, sky_swap, list(skies)

    def __call__(self, image, mask):
        if torch.rand(()) < 0.5:
            image = image.flip(-1)
            mask = mask.flip(-1)
        if self.skies and mask.sum() > 0 and torch.rand(()) < self.sky_swap:
            image = swap_sky(image, mask, self.skies[int(torch.randint(len(self.skies), ()))])
        # SkyFinder spans seasons and times of day. Small exposure changes make
        # the model less dependent on sky brightness without changing the mask.
        if torch.rand(()) < 0.5:
            gain = 0.8 + 0.4 * torch.rand(())
            bias = -0.05 + 0.1 * torch.rand(())
            image = (image * gain + bias).clamp(0, 1)
        if torch.rand(()) < self.haze:
            grey = 0.75 + 0.25 * torch.rand(())
            airlight = (grey + torch.tensor([-0.03, 0.0, 0.03]) * torch.rand(())).clamp(0, 1)  # slightly blue
            image = add_haze(image, 0.3 + 0.5 * torch.rand(()), airlight)
        return image, mask


def sampled_indices(rows, per_camera, seed):
    if per_camera <= 0:
        return list(range(len(rows)))
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["camera"]].append(index)
    rng = random.Random(seed)
    chosen = []
    for camera in sorted(groups, key=int):
        indices = groups[camera]
        chosen.extend(rng.sample(indices, min(per_camera, len(indices))))
    return sorted(chosen)


def edge_band(target, radius=3):
    """1 within `radius` px of a sky/not-sky edge, else 0 (dilation minus erosion of the mask)."""
    size = 2 * radius + 1
    dilated = F.max_pool2d(target, size, stride=1, padding=radius)
    eroded = -F.max_pool2d(-target, size, stride=1, padding=radius)
    return dilated - eroded


def segmentation_loss(logits, target, edge_weight=0.0):
    """BCE + Dice. edge_weight > 0 makes BCE count pixels near the sky edge (1 + edge_weight) times,
    because IoU barely notices a wrong roof line or tree top, but a swapped sky shows it."""
    logits = logits.float()
    probability = torch.sigmoid(logits)
    if edge_weight > 0:
        weight = 1 + edge_weight * edge_band(target)
        bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).sum() / weight.sum()
    else:
        bce = F.binary_cross_entropy_with_logits(logits, target)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    total = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + 1) / (total + 1)
    return bce + (1 - dice).mean()


def pooled_miou(model, loader, device):
    model.eval()
    inter_sky = union_sky = inter_bg = union_bg = 0
    loss_sum = samples = 0
    with torch.inference_mode():
        for image, target in loader:
            image = image.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            logits = model.forward_logits(image)
            probability = torch.sigmoid(logits)
            loss_sum += segmentation_loss(logits, target).item() * image.shape[0]
            samples += image.shape[0]
            pred = probability > 0.5
            true = target > 0.5
            inter_sky += int((pred & true).sum())
            union_sky += int((pred | true).sum())
            inter_bg += int((~pred & ~true).sum())
            union_bg += int((~pred | ~true).sum())
    sky = inter_sky / union_sky if union_sky else 0.0
    bg = inter_bg / union_bg if union_bg else 0.0
    return {"loss": loss_sum / samples, "miou": (sky + bg) / 2,
            "sky_iou": sky, "bg_iou": bg, "images": samples}


def save_atomic(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def export_script(model, path):
    model.eval().cpu()
    script = torch.jit.script(model)
    temporary = path.with_name(path.name + ".tmp")
    script.save(str(temporary))
    temporary.replace(path)


def train(args):
    if args.batch_size < 1 or args.accumulate < 1 or args.epochs < 1 or args.patience < 1:
        raise ValueError("batch size, accumulation, epochs, and patience must be positive")
    if args.max_steps < 0 or args.train_per_camera < 0 or args.val_per_camera < 0:
        raise ValueError("max steps and per-camera limits cannot be negative")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; use --device cpu")
    use_amp = device.type == "cuda"
    print(f"device {device}; PyTorch {torch.__version__}; AMP {use_amp}", flush=True)

    train_data = SkyFinderDataset(args.root, "train")
    val_data = SkyFinderDataset(args.root, "val")
    skies = []
    if args.sky_swap > 0:
        skies = sky_crops(train_data, args.sky_crops, args.seed)
        if args.sky_bank:
            skies += sky_bank_images(args.sky_bank)
        if not skies:
            raise SystemExit("--sky-swap needs skies: no all-sky top block found and no --sky-bank images")
    train_data.transform = TrainTransform(haze=args.haze, sky_swap=args.sky_swap, skies=skies)
    print(f"augmentation: haze {args.haze}, sky swap {args.sky_swap} ({len(skies)} skies), "
          f"edge weight {args.edge_weight}", flush=True)
    train_ids = sampled_indices(train_data.rows, args.train_per_camera, args.seed)
    val_ids = sampled_indices(val_data.rows, args.val_per_camera, args.seed)
    if not train_ids or not val_ids:
        raise SystemExit("train and val must both contain images")
    train_loader = DataLoader(Subset(train_data, train_ids), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=use_amp)
    val_loader = DataLoader(Subset(val_data, val_ids), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=use_amp)
    print(f"train {len(train_ids)} images; val {len(val_ids)} images; "
          f"test untouched", flush=True)

    model = AeroSwapNet(pretrained=args.resume is None and args.init is None and not args.no_pretrained)
    if args.init and not args.resume:
        state = torch.load(args.init, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("model", state))      # strict: wrong layers fail loudly
        print(f"starting from {args.init}", flush=True)
    model = model.to(device)
    encoder = list(model.enc2.parameters()) + list(model.enc4.parameters()) + list(model.enc8.parameters()) \
              + list(model.enc16.parameters()) + list(model.enc32.parameters())
    decoder = list(model.up16.parameters()) + list(model.up8.parameters()) \
              + list(model.up4.parameters()) + list(model.up2.parameters()) \
              + list(model.final.parameters()) + list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": encoder, "lr": args.lr * 0.1},
        {"params": decoder, "lr": args.lr},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best_miou, stale = 1, -1.0, 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_miou = state["best_miou"]
        stale = state["stale"]
        print(f"resumed after epoch {state['epoch']}; best val mIoU {best_miou:.4f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "training.jsonl"
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        start = time.perf_counter()
        loss_sum = seen = 0
        optimizer.zero_grad(set_to_none=True)
        steps_this_epoch = min(len(train_loader), args.max_steps) if args.max_steps else len(train_loader)
        for step, (image, target) in enumerate(train_loader, 1):
            image = image.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model.forward_logits(image)
            loss = segmentation_loss(logits, target, args.edge_weight)
            window_start = ((step - 1) // args.accumulate) * args.accumulate
            window_size = min(args.accumulate, steps_this_epoch - window_start)
            scaler.scale(loss / window_size).backward()
            if step % args.accumulate == 0 or step == steps_this_epoch:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.item() * image.shape[0]
            seen += image.shape[0]
            if args.max_steps and step >= args.max_steps:
                break
        val = pooled_miou(model, val_loader, device)
        improved = val["miou"] > best_miou
        best_miou = max(best_miou, val["miou"])
        stale = 0 if improved else stale + 1
        entry = {"epoch": epoch, "train_loss": loss_sum / seen, "val": val,
                 "seconds": time.perf_counter() - start, "best_miou": best_miou,
                 "train_images": seen}
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
        save_atomic({"epoch": epoch, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "best_miou": best_miou, "stale": stale,
                     "train_images": len(train_ids), "val_images": len(val_ids)},
                    args.out / "last.pt")
        if improved:
            save_atomic({"epoch": epoch, "model": model.state_dict(),
                         "val": val, "train_images": len(train_ids),
                         "val_images": len(val_ids)}, args.out / "best.pt")
            export_script(model, args.out / "aeroswap.ts")
            model.to(device)
        print(f"epoch {epoch}: train loss {entry['train_loss']:.4f}; "
              f"val mIoU {val['miou']:.4f} (sky {val['sky_iou']:.4f}, "
              f"bg {val['bg_iou']:.4f}); {entry['seconds']:.0f}s" +
              (" BEST" if improved else ""), flush=True)
        if stale >= args.patience:
            print(f"early stop: no improvement for {stale} epochs", flush=True)
            break
    print(f"best val mIoU {best_miou:.4f}; TorchScript {args.out / 'aeroswap.ts'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path("data/skyfinder/processed"))
    parser.add_argument("--out", type=Path, default=Path("data/aeroswap"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-camera", type=int, default=250,
                        help="maximum training frames per camera; 0 uses all")
    parser.add_argument("--val-per-camera", type=int, default=250,
                        help="maximum validation frames per camera; 0 uses all")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="limit train batches per epoch for a smoke test")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="initialize encoder randomly (for offline smoke tests)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init", type=Path,
                        help="start from these weights (a .pt checkpoint with 'model', or a state_dict)")
    parser.add_argument("--haze", type=float, default=0.0, help="share of training photos given haze")
    parser.add_argument("--sky-swap", type=float, default=0.0,
                        help="share of training photos whose sky is replaced by another real sky")
    parser.add_argument("--sky-crops", type=int, default=300,
                        help="how many all-sky top blocks to cut from training photos for --sky-swap")
    parser.add_argument("--sky-bank", type=Path, help="folder of extra sky-only images for --sky-swap")
    parser.add_argument("--edge-weight", type=float, default=0.0,
                        help="extra weight for pixels within 3 px of a sky edge (0 = off)")
    args = parser.parse_args()
    for name in ("haze", "sky_swap"):
        if not 0 <= getattr(args, name) <= 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be between 0 and 1")
    train(args)


if __name__ == "__main__":
    main()
