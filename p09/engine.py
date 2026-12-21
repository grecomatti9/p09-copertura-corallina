"""Training, validation, checkpoint e predizione."""
import json, os, time

import numpy as np
from PIL import Image

import torch

from .config import CORAL, IGNORE, device, set_seed
from .losses import loss_from_cfg
from .model import build_model, set_train_mode


def train_one_epoch(model, loader, loss_fn, opt, scaler, amp=True, freeze_backbone=False):
    set_train_mode(model, freeze_backbone)
    dev = next(model.parameters()).device.type
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=(dev == "cuda" and amp)):
            out = model(x)["out"]
        loss = loss_fn(out.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / n


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    """Loss media e matrice di confusione 2x2 accumulata sui pixel validi
    (righe = GT, colonne = predizione). IoU del corallo = TP / (TP + FP + FN)."""
    model.eval()
    dev = next(model.parameters()).device.type
    total, n = 0.0, 0
    cm = torch.zeros(2, 2, dtype=torch.long)
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = model(x)["out"].float()
        total += loss_fn(out, y).item() * x.size(0)
        n += x.size(0)
        valid = y != IGNORE
        idx = y[valid] * 2 + out.argmax(1)[valid]
        cm += torch.bincount(idx, minlength=4).view(2, 2).cpu()
    return total / n, iou_from_cm(cm), cm


def iou_from_cm(cm):
    tp, fp, fn = cm[CORAL, CORAL].item(), cm[1 - CORAL, CORAL].item(), cm[CORAL, 1 - CORAL].item()
    return tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")


def save_checkpoint(path, model, opt, epoch, cfg, metrics):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "epoch": epoch, "cfg": cfg, "metrics": metrics}, path)


def load_checkpoint(path, dev=None):
    dev = dev or device()
    ck = torch.load(path, map_location=dev, weights_only=False)
    model = build_model(ck["cfg"]["num_classes"], pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def train(cfg, train_loader, val_loader, tag, out_dir=".", pretrained=True, verbose=True):
    """Una corsa completa. Il checkpoint 'best' è scelto sulla IoU di validation."""
    set_seed(cfg["seed"])
    dev = device()
    frozen = cfg.get("freeze_backbone", False)
    model = build_model(cfg["num_classes"], pretrained=pretrained, freeze_backbone=frozen).to(dev)
    loss_fn = loss_from_cfg(cfg).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and cfg["amp"]))
    res, ckd = os.path.join(out_dir, "results"), os.path.join(out_dir, "checkpoints")
    os.makedirs(res, exist_ok=True)
    with open(os.path.join(res, f"{tag}_cfg.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    best, log = -1.0, []
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, loss_fn, opt, scaler, cfg["amp"], frozen)
        vl, viou, _ = evaluate(model, val_loader, loss_fn)
        row = {"epoch": ep, "train_loss": tr, "val_loss": vl, "val_iou": viou,
               "seconds": time.time() - t0}
        log.append(row)
        if verbose:
            print(f"[{tag}] ep {ep:02d}  train {tr:.4f}  val {vl:.4f}  IoU corallo {viou:.3f}")
        save_checkpoint(os.path.join(ckd, f"{tag}_last.pt"), model, opt, ep, cfg, row)
        if viou > best:
            best = viou
            save_checkpoint(os.path.join(ckd, f"{tag}_best.pt"), model, opt, ep, cfg, row)
    with open(os.path.join(res, f"{tag}_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    return model, log


@torch.no_grad()
def predict_proba(model, x):
    """Probabilità del corallo per pixel, [B, H, W]."""
    dev = next(model.parameters()).device
    return model(x.to(dev))["out"].float().softmax(1)[:, CORAL].cpu()


@torch.no_grad()
def save_masks(model, loader, out_dir, threshold=0.5, meta=None):
    """Consegna della traccia: una maschera binaria PNG per immagine di test.
    Pixel 255 = corallo, 0 = altro; i pixel fuori area valida restano 0 e sono
    elencati a parte dall'area di valutazione. Il loader non deve mescolare
    (shuffle=False) e il suo dataset deve esporre `ids` nello stesso ordine."""
    os.makedirs(out_dir, exist_ok=True)
    ids, k = loader.dataset.ids, 0
    for x, y in loader:
        pred = (predict_proba(model, x) >= threshold) & (y != IGNORE)
        for m in pred.numpy().astype(np.uint8) * 255:
            Image.fromarray(m).save(os.path.join(out_dir, f"{ids[k]}.png"))
            k += 1
    info = {"n_maschere": k, "soglia": threshold, "valori": {"corallo": 255, "altro": 0}}
    info.update(meta or {})
    with open(os.path.join(out_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=2)
    return k
