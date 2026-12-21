"""Dati CoralscapesV2 — parte di Alessandro.

Contratto concordato (da rispettare perché il resto del codice funzioni):
- ogni Dataset espone `ids`: gli identificativi delle immagini, nello stesso ordine di __getitem__
- ogni elemento del Dataset restituisce (image, mask)
  image: float32 [3, H, W], normalizzata con media e std ImageNet
  mask:  int64   [H, W] con 0 = altro, 1 = corallo, 255 = fuori area di valutazione
- split per sito, salvato in data/split.json: {"train": [...], "val": [...], "test": [...]}
- frequenza del corallo sul solo training, salvata in data/stats.json
"""

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize(img):
    """[.., 3, H, W] in [0, 1] -> input della rete."""
    m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (img - m) / s


def denormalize(x):
    """Inverso di normalize, per figure e degradazioni."""
    m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x * s + m).clamp(0, 1)


def make_loaders(cfg, root="data"):
    """Restituisce (train_loader, val_loader, test_loader); val e test con shuffle=False."""
    raise NotImplementedError("Da completare da Alessandro (giornate 1-5).")


def split_summary(root="data"):
    """DataFrame con, per ogni split: siti, immagini, pixel validi, % di pixel di corallo."""
    raise NotImplementedError("Da completare da Alessandro (giornata 2).")


def coral_weight(root="data"):
    """Peso del corallo per 'wce', dalle frequenze del solo training."""
    raise NotImplementedError("Da completare da Alessandro (giornata 2).")
