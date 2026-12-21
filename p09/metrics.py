"""Metriche ufficiali e stime della copertura — parte di Alessandro.

- IoU del corallo dalla matrice di confusione accumulata sul test
- copertura per immagine: 100 * |corallo ∩ V| / |V|, con V = area di valutazione
- MAE della copertura in punti percentuali
- estensione 2: soglia di validation e copertura morbida dopo temperature scaling

Le immagini con area di valutazione vuota (ROI vuota) non hanno copertura: sono escluse
dalla tabella per immagine e contate in `tabella.attrs["roi_vuote"]`. Restano nella IoU,
dove non aggiungono pixel.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import CORAL, IGNORE
from .engine import iou_from_cm


def coverage(mask):
    """Copertura in % di una maschera 0/1/255 (o di una predizione con la maschera GT per V).
    NaN se l'area di valutazione è vuota."""
    valid = mask != IGNORE
    n = int(valid.sum())
    if n == 0:
        return float("nan")
    return 100.0 * int((mask[valid] == CORAL).sum()) / n


def coverage_mae(cov_pred, cov_gt):
    """MAE in punti percentuali: media di |cop_pred - cop_gt| sulle immagini."""
    return float(np.mean(np.abs(np.asarray(cov_pred) - np.asarray(cov_gt))))


@torch.no_grad()
def evaluate_coverage(model, loader, threshold=0.5, temperature=1.0, soft=False, transform=None):
    """Per ogni immagine: copertura annotata e stimata; più la IoU globale.
    `transform` (facoltativo) si applica agli input normalizzati, per le degradazioni.
    Restituisce un DataFrame con colonne cop_gt, cop_pred (una riga per immagine)
    e la IoU del corallo.

    p = softmax(s / T) del corallo per pixel; predizione binaria = p >= threshold.
    soft=False: cop_pred = % di pixel validi predetti corallo.
    soft=True:  cop_pred = media di p sui pixel validi (copertura morbida).
    La IoU usa sempre la predizione binaria, accumulata su tutte le immagini.
    """
    model.eval()
    dev = next(model.parameters()).device
    ds = loader.dataset
    ids = getattr(ds, "ids", list(range(len(ds))))
    sites = getattr(ds, "sites", [None] * len(ds))
    cm = torch.zeros(2, 2, dtype=torch.long)       # righe = GT, colonne = predizione
    righe, vuote, k = [], 0, 0
    for x, y in loader:
        if transform is not None:
            x = transform(x)
        s = model(x.to(dev))["out"].float().cpu()                 # logit [B, 2, H, W]
        p = (s / temperature).softmax(1)[:, CORAL]                 # [B, H, W]
        pred = (p >= threshold).long()
        for i in range(len(y)):
            valid = y[i] != IGNORE
            gt_v, pred_v = y[i][valid], pred[i][valid]
            cm += torch.bincount(gt_v * 2 + pred_v, minlength=4).view(2, 2)
            if valid.sum() == 0:
                vuote += 1
            else:
                stima = p[i][valid].mean() if soft else pred_v.float().mean()
                righe.append({"id": ids[k], "sito": sites[k],
                              "cop_gt": coverage(y[i]), "cop_pred": 100.0 * float(stima)})
            k += 1
    tabella = pd.DataFrame(righe)
    tabella.attrs["roi_vuote"] = vuote
    return tabella, iou_from_cm(cm)


def best_threshold(model, loader, grid=np.linspace(0.05, 0.95, 19)):
    """Soglia che minimizza il MAE della copertura sulla validation."""
    mae = []
    for t in grid:
        tab, _ = evaluate_coverage(model, loader, threshold=float(t))
        mae.append(coverage_mae(tab["cop_pred"], tab["cop_gt"]))
    return float(grid[int(np.argmin(mae))])


@torch.no_grad()
def fit_temperature(model, loader, grid=np.arange(0.25, 5.001, 0.05)):
    """T > 0 che minimizza la NLL sui pixel validi di validation.

    Si raccolgono una volta i logit dei pixel validi, poi per ogni T della griglia
    si calcola la NLL media (cross-entropy di softmax(s / T)) e si tiene la minima.
    """
    model.eval()
    dev = next(model.parameters()).device
    logit, target = [], []
    for x, y in loader:
        s = model(x.to(dev))["out"].float().cpu()                 # [B, 2, H, W]
        valid = y != IGNORE
        logit.append(s.permute(0, 2, 3, 1)[valid])                 # [N_validi, 2]
        target.append(y[valid])
    logit, target = torch.cat(logit), torch.cat(target)
    nll = [F.cross_entropy(logit / t, target).item() for t in grid]
    best = int(np.argmin(nll))
    if best in (0, len(grid) - 1):
        print(f"Attenzione: T = {grid[best]:.2f} è al bordo della griglia, allargarla.")
    return float(grid[best])
