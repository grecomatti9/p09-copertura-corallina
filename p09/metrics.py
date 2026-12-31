"""Metriche ufficiali e stime della copertura — parte di Alessandro.

- IoU e F1 del corallo dalla matrice di confusione accumulata
- copertura per immagine: 100 * |corallo ∩ V| / |V|, con V = area di valutazione
- MAE e bias della copertura in punti percentuali; media delle percentuali e rapporto
  globale dei pixel; le stesse misure per sito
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


def f1_from_cm(cm):
    """F1 (= Dice) del corallo: 2 TP / (2 TP + FP + FN). Righe = GT, colonne = predizione."""
    tp, fp, fn = int(cm[CORAL][CORAL]), int(cm[1 - CORAL][CORAL]), int(cm[CORAL][1 - CORAL])
    return 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else float("nan")


@torch.no_grad()
def evaluate_coverage(model, loader, threshold=0.5, temperature=1.0, soft=False, transform=None):
    """Per ogni immagine: copertura annotata e stimata; più la IoU globale.
    `transform` (facoltativo) si applica agli input normalizzati, per le degradazioni.
    Restituisce un DataFrame con colonne cop_gt, cop_pred (una riga per immagine)
    e la IoU del corallo. La tabella ha anche id, sito e i conteggi dei pixel
    (px_validi, px_corallo_gt, px_corallo_pred; tp, fp, fn della predizione binaria,
    per la IoU per sito), e negli attrs roi_vuote, f1 e la matrice di confusione cm.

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
            n = int(valid.sum())
            if n == 0:
                vuote += 1
            else:
                # pixel stimati corallo: contati sopra soglia, oppure somma delle probabilità
                stimati = float(p[i][valid].sum()) if soft else int(pred_v.sum())
                gt_pos, pred_pos = int((gt_v == CORAL).sum()), int(pred_v.sum())
                tp = int(((gt_v == CORAL) & (pred_v == 1)).sum())   # sempre dalla predizione binaria
                righe.append({"id": ids[k], "sito": sites[k],
                              "cop_gt": coverage(y[i]), "cop_pred": 100.0 * stimati / n,
                              "px_validi": n, "px_corallo_gt": gt_pos, "px_corallo_pred": stimati,
                              "tp": tp, "fp": pred_pos - tp, "fn": gt_pos - tp})
            k += 1
    tabella = pd.DataFrame(righe)
    tabella.attrs.update({"roi_vuote": vuote, "f1": f1_from_cm(cm), "cm": cm.tolist()})
    return tabella, iou_from_cm(cm)


def riassunto(tabella):
    """Misure della copertura su un insieme di immagini (una tabella di evaluate_coverage).

    errore = cop_pred - cop_gt per immagine, in punti percentuali:
      MAE  = media di |errore|           (quanto si sbaglia)
      bias = media di errore, con segno  (> 0: sovrastima, < 0: sottostima)
    Due modi di riassumere la copertura dell'insieme:
      media delle percentuali = media di cop sulle immagini (ogni immagine pesa uguale)
      rapporto globale        = pixel corallo totali / pixel validi totali
    """
    err = tabella["cop_pred"] - tabella["cop_gt"]
    validi = tabella["px_validi"].sum()
    return {"immagini": len(tabella), "roi_vuote": tabella.attrs.get("roi_vuote", 0),
            "MAE [pp]": err.abs().mean(), "bias [pp]": err.mean(),
            "media % GT": tabella["cop_gt"].mean(), "media % stimata": tabella["cop_pred"].mean(),
            "globale % GT": 100 * tabella["px_corallo_gt"].sum() / validi,
            "globale % stimata": 100 * tabella["px_corallo_pred"].sum() / validi}


def per_sito(tabella):
    """riassunto() per ogni sito, più IoU e F1 del corallo del sito: TP, FP e FN sommati sulle
    sue immagini, cioè la matrice di confusione accumulata ristretta al sito (come la IoU globale,
    le immagini con più pixel contano di più). Una riga per sito."""
    righe = {}
    for sito, g in tabella.groupby("sito", dropna=False):
        tp, fp, fn = int(g["tp"].sum()), int(g["fp"].sum()), int(g["fn"].sum())
        righe[sito] = {"IoU corallo": tp / (tp + fp + fn) if (tp + fp + fn) else float("nan"),
                       "F1 corallo": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else float("nan"),
                       **riassunto(g)}
    return pd.DataFrame(righe).T.drop(columns="roi_vuote")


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
