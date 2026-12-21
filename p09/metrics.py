"""Metriche ufficiali e stime della copertura — parte di Alessandro.

- IoU del corallo dalla matrice di confusione accumulata sul test
- copertura per immagine: 100 * |corallo ∩ V| / |V|, con V = area di valutazione
- MAE della copertura in punti percentuali
- estensione 2: soglia di validation e copertura morbida dopo temperature scaling
"""


import numpy as np


def coverage(mask):
    """Copertura in % di una maschera 0/1/255 (o di una predizione con la maschera GT per V)."""
    raise NotImplementedError("Da completare da Alessandro.")


def coverage_mae(cov_pred, cov_gt):
    """MAE in punti percentuali: media di |cop_pred - cop_gt| sulle immagini."""
    raise NotImplementedError("Da completare da Alessandro.")


def evaluate_coverage(model, loader, threshold=0.5, temperature=1.0, soft=False, transform=None):
    """Per ogni immagine: copertura annotata e stimata; più la IoU globale.
    `transform` (facoltativo) si applica agli input normalizzati, per le degradazioni.
    Restituisce un DataFrame con colonne cop_gt, cop_pred (una riga per immagine)
    e la IoU del corallo."""
    raise NotImplementedError("Da completare da Alessandro.")


def fit_temperature(model, loader):
    """T > 0 che minimizza la NLL sui pixel validi di validation."""
    raise NotImplementedError("Da completare da Alessandro.")


def best_threshold(model, loader, grid=np.linspace(0.05, 0.95, 19)):
    """Soglia che minimizza il MAE della copertura sulla validation."""
    raise NotImplementedError("Da completare da Alessandro.")
