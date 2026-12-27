"""Analisi descrittive a scelte congelate: errori per classe nativa e stato del corallo,
incertezza per immagine e curva rischio-copertura. Nessuna funzione addestra o sceglie parametri."""
import json, os

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .config import CORAL, IGNORE
from .data import MAPPA

STATI = {"alive": "vivo", "bleached": "sbiancato", "dead": "morto",
         "algae_covered": "ricoperto da alghe", "unspecified": "non specificato"}


def classi_native():
    """Una riga per ID nativo (0-95): nome, stato del corallo, target P09 (0, 1 o 255)."""
    with open(MAPPA, encoding="utf-8") as f:
        m = json.load(f)["label_map"]
    tab = pd.DataFrame([{"id": int(k), "classe": v["name"], "stato": STATI.get(v["p09_status"], "non corallo"),
                         "target": v["p09_train_id"]} for k, v in m.items()])
    return tab.set_index("id").sort_index()


def leggi_etichetta(root, sid):
    """ID nativi 0-95 di un'immagine, salvati da prepara_dati in root/labels/."""
    path = os.path.join(root, "labels", f"{sid}.png")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Manca {path}: le etichette native si creano con prepara_dati(). "
                                f"Per rifarle, cancellare {root}/split.json e rieseguire C06.")
    return np.asarray(Image.open(path)).astype(np.int64)


def composizione_stati(root="data"):
    """% dei pixel di corallo annotato in ogni stato, per split (una riga per split)."""
    cl = classi_native()
    man = pd.read_csv(os.path.join(root, "manifest.csv"))
    righe = {}
    for sp in ["train", "val", "test"]:
        px = np.zeros(len(cl), dtype=np.int64)
        for sid in man.loc[man["split"] == sp, "sample_id"]:
            px += np.bincount(leggi_etichetta(root, sid).ravel(), minlength=len(cl))
        s = pd.Series(px, index=cl.index)[cl["target"] == CORAL].groupby(cl["stato"]).sum()
        righe[sp] = 100 * s / s.sum()
    return pd.DataFrame(righe).T.reindex(columns=list(STATI.values())).fillna(0.0)


@torch.no_grad()
def predetti_per_classe(model, loader, threshold=0.5):
    """Per ogni immagine e classe nativa: pixel validi e pixel predetti corallo.
    Il loader non deve mescolare. Si verifica che etichette native e maschera P09 coincidano."""
    model.eval()
    dev = next(model.parameters()).device
    ds, cl = loader.dataset, classi_native()
    target = cl["target"].to_numpy()
    righe, k = [], 0
    for x, y in loader:
        p = model(x.to(dev))["out"].float().cpu().softmax(1)[:, CORAL]
        pred = (p >= threshold).numpy()
        for i in range(len(y)):
            nat = leggi_etichetta(ds.root, ds.ids[k])
            assert np.array_equal(target[nat], y[i].numpy()), f"{ds.ids[k]}: etichetta e maschera diverse"
            valid = target[nat] != IGNORE
            tot = np.bincount(nat[valid], minlength=len(cl))
            cor = np.bincount(nat[valid & pred[i]], minlength=len(cl))
            righe += [{"id": ds.ids[k], "sito": ds.sites[k], "id_classe": c, "px": tot[c],
                       "px_pred": cor[c]} for c in np.flatnonzero(tot)]
            k += 1
    return pd.DataFrame(righe).join(cl, on="id_classe")


def riassunto_stati(tab):
    """Per ogni stato del corallo: supporto (pixel, immagini, siti) e % di pixel riconosciuti (recall)."""
    g = tab[tab["target"] == CORAL].groupby("stato")
    out = pd.DataFrame({"% del corallo": 100 * g["px"].sum() / g["px"].sum().sum(),
                        "immagini": g["id"].nunique(), "siti": g["sito"].nunique(),
                        "riconosciuto [%]": 100 * g["px_pred"].sum() / g["px"].sum()})
    return out.reindex([s for s in STATI.values() if s in out.index])


def falsi_positivi(tab):
    """Per ogni classe nativa «altro»: % dei suoi pixel presi per corallo e quota sul totale dei
    falsi positivi, in ordine decrescente di quota."""
    g = tab[tab["target"] == 1 - CORAL].groupby("classe")
    px, fp = g["px"].sum(), g["px_pred"].sum()
    out = pd.DataFrame({"% dell'area «altro»": 100 * px / px.sum(), "immagini": g["id"].nunique(),
                        "presa per corallo [%]": 100 * fp / px, "quota dei falsi positivi [%]": 100 * fp / fp.sum()})
    return out.sort_values("quota dei falsi positivi [%]", ascending=False)


@torch.no_grad()
def incertezza(model, loader, temperature=1.0):
    """Incertezza di ogni immagine: entropia media delle probabilità sui pixel validi, divisa per
    ln 2 (0 = rete sicura ovunque, 1 = probabilità 0,5 ovunque). Non usa le classi annotate, solo
    l'area di valutazione. Series indicizzata per id; le ROI vuote sono escluse."""
    model.eval()
    dev = next(model.parameters()).device
    ids, u, k = loader.dataset.ids, {}, 0
    for x, y in loader:
        logp = (model(x.to(dev))["out"].float().cpu() / temperature).log_softmax(1)
        h = -(logp.exp() * logp).sum(1) / np.log(2)                       # [B, H, W]
        for i in range(len(y)):
            valid = y[i] != IGNORE
            if valid.any():
                u[ids[k]] = float(h[i][valid].mean())
            k += 1
    return pd.Series(u, name="incertezza")


def curva_rischio(errore, punteggio):
    """Rischio (MAE) delle immagini tenute, dalla meno alla più incerta.
    Restituisce (quota di immagini tenute, MAE sulle tenute), un punto per immagine."""
    e = np.asarray(errore, dtype=float)[np.argsort(np.asarray(punteggio), kind="stable")]
    n = np.arange(1, len(e) + 1)
    return n / len(e), np.cumsum(e) / n
