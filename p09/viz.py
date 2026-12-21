"""Figure per il notebook, la demo e la relazione."""
import matplotlib.pyplot as plt
import numpy as np

from .config import CORAL, IGNORE

CORAL_RGB = np.array([240, 80, 84]) / 255      # palette dei notebook del corso
INVALID_RGB = np.array([0.55, 0.55, 0.55])


def overlay(image, mask, alpha=0.45):
    """image: [H, W, 3] in [0, 1]; mask con valori 0 / 1 / 255."""
    out = image.copy()
    coral, invalid = mask == CORAL, mask == IGNORE
    out[coral] = (1 - alpha) * out[coral] + alpha * CORAL_RGB
    out[invalid] = 0.35 * out[invalid] + 0.65 * INVALID_RGB
    return out


TP_RGB = np.array([220, 50, 47]) / 255      # corallo trovato
FP_RGB = np.array([250, 200, 40]) / 255     # corallo predetto ma assente
FN_RGB = np.array([40, 120, 230]) / 255     # corallo annotato ma non trovato


def error_overlay(image, gt, pred, alpha=0.55):
    """Errori della maschera predetta: veri positivi in rosso, falsi positivi in giallo,
    falsi negativi in blu; fuori area di valutazione in grigio."""
    out = image.copy()
    valid = gt != IGNORE
    g, p = (gt == CORAL) & valid, (pred == CORAL) & valid
    for sel, rgb in ((g & p, TP_RGB), (~g & p, FP_RGB), (g & ~p, FN_RGB)):
        out[sel] = (1 - alpha) * out[sel] + alpha * rgb
    out[~valid] = 0.35 * out[~valid] + 0.65 * INVALID_RGB
    return out


def show_example(image, gt, pred, title="", iou=None, cov_gt=None, cov_pred=None):
    """Immagine · annotazione · predizione, con area fuori valutazione in grigio."""
    h, w = gt.shape
    fig, ax = plt.subplots(1, 3, figsize=(15, 15 / 3 * h / w + 0.8))   # altezza dalle proporzioni
    pred_v = np.where(gt == IGNORE, IGNORE, pred)
    ax[0].imshow(image); ax[0].set_title("Immagine")
    t1 = "Annotazione" + (f" · copertura {cov_gt:.1f}%" if cov_gt is not None else "")
    ax[1].imshow(overlay(image, gt)); ax[1].set_title(t1)
    t2 = "Predizione"
    if cov_pred is not None:
        t2 += f" · copertura {cov_pred:.1f}%"
    if iou is not None:
        t2 += f" · IoU {iou:.3f}"
    ax[2].imshow(overlay(image, pred_v)); ax[2].set_title(t2)
    for a in ax:
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def mask_scores(gt, pred):
    """IoU del corallo e coperture (annotata, stimata) di una sola immagine, sui pixel validi."""
    valid = gt != IGNORE
    g, p = gt[valid] == CORAL, pred[valid] == CORAL
    union = np.logical_or(g, p).sum()
    iou = np.logical_and(g, p).sum() / union if union else float("nan")
    n = valid.sum()
    cov = (100 * g.sum() / n, 100 * p.sum() / n) if n else (float("nan"), float("nan"))
    return iou, cov[0], cov[1]


def plot_curves(logs, metric="val_iou", ylabel="IoU corallo (validation)"):
    """logs: {tag: lista di righe del log di training}."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for tag, log in logs.items():
        ax.plot([r["epoch"] for r in log], [r[metric] for r in log], marker="o", ms=3, label=tag)
    ax.set_xlabel("Epoca"); ax.set_ylabel(ylabel); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
