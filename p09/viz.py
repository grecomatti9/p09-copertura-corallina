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


def show_example(image, gt, pred, title="", iou=None, cov_gt=None, cov_pred=None):
    """Immagine · annotazione · predizione, con area fuori valutazione in grigio."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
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


def plot_curves(logs, metric="val_iou", ylabel="IoU corallo (validation)"):
    """logs: {tag: lista di righe del log di training}."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for tag, log in logs.items():
        ax.plot([r["epoch"] for r in log], [r[metric] for r in log], marker="o", ms=3, label=tag)
    ax.set_xlabel("Epoca"); ax.set_ylabel(ylabel); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
