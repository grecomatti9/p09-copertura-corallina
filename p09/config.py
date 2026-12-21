"""Configurazione comune, seed e registrazione dell'ambiente."""
import json, os, platform, random

import numpy as np
import torch
import torchvision

SEED = 20261216
CORAL, OTHER, IGNORE = 1, 0, 255          # valori delle maschere

# Tutto ciò che resta fisso fra le varianti (giornate 6-10): si cambia solo "loss".
BASE_CFG = {
    "img_size": 512,         # lato lungo 384-512 secondo la scheda
    "num_classes": 2,
    "freeze_backbone": True, # scheda P09: backbone congelato, si addestra la testa binaria
    "ignore_index": IGNORE,
    "batch_size": 8,
    "epochs": 30,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "loss": "ce",            # "ce" | "wce" | "ce_dice"
    "coral_weight": None,    # per "wce": dalle frequenze del solo training
    "dice_lambda": 1.0,      # per "ce_dice": scelto sulla validation
    "amp": True,
    "seed": SEED,
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def environment(path="results/env.json"):
    """Versioni e hardware della corsa, salvati accanto ai risultati."""
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seed": SEED,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(env, f, indent=2)
    return env
