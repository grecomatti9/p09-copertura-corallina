"""Estensione 3: degradazioni controllate e confronto appaiato.
Le degradazioni agiscono sull'immagine in [0, 1], prima della normalizzazione."""
import torch
import torch.nn.functional as F


def blur3x3(img):
    """Media 3x3 per canale, bordi replicati. img: [3, H, W] o [B, 3, H, W] in [0, 1]."""
    x = img.unsqueeze(0) if img.dim() == 3 else img
    k = torch.full((x.shape[1], 1, 3, 3), 1 / 9, dtype=x.dtype)
    y = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=x.shape[1])
    return y.squeeze(0) if img.dim() == 3 else y


def contrast(img, factor=0.6):
    """Contrasto ridotto attorno alla media di ogni immagine."""
    dims = (-3, -2, -1)
    mean = img.mean(dim=dims, keepdim=True)
    return (mean + factor * (img - mean)).clamp(0, 1)


DEGRADATIONS = {"originale": lambda x: x, "blur 3x3": blur3x3, "contrasto 0.6": contrast}


def paired_table(ok_ref, ok_deg):
    """Confronto appaiato per immagine. ok_*: liste di bool (immagine 'corretta'
    secondo un criterio dichiarato, es. errore di copertura <= 5 punti)."""
    t = {"corretto→corretto": 0, "corretto→errato": 0, "errato→corretto": 0, "errato→errato": 0}
    for a, b in zip(ok_ref, ok_deg):
        key = ("corretto" if a else "errato") + "→" + ("corretto" if b else "errato")
        t[key] += 1
    t["regressioni"], t["recuperi"] = t["corretto→errato"], t["errato→corretto"]
    return t
