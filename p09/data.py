"""Dati CoralscapesV2 — parte di Alessandro.

Contratto concordato (da rispettare perché il resto del codice funzioni):
- ogni Dataset espone `ids`: gli identificativi delle immagini, nello stesso ordine di __getitem__
- ogni elemento del Dataset restituisce (image, mask)
  image: float32 [3, H, W], normalizzata con media e std ImageNet
  mask:  int64   [H, W] con 0 = altro, 1 = corallo, 255 = fuori area di valutazione
- split per sito, salvato in data/split.json: {"train": [...], "val": [...], "test": [...]}
- frequenza del corallo sul solo training, salvata in data/stats.json

Alla prima chiamata, make_loaders prepara i dati (prepara_dati) e li salva in `root`:
  images/<id>.png   immagine RGB ridimensionata (lato lungo = img_size)
  masks/<id>.png    maschera P09: 0 altro, 1 corallo, 255 fuori area di valutazione
  labels/<id>.png   ID nativi 0-95, per l'analisi degli errori per stato del corallo
  manifest.csv, split.json, stats.json
"""

import hashlib, io, json, os, sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import CORAL, IGNORE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPPA = os.path.join(REPO_DIR, "mappa_coralscapes_v2.json")    # file del docente, non modificato
TARGET = {"train": 300, "validation": 80, "test": 150}          # immagini per split (catalogo P09)
SPLIT_NAME = {"train": "train", "validation": "val", "test": "test"}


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


# ---------------------------------------------------------------------------
# 1. Scelta del sottoinsieme: split per sito
# ---------------------------------------------------------------------------

def scegli_campioni(meta, target=TARGET):
    """meta: lista di dict {stem, site, official_split, ...}, una voce per immagine.

    1. Un sito presente in più split ufficiali resta solo in quello dove ha più immagini
       (in CoralscapesV2: site30, tenuto in validation; le sue 55 immagini di train si scartano).
    2. Dentro ogni split, stessa quota di immagini per ogni sito (quanto possibile).
    3. Dentro ogni sito, fotogrammi a passo fisso nell'ordine dei nomi: si evitano
       fotogrammi consecutivi quasi identici. Nessuna scelta casuale.
    """
    conta = {}                                   # (split, sito) -> numero di immagini
    for m in meta:
        k = (m["official_split"], m["site"])
        conta[k] = conta.get(k, 0) + 1
    proprietario = {}                            # sito -> split dove ha più immagini
    for (sp, site), n in conta.items():
        if site not in proprietario or n > conta[(proprietario[site], site)]:
            proprietario[site] = sp
    tenuti = [m for m in meta if proprietario[m["site"]] == m["official_split"]]

    scelti = []
    for sp, n in target.items():
        per_sito = {}
        for m in tenuti:
            if m["official_split"] == sp:
                per_sito.setdefault(m["site"], []).append(m)
        quota = _quote_uguali({s: len(v) for s, v in per_sito.items()}, n)
        for s in sorted(per_sito):
            fotogrammi = sorted(per_sito[s], key=lambda m: m["stem"])
            scelti += _passo_fisso(fotogrammi, quota[s])
    return scelti


def siti_condivisi(meta):
    """Siti presenti in più split ufficiali, con le immagini in ciascuno: da riportare
    come limite. Es.: {"site30": {"train": 55, "validation": 134}}."""
    conta = {}
    for m in meta:
        conta.setdefault(m["site"], {}).setdefault(m["official_split"], 0)
        conta[m["site"]][m["official_split"]] += 1
    return {s: c for s, c in sorted(conta.items()) if len(c) > 1}


def _quote_uguali(disponibili, totale):
    """Divide `totale` fra i siti in parti il più possibile uguali, senza superare
    le immagini disponibili di ciascun sito. Es.: {a: 2, b: 10, c: 10}, 12 -> {a: 2, b: 5, c: 5}."""
    quota = {s: 0 for s in disponibili}
    resto = min(totale, sum(disponibili.values()))
    while resto > 0:
        aperti = [s for s in sorted(disponibili) if quota[s] < disponibili[s]]
        parte = max(1, resto // len(aperti))
        for s in aperti:
            aggiunta = min(parte, disponibili[s] - quota[s], resto)
            quota[s] += aggiunta
            resto -= aggiunta
            if resto == 0:
                break
    return quota


def _passo_fisso(elementi, k):
    """k elementi equidistanti (primo e ultimo inclusi)."""
    if k >= len(elementi):
        return list(elementi)
    idx = np.linspace(0, len(elementi) - 1, k).round().astype(int)
    return [elementi[i] for i in idx]


# ---------------------------------------------------------------------------
# 2. Preparazione dei dati (una volta sola, poi restano su Drive)
# ---------------------------------------------------------------------------

def prepara_dati(root="data", img_size=512, target=TARGET):
    """Scarica il sottoinsieme da HuggingFace, rimappa le maschere e salva tutto in `root`.

    Legge direttamente i file Parquet della revisione fissata, e solo i blocchi
    (row group) che contengono le immagini scelte: i byte sono quelli originali.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    sys.path.insert(0, REPO_DIR)
    from applica_mappa_coralscapes import semantic_target     # remap del docente

    with open(MAPPA, encoding="utf-8") as f:
        mappa = json.load(f)
    ds = mappa["dataset"]
    base = f"datasets/{ds['repo_id']}@{ds['revision']}/{ds['configuration']}/"
    source_url = f"https://huggingface.co/datasets/{ds['repo_id']}/tree/{ds['revision']}"
    fs = HfFileSystem()

    # a) metadati di tutte le immagini: nome, sito, split ufficiale, posizione nel Parquet
    meta = []
    for path in sorted(fs.ls(base, detail=False)):
        pf = pq.ParquetFile(fs.open(path, block_size=2**20))
        split = os.path.basename(path).split("-")[0]           # train / validation / test
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=["stem", "site"]).to_pylist():
                meta.append({"stem": r["stem"], "site": str(r["site"]), "official_split": split,
                             "file": path, "row_group": rg})
    scelti = {m["stem"]: m for m in scegli_campioni(meta, target)}
    print(f"Metadati: {len(meta)} immagini; scelte {len(scelti)}")

    # b) download, remap e ridimensionamento
    for d in ("images", "masks", "labels"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    blocchi = sorted({(m["file"], m["row_group"]) for m in scelti.values()})
    righe = []
    for path, rg in blocchi:
        pf = pq.ParquetFile(fs.open(path, block_size=2**20))
        for ex in pf.read_row_group(rg, columns=["image", "label", "stem"]).to_pylist():
            m = scelti.get(ex["stem"])
            if m is None:
                continue
            img_bytes = ex["image"]["bytes"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            native = np.asarray(Image.open(io.BytesIO(ex["label"]["bytes"])))
            assert native.shape == (img.height, img.width), f"{m['stem']}: dimensioni diverse"
            mask = semantic_target(native, mappa["label_map"], "coral_binary")

            w = img_size                                        # lato lungo = img_size
            h = round(img_size * img.height / img.width)
            img = img.resize((w, h), Image.BILINEAR)            # intensità: interpolazione bilineare
            mask = Image.fromarray(mask).resize((w, h), Image.NEAREST)        # classi: nearest
            native = Image.fromarray(native).resize((w, h), Image.NEAREST)

            sid = m["stem"]
            img.save(os.path.join(root, "images", f"{sid}.png"))
            mask.save(os.path.join(root, "masks", f"{sid}.png"))
            native.save(os.path.join(root, "labels", f"{sid}.png"))
            mask = np.asarray(mask)
            righe.append({"sample_id": sid, "path": f"data/images/{sid}.png", "group_id": m["site"],
                          "split": SPLIT_NAME[m["official_split"]], "source_url": source_url,
                          "license": ds["license"], "label_path": f"data/masks/{sid}.png",
                          "sha256": hashlib.sha256(img_bytes).hexdigest(),
                          "roi_pixels": int((mask != IGNORE).sum()),
                          "coral_pixels": int((mask == CORAL).sum())})
        print(f"  scaricate {len(righe)}/{len(scelti)}")
    assert len(righe) == len(scelti), "alcune immagini scelte non sono state trovate"

    # c) manifest, split e statistiche del solo training
    man = pd.DataFrame(righe)
    man["split"] = pd.Categorical(man["split"], ["train", "val", "test"])
    man = man.sort_values(["split", "sample_id"])
    for sito, splits in man.groupby("group_id", observed=True)["split"].unique().items():
        assert len(splits) == 1, f"il sito {sito} è in più split"
    man.to_csv(os.path.join(root, "manifest.csv"), index=False)

    tr = man[man["split"] == "train"]
    coral, roi = int(tr["coral_pixels"].sum()), int(tr["roi_pixels"].sum())
    stats = {"calcolato_su": "train", "img_size": img_size, "revisione": ds["revision"],
             "pixel_corallo": coral, "pixel_altro": roi - coral, "freq_corallo": coral / roi,
             # limite: ogni sito condiviso resta solo nello split dove ha più immagini
             "siti_condivisi_fra_split_ufficiali": siti_condivisi(meta)}
    with open(os.path.join(root, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    split = {sp: man.loc[man["split"] == sp, "sample_id"].tolist() for sp in ["train", "val", "test"]}
    with open(os.path.join(root, "split.json"), "w") as f:     # scritto per ultimo: dati pronti
        json.dump(split, f, indent=2)
    print({sp: len(v) for sp, v in split.items()})


# ---------------------------------------------------------------------------
# 3. Dataset e DataLoader
# ---------------------------------------------------------------------------

class CoralDataset(Dataset):
    """Immagini e maschere P09 di uno split. Con augment=True, ribaltamento orizzontale
    casuale applicato insieme a immagine e maschera (stessa geometria)."""

    def __init__(self, root, split, augment=False):
        with open(os.path.join(root, "split.json")) as f:
            self.ids = json.load(f)[split]
        sito = pd.read_csv(os.path.join(root, "manifest.csv")).set_index("sample_id")["group_id"]
        self.sites = [sito[i] for i in self.ids]
        self.root, self.augment = root, augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        img = Image.open(os.path.join(self.root, "images", f"{sid}.png")).convert("RGB")
        mask = Image.open(os.path.join(self.root, "masks", f"{sid}.png"))
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)  # [3, H, W]
        y = torch.from_numpy(np.asarray(mask).astype(np.int64))                          # [H, W]
        if self.augment and torch.rand(1).item() < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        return normalize(x), y


def make_loaders(cfg, root="data"):
    """Restituisce (train_loader, val_loader, test_loader); val e test con shuffle=False."""
    if not os.path.exists(os.path.join(root, "split.json")):
        prepara_dati(root, cfg["img_size"])
    with open(os.path.join(root, "stats.json")) as f:
        size = json.load(f)["img_size"]
    if size != cfg["img_size"]:
        raise ValueError(f"I dati in {root} sono a {size} px, la config chiede {cfg['img_size']}: "
                         f"cancellare {root}/split.json per prepararli di nuovo.")
    # ordine dei batch ripetibile a parità di corse già eseguite nella sessione:
    # il seed è dato una volta qui e il generatore avanza da una corsa all'altra
    g = torch.Generator().manual_seed(cfg["seed"])
    bs = cfg["batch_size"]
    train = DataLoader(CoralDataset(root, "train", augment=True), bs, shuffle=True, generator=g,
                       num_workers=2)
    val = DataLoader(CoralDataset(root, "val"), bs, shuffle=False, num_workers=2)
    test = DataLoader(CoralDataset(root, "test"), bs, shuffle=False, num_workers=2)
    return train, val, test


# ---------------------------------------------------------------------------
# 4. Riassunti
# ---------------------------------------------------------------------------

def split_summary(root="data"):
    """DataFrame con, per ogni split: siti, immagini, pixel validi, % di pixel di corallo.
    Per il test si riportano solo siti e immagini: le sue maschere non si guardano
    fino alla valutazione finale."""
    man = pd.read_csv(os.path.join(root, "manifest.csv"))
    righe = []
    for sp in ["train", "val", "test"]:
        d = man[man["split"] == sp]
        r = {"split": sp, "siti": d["group_id"].nunique(), "immagini": len(d)}
        if sp != "test":
            pieni = d[d["roi_pixels"] > 0]
            r["ROI vuote"] = int((d["roi_pixels"] == 0).sum())
            r["pixel validi"] = int(d["roi_pixels"].sum())
            r["% corallo (pixel)"] = 100 * d["coral_pixels"].sum() / d["roi_pixels"].sum()
            r["% corallo (media immagini)"] = (100 * pieni["coral_pixels"] / pieni["roi_pixels"]).mean()
        righe.append(r)
    return pd.DataFrame(righe).set_index("split")


def dhash(path, size=8):
    """Impronta percettiva dHash (L16 §16.3): immagine in grigio ridotta a (size+1) x size pixel,
    un bit per ogni coppia di pixel vicini sulla stessa riga (1 se il sinistro è più chiaro).
    Restituisce size*size valori booleani (64 bit con size = 8)."""
    g = np.asarray(Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return (g[:, :-1] > g[:, 1:]).ravel()


def quasi_duplicati(root="data", soglia=10):
    """Screening dei quasi duplicati con dHash: per ogni coppia di split (e dentro ogni split)
    distanza di Hamming minima fra le impronte e numero di coppie con distanza <= soglia.
    Usa solo le immagini, mai le maschere. Restituisce (riassunto, elenco delle coppie sotto soglia)."""
    man = pd.read_csv(os.path.join(root, "manifest.csv"))
    ids = {sp: man.loc[man["split"] == sp, "sample_id"].tolist() for sp in ["train", "val", "test"]}
    h = {sp: np.stack([dhash(os.path.join(root, "images", f"{i}.png")) for i in v]) for sp, v in ids.items()}
    righe, coppie = [], []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test"),
                 ("train", "train"), ("val", "val"), ("test", "test")]:
        dist = (h[a][:, None, :] != h[b][None, :, :]).sum(-1)      # [n_a, n_b] bit diversi
        if a == b:                                                # stessa coppia una volta sola
            ia, ib = np.triu_indices(len(dist), k=1)
        else:
            ia, ib = np.indices(dist.shape).reshape(2, -1)
        d = dist[ia, ib]
        sotto = d <= soglia
        righe.append({"split": f"{a}–{b}", "coppie confrontate": len(d), "distanza minima": int(d.min()),
                      f"coppie con distanza ≤ {soglia}": int(sotto.sum())})
        coppie += [{"split": f"{a}–{b}", "id_a": ids[a][x], "id_b": ids[b][y], "distanza": int(z)}
                   for x, y, z in zip(ia[sotto], ib[sotto], d[sotto])]
    elenco = pd.DataFrame(coppie, columns=["split", "id_a", "id_b", "distanza"])
    return pd.DataFrame(righe).set_index("split"), elenco


def coral_weight(root="data"):
    """Peso del corallo per 'wce', dalle frequenze del solo training:
    pixel di altro / pixel di corallo (la classe 'altro' ha peso 1)."""
    with open(os.path.join(root, "stats.json")) as f:
        s = json.load(f)
    return s["pixel_altro"] / s["pixel_corallo"]


def salva_overlay(root="data", out="results/overlay_controllo.png", n=30, seed=0):
    """Controllo visivo della maschera: n immagini di train e validation (mai test),
    scelte a caso con seme fisso; corallo in rosso, fuori area di valutazione in grigio.
    Salva una griglia PNG e restituisce gli id mostrati."""
    import matplotlib.pyplot as plt
    from .viz import overlay

    man = pd.read_csv(os.path.join(root, "manifest.csv"))
    scelti = man[man["split"] != "test"].sample(n=n, random_state=seed)
    fig, axes = plt.subplots((n + 4) // 5, 5, figsize=(20, 2.2 * ((n + 4) // 5)))
    for ax, (_, r) in zip(axes.flat, scelti.iterrows()):
        sid = r["sample_id"]
        img = np.asarray(Image.open(os.path.join(root, "images", f"{sid}.png")).convert("RGB")) / 255
        mask = np.asarray(Image.open(os.path.join(root, "masks", f"{sid}.png")))
        cop = f"{100 * r['coral_pixels'] / r['roi_pixels']:.1f}%" if r["roi_pixels"] else "ROI vuota"
        ax.imshow(overlay(img, mask))
        ax.text(4, 4, f"{r['split']} · {r['group_id']} · {cop}", fontsize=9, va="top",
                color="white", bbox={"facecolor": "black", "alpha": 0.6, "linewidth": 0})
    for ax in axes.flat:
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99, wspace=0.03, hspace=0.05)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return scelti["sample_id"].tolist()
