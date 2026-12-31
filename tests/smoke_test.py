"""Controllo del codice su dati sintetici (non fa parte della demo).

    python -m tests.smoke_test            # su Colab: pesi preaddestrati
    python -m tests.smoke_test --no-pretrained --size 128

Verifica: forma dell'output, tre loss, training + checkpoint, overfit su un batch,
backbone congelato, degradazioni, metriche della copertura. Se l'overfit non scende quasi
a zero, c'è un errore nel ciclo."""
import argparse, math, tempfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from p09.config import BASE_CFG, IGNORE, device, set_seed
from p09.data import _quote_uguali, scegli_campioni
from p09.engine import evaluate, load_checkpoint, train
from p09.losses import SegLoss
from p09.metrics import (best_threshold, coverage, coverage_mae, evaluate_coverage, f1_from_cm,
                         fit_temperature, per_sito, riassunto)
from p09.model import build_model
from p09.robustness import DEGRADATIONS, paired_table


class Synthetic(Dataset):
    """Ellisse 'corallo' più rossa dello sfondo, bordo sinistro fuori area."""

    def __init__(self, n, size, seed):
        self.n, self.size, self.seed = n, size, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 10_000 + i)
        s = self.size
        yy, xx = torch.meshgrid(torch.arange(s), torch.arange(s), indexing="ij")
        cy, cx = torch.randint(s // 4, 3 * s // 4, (2,), generator=g)
        ry, rx = torch.randint(s // 10, s // 4, (2,), generator=g)
        coral = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1
        img = torch.rand(3, s, s, generator=g) * 0.3
        img[0][coral] += 0.6
        mask = coral.long()
        mask[:, : s // 16] = IGNORE
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (img.clamp(0, 1) - mean) / std, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    pre, dev = not a.no_pretrained, device()
    cfg = {**BASE_CFG, "img_size": a.size, "epochs": 2}

    m = build_model(2, pretrained=pre).to(dev)
    out = m(torch.rand(2, 3, a.size, a.size, device=dev))["out"]
    assert out.shape == (2, 2, a.size, a.size), out.shape
    print("1. output", tuple(out.shape), "OK")

    lg, tg = torch.randn(2, 2, 8, 8), torch.randint(0, 2, (2, 8, 8))
    tg[:, 0] = IGNORE
    for k in ["ce", "wce", "ce_dice"]:
        v = float(SegLoss(k, coral_weight=3.0)(lg, tg))
        assert v == v and v > 0
    print("2. tre loss OK")

    tr = DataLoader(Synthetic(16, a.size, 1), batch_size=8, shuffle=True)
    va = DataLoader(Synthetic(8, a.size, 2), batch_size=8)
    with tempfile.TemporaryDirectory() as d:
        train(cfg, tr, va, "smoke", out_dir=d, pretrained=pre, verbose=False)
        m2, ck = load_checkpoint(f"{d}/checkpoints/smoke_best.pt", dev)
        _, iou_engine, _ = evaluate(m2, va, SegLoss("ce").to(dev))
        tab, iou = evaluate_coverage(m2, va)
        assert len(tab) == 8 and tab.attrs["roi_vuote"] == 0
        assert abs(iou - iou_engine) < 1e-9, "IoU diversa da quella di engine.evaluate"
        tp, fp, fn = tab["tp"].sum(), tab["fp"].sum(), tab["fn"].sum()
        assert (tab["tp"] + tab["fn"] == tab["px_corallo_gt"]).all()
        assert abs(tp / (tp + fp + fn) - iou) < 1e-9, "TP/FP/FN per immagine non sommano alla IoU globale"
        tau, T = best_threshold(m2, va, grid=np.array([0.3, 0.5, 0.7])), fit_temperature(m2, va)
        soft, _ = evaluate_coverage(m2, va, soft=True, temperature=T)
        assert tau in (0.3, 0.5, 0.7) and T > 0 and soft["cop_pred"].between(0, 100).all()
        assert 0 <= tab.attrs["f1"] <= 1 and riassunto(tab)["immagini"] == 8
    print("3. training, checkpoint e ricarica OK; copertura, soglia e temperatura OK")

    set_seed()
    m = build_model(2, pretrained=pre).to(dev).train()
    xb, yb = next(iter(tr))
    xb, yb = xb.to(dev), yb.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    lf = SegLoss("ce").to(dev)
    for _ in range(60):
        opt.zero_grad()
        loss = lf(m(xb)["out"], yb)
        loss.backward()
        opt.step()
    print(f"4. overfit su un batch: loss finale {loss.item():.4f}",
          "OK" if loss.item() < 0.05 else "ATTENZIONE: troppo alta")

    # backbone congelato: dopo un passo i pesi e le statistiche BN del backbone non cambiano
    from p09.model import set_train_mode
    m = build_model(2, pretrained=pre, freeze_backbone=True).to(dev)
    before = {k: v.clone() for k, v in m.backbone.state_dict().items()}
    head = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(head, lr=1e-3)
    set_train_mode(m, True)
    opt.zero_grad(); lf(m(xb)["out"], yb).backward(); opt.step()
    after = m.backbone.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before), "il backbone è cambiato"
    print("5. backbone congelato: invariato dopo un passo OK")

    x = torch.rand(3, 32, 32)
    for name, f in DEGRADATIONS.items():
        y = f(x)
        assert y.shape == x.shape and 0 <= y.min() and y.max() <= 1
    assert paired_table([1, 1, 0], [1, 0, 1])["regressioni"] == 1
    print("6. degradazioni e confronto appaiato OK")

    # Metriche su casi fatti a mano
    m = torch.tensor([[1, 0], [IGNORE, 1]])
    assert abs(coverage(m) - 100 * 2 / 3) < 1e-9          # 2 corallo su 3 pixel validi
    assert math.isnan(coverage(torch.full((2, 2), IGNORE)))  # ROI vuota
    assert coverage_mae([coverage(m)], [coverage(m)]) == 0  # maschera confrontata con se stessa
    assert coverage_mae([10, 50], [20, 45]) == 7.5
    assert abs(f1_from_cm([[4, 2], [1, 3]]) - 6 / 9) < 1e-9  # TN 4, FP 2, FN 1, TP 3
    # foto A: 100 px validi, 50 corallo (stimati 60); foto B: 900 px, 90 corallo (stimati 90)
    tab = pd.DataFrame({"sito": ["a", "b"], "cop_gt": [50.0, 10.0], "cop_pred": [60.0, 10.0],
                        "px_validi": [100, 900], "px_corallo_gt": [50, 90], "px_corallo_pred": [60, 90],
                        "tp": [45, 80], "fp": [15, 10], "fn": [5, 10]})
    r = riassunto(tab)
    assert (r["MAE [pp]"], r["bias [pp]"], r["media % GT"], r["globale % GT"]) == (5, 5, 30, 14)
    assert abs(r["globale % stimata"] - 15) < 1e-9 and len(per_sito(tab)) == 2
    assert abs(per_sito(tab).loc["a", "IoU corallo"] - 45 / 65) < 1e-9   # TP / (TP + FP + FN)
    # Split: quote uguali e nessun sito in due split
    assert _quote_uguali({"a": 2, "b": 10, "c": 10}, 12) == {"a": 2, "b": 5, "c": 5}
    meta = [{"stem": f"{s}_{i:03d}", "site": s, "official_split": sp}
            for s, sp, n in [("s1", "train", 9), ("s2", "train", 3), ("s3", "validation", 5),
                             ("s2", "validation", 1), ("s4", "test", 4)] for i in range(n)]
    sc = scegli_campioni(meta, {"train": 6, "validation": 4, "test": 2})
    siti = {sp: {m["site"] for m in sc if m["official_split"] == sp} for sp in ["train", "validation", "test"]}
    assert siti == {"train": {"s1", "s2"}, "validation": {"s3"}, "test": {"s4"}}, siti
    print("7. copertura, MAE e scelta dello split OK")


if __name__ == "__main__":
    main()
