"""Controllo del codice su dati sintetici (non fa parte della demo).

    python -m tests.smoke_test            # su Colab: pesi preaddestrati
    python -m tests.smoke_test --no-pretrained --size 128

Verifica: forma dell'output, tre loss, training + checkpoint, overfit su un batch,
backbone congelato, degradazioni. Se l'overfit non scende quasi a zero, c'è un errore nel ciclo."""
import argparse, tempfile

import torch
from torch.utils.data import DataLoader, Dataset

from p09.config import BASE_CFG, IGNORE, device, set_seed
from p09.engine import evaluate, load_checkpoint, train
from p09.losses import SegLoss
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
        evaluate(m2, va, SegLoss("ce").to(dev))
    print("3. training, checkpoint e ricarica OK")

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


if __name__ == "__main__":
    main()
