# P09 · Misurare la copertura corallina

Progetto finale di Computer Vision 2026/27 — Alessandro Boccadamo, Mattia Greco.

## Struttura

```
p09/
  config.py       configurazione comune, seed, versioni          (Mattia)
  model.py        LRASPP MobileNetV3 con testa corallo / altro   (Mattia)
  losses.py       CE, CE pesata, CE + soft Dice                  (Mattia)
  engine.py       training, validation, checkpoint, predizione   (Mattia)
  robustness.py   blur 3x3, contrasto 0.6, confronto appaiato    (Mattia)
  viz.py          figure per demo e relazione                    (Mattia)
  data.py         CoralscapesV2, remap, area valida, split       (Alessandro)
  metrics.py      copertura, MAE, soglia, temperatura            (Alessandro)
notebooks/
  P09_progetto.ipynb  il notebook completo del progetto
tests/
  smoke_test.py   controllo del codice su dati sintetici (non si presenta)
```

## Contratto fra i due filoni

- Maschere `int64 [H, W]`: 0 = altro, 1 = corallo, 255 = fuori area di valutazione.
- Immagini `float32 [3, H, W]` normalizzate ImageNet (`p09.data.normalize`).
- Split per sito in `data/split.json`; frequenza del corallo sul solo training in `data/stats.json`.

## Uso su Colab

```bash
git clone https://github.com/grecomatti9/p09-copertura-corallina.git
cd p09-copertura-corallina
python -m tests.smoke_test          # verifica del codice, ~1 minuto su T4
```

Poi aprire `notebooks/P09_progetto.ipynb`. La cella C04 collega Google Drive: `data/`, `results/`
e `checkpoints/` puntano a `MyDrive/P09`, così nulla si perde a fine sessione. Con `RUN_TRAINING = False` il notebook ricarica log e
checkpoint già salvati in `results/` e `checkpoints/`.

Le maschere binarie del test (consegna della traccia) finiscono in `results/masks/`:
un PNG per immagine (255 = corallo, 0 = altro) e `info.json` con loss e soglia usate.
