# P09 · Misurare la copertura corallina

Progetto finale di Computer Vision 2026/27 (prof. Cosimo Distante) — Alessandro Boccadamo, Mattia Greco.

Una rete di segmentazione binaria (LRASPP MobileNetV3, backbone congelato) stima per ogni immagine di
CoralscapesV2 la frazione dell'area valutabile occupata dal corallo. Si confrontano cross-entropy standard,
cross-entropy pesata e cross-entropy + soft Dice; misure principali: IoU del corallo e MAE della copertura
in punti percentuali.

## Avvio su Google Colab

1. Aprire `notebooks/P09_progetto.ipynb` in Colab (*File → Apri blocco note → GitHub*), runtime **T4 GPU**.
2. Eseguire le celle in ordine. La cella C04 monta Google Drive, clona il repository e collega
   `data/`, `results/` e `checkpoints/` alla cartella `MyDrive/P09`, così nulla si perde a fine sessione.
3. Alla prima esecuzione C06 scarica il sottoinsieme di CoralscapesV2 (300 train, 80 validation, 150 test)
   e prepara immagini, maschere, manifest e split; le volte successive li ritrova su Drive.

Controllo del codice su dati sintetici, senza scaricare il dataset:

```bash
python -m tests.smoke_test
```

## Ricalcolo dei risultati senza riaddestrare

Il repository contiene già tutto il necessario: i pesi delle 5 corse in `checkpoints/` (`*_best.pt`,
checkpoint scelto sulla validation) e i log e le configurazioni in `results/`. Alla prima esecuzione la
cella C04 sposta questi file nella cartella `MyDrive/P09` di chi esegue il notebook; con
`RUN_TRAINING = False` (cella C13) il notebook trova log e checkpoint, **non riaddestra** e ricalcola
tutte le metriche di validation e di test, le figure e le maschere. C06 riscarica i dati dalla revisione
fissata del dataset.

Copia di riserva dei pesi: [cartella Google Drive](https://drive.google.com/drive/folders/1EKLcnLHhGx-gUb0xd76--9et7qnGEw1Y?usp=sharing).

## Struttura

```
p09/
  config.py        configurazione comune, seed, versioni
  model.py         LRASPP MobileNetV3 con testa corallo / altro, backbone congelato
  losses.py        CE, CE pesata, CE + soft Dice
  engine.py        training, validation, checkpoint, predizione, salvataggio delle maschere
  robustness.py    blur 3x3, contrasto 0,6, confronto appaiato
  viz.py           figure: overlay, errori, curve
  data.py          CoralscapesV2: sottoinsieme, remap, area valida, split, DataLoader
  metrics.py       copertura, MAE, bias, IoU/F1, per sito, soglia, temperatura
notebooks/
  P09_progetto.ipynb   il notebook completo del progetto
tests/
  smoke_test.py    controllo del codice su dati sintetici
checkpoints/       pesi delle 5 corse (*_best.pt)
results/           log per epoca e configurazione di ogni corsa
output/            risultati esportati dalla cella C33 (vedi «Consegna»)
mappa_coralscapes_v2.json      mappa delle classi fornita dal corso (non modificata)
applica_mappa_coralscapes.py   script di remap fornito dal corso (non modificato)
requirements.txt               versioni dell'ambiente Colab usato
```

## Consegna

La cella C33 crea `results/consegna_P09.zip` con:

| Cartella | Contenuto |
|---|---|
| `dati/` | `manifest.csv` (id, file, sito, split, sorgente, licenza, SHA-256), `split.json`, `stats.json` |
| `corse/` | configurazione e log per epoca di ogni addestramento |
| `metriche/` | CSV di validation, test, per sito, per immagine, robustezza; versioni dell'ambiente |
| `figure/` | controllo di 30 overlay, dodici overlay di test |
| `maschere_test/` | una maschera binaria PNG per immagine di test (255 = corallo, 0 = altro) e `info.json` |
| `controlli/` | `audit.json` del notebook comune del corso |

Lo stesso contenuto, scompattato, è nella cartella `output/` del repository.

I pesi delle 5 corse sono nella cartella `checkpoints/` del repository; copia di riserva su [Google Drive](https://drive.google.com/drive/folders/1EKLcnLHhGx-gUb0xd76--9et7qnGEw1Y?usp=sharing).

## Dati, riferimenti e licenze

- **CoralscapesV2**, `josauder/coralscapesV2` su Hugging Face, configurazione `instances`,
  revisione `8a4567b2fbec14882e09aebff63a7a1ca5e24dca`, licenza **Apache-2.0**. Le immagini non sono
  ridistribuite nel repository: `data.py` le scarica dalla revisione fissata. Si leggono direttamente i
  file Parquet invece dello streaming; lo SHA-256 di ogni immagine è nel manifest.
- **Mappa delle classi** e script di remap: materiale del corso (pacchetto studenti dei progetti finali).
- **Pesi preaddestrati**: `LRASPP_MobileNet_V3_Large_Weights.DEFAULT` di torchvision (licenza BSD-3-Clause
  di torchvision).

## Limiti dichiarati

Il sito `site30`, presente nel training e nella validation ufficiali, è tenuto solo nella validation; il
test non contiene siti condivisi. La ROI deriva dall'annotazione: su immagini nuove serve una ROI fornita
in modo indipendente. La copertura misurata non è la percentuale di tessuto vivo né l'area 3D del reef.
