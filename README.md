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

I risultati sono stati ottenuti con le versioni elencate in `requirements.txt` (registrate su Colab il
2026-12-18). Il notebook non le installa: usa le librerie di Colab e la cella C04 segnala le eventuali
differenze. Con versioni diverse sono possibili piccole differenze numeriche; le versioni effettivamente
usate in ogni esecuzione sono registrate in `results/env.json`.

## Ricalcolo dei risultati senza riaddestrare

Basta eseguire il notebook con `RUN_TRAINING = False` (cella C13, valore predefinito). Con
`RIPRISTINA_RISULTATI = True` (cella C04, valore predefinito) il notebook recupera da solo, se mancano
su Drive, i risultati già calcolati: copia log e configurazioni delle 5 corse da `output/corse/` e
copia in `checkpoints/` i pesi (`*_best.pt`, checkpoint scelto sulla validation) da `output/pesi/`.
I pesi ufficiali stanno in `output/pesi/` e il codice non li scrive mai: un nuovo addestramento salva solo
in `checkpoints/`, ignorata da git, così non può sovrascrivere per errore quelli documentati.
La [cartella Google Drive pubblica](https://drive.google.com/drive/folders/1EKLcnLHhGx-gUb0xd76--9et7qnGEw1Y?usp=sharing)
con gli stessi pesi è solo una riserva, usata se nel repository ne manca qualcuno. Poi non riaddestra e
ricalcola tutte le metriche di validation e di test, le figure e le maschere. C06 riscarica i dati dalla
revisione fissata del dataset.

Con `RUN_TRAINING = True` le corse vengono riaddestrate e i valori differiscono leggermente da quelli
documentati, per due motivi: il calcolo su GPU non è reso deterministico, e l'ordine dei batch è ripetibile
solo a parità di corse già eseguite nella stessa sessione (il generatore del mescolamento riceve il seed una
volta, alla creazione del DataLoader di training, che tutte le corse riusano). I risultati documentati si
riproducono quindi dai pesi in `output/pesi/`, non da un nuovo addestramento.

## Struttura

```
p09/
  config.py        configurazione comune, seed, versioni
  model.py         LRASPP MobileNetV3 con testa corallo / altro, backbone congelato
  losses.py        CE, CE pesata, CE + soft Dice
  engine.py        training, validation, checkpoint, predizione, salvataggio delle maschere
  robustness.py    blur 3x3, contrasto 0,6, confronto appaiato
  analysis.py      errori per stato del corallo, incertezza, curva rischio-copertura
  viz.py           figure: overlay, errori, curve
  data.py          CoralscapesV2: sottoinsieme, remap, area valida, split, DataLoader
  metrics.py       copertura, MAE, bias, IoU/F1, per sito, soglia, temperatura
notebooks/
  P09_progetto.ipynb   il notebook completo del progetto
tests/
  smoke_test.py    controllo del codice su dati sintetici
output/            risultati esportati dalla cella C38 (vedi «Consegna») e pesi ufficiali in output/pesi/
mappa_coralscapes_v2.json      mappa delle classi fornita dal corso (non modificata)
applica_mappa_coralscapes.py   script di remap fornito dal corso (non modificato)
requirements.txt               versioni dell'ambiente Colab usato
```

## Consegna

La cella C38 crea `results/consegna_P09.zip` con:

| Cartella | Contenuto |
|---|---|
| `dati/` | `manifest.csv` (id, file, sito, split, sorgente, licenza, SHA-256), `split.json`, `stats.json` |
| `corse/` | configurazione e log per epoca di ogni addestramento |
| `metriche/` | CSV di split e frequenza del corallo, quasi duplicati (riepilogo e coppie), scelta del peso e di λ, soglia e temperatura, MAE di validation per stima, validation, test, per sito (IoU, F1, MAE, bias) e variabilità fra siti, per immagine, robustezza, stati del corallo, riconoscimento complessivo, confronto con la baseline (con dettagli), incertezza e revisione; versioni dell'ambiente |
| `figure/` | esempi annotati, controllo di 30 overlay, coppia di quasi duplicati, curve della baseline (IoU e loss), predizioni della baseline, curve di validation, copertura stimata contro annotata per immagine e per sito, dodici overlay di test, stati del corallo, confronto con la baseline, curva rischio-copertura |
| `maschere_test/` | una maschera binaria PNG per immagine di test (255 = corallo, 0 = altro) e `info.json` |
| `controlli/` | `audit.json` e `run_context.json` del notebook di avvio del corso (vedi «Audit dei dati») |

Lo stesso contenuto, scompattato, è nella cartella `output/` del repository. Nel notebook ogni valore
citato rimanda con un numero in apice alla sua fonte: la cella che lo produce, il file di questa cartella
o il calcolo da altri valori.

SHA-256 del manifest (`sha256sum output/dati/manifest.csv`):
`997d4cb29a26213e82ec0bab6d7be02105186a939bc2331a9eb25e5e1807d92c`.

**Pesi** delle 5 corse (`*_best.pt` = checkpoint scelto sulla validation): in `output/pesi/`, copiati
da soli in `checkpoints/` dalla cella C04; copia di riserva nella
[cartella Google Drive](https://drive.google.com/drive/folders/1EKLcnLHhGx-gUb0xd76--9et7qnGEw1Y?usp=sharing).
SHA-256, per verificare di usare i pesi documentati (`sha256sum output/pesi/*_best.pt`):

| File | SHA-256 |
|---|---|
| `ce_best.pt` | `613e9f75c9c6978873b9ae21e32a4c4e59862fb0a91c81c1e32e6d6bd1594583` |
| `ce_dice_l0.5_best.pt` | `5080460dc84ae2fa416f0af7820e58de9ca240b0deaa23ea07ab4d18674869b7` |
| `ce_dice_l1.0_best.pt` | `920781f7885957ce213f1e66a4b663999d8fe51c016926ee6af7144b56c462b0` |
| `wce_w1.65_best.pt` | `9f40b129ca05d7de4c33039bc2650efbd8a159dea72b7c0eb94151a0aa669276` |
| `wce_w3.3_best.pt` | `0af99e586ee83f2268184b37c1fd6bb271fe691265120f18dbcb99088fde240a` |

## Audit dei dati

Il controllo preliminare del manifest è stato fatto con il notebook di avvio fornito dal corso
(`Avvio_progetto_Colab.ipynb`, celle C01–C06; non incluso nel repository). Il notebook non addestra
modelli: controlla colonne, split ammessi, esistenza dei file e gruppi condivisi fra split, e salva
due rapporti, ora in `output/controlli/`:

- `audit.json`: esito del controllo;
- `run_context.json`: ambiente dell'esecuzione (Colab, runtime CPU, Python 3.13.18, 21 dicembre 2026).

**Quando si esegue.** Dopo la cella **C06** del notebook del progetto e prima di **C13** (primo
addestramento). C04 collega `data/` a `MyDrive/P09/data/`; C06 (`make_loaders`) vi scrive immagini,
maschere, `manifest.csv`, `split.json` e `stats.json`. Da quel momento i dati sono completi su Drive e
non cambiano più; C07–C08 producono solo figure di controllo. Un sito condiviso fra split
invaliderebbe tutte le misure successive: per questo il controllo precede ogni training.

**Procedura seguita** (in Colab, con Google Drive), in un secondo notebook aperto accanto a quello del
progetto, che resta fermo dopo C06 (o C08):

1. notebook del progetto eseguito fino a C06: dati del sottoinsieme in `MyDrive/P09/data/`;
2. `Avvio_progetto_Colab.ipynb` aperto in Colab (*File → Carica notebook*) ed eseguito C01–C06;
3. unica cella modificata, C02 (la cella «da modificare» del notebook): `USE_DRIVE = True`,
   `DRIVE_SUBDIR = "P09"`, quindi `PROJECT_DIR = /content/drive/MyDrive/P09`; manifest =
   `data/manifest.csv` prodotto da C06, i cui percorsi (`data/images/…`, `data/masks/…`) sono relativi
   a `PROJECT_DIR`; `CHECK_SHA256 = False`, valore predefinito. C03 (importazione di uno ZIP) resta
   disattivata, perché i dati sono già su Drive;
4. C04–C05 eseguono l'audit; C06 salva `audit.json` e `run_context.json` in `MyDrive/P09/outputs/`,
   da cui sono stati copiati in `output/controlli/`;
5. ritorno al notebook del progetto, da C07 in poi.

**Esito**: `PRONTO_PER_LO_SVILUPPO`, nessun problema; 530 righe e 530 file presenti, 41 gruppi
(siti), 300/80/150 immagini. Come dichiara il rapporto stesso, l'audit non valida etichette, classi,
licenze né la scelta dei gruppi: lo split per sito è motivato nella data card.

**Validità rispetto al codice attuale.** I dati controllati sono stati preparati con una versione
precedente del repository. Un manifest generato con quella versione è identico byte per byte a
`output/dati/manifest.csv`, e lo stesso vale per `split.json` e `stats.json` (controllo del 22 dicembre
2026): la selezione delle immagini non è cambiata e l'esito vale per i dati usati nei risultati.
Il confronto SHA-256 dell'audit, che riguarderebbe i PNG ridimensionati, non è stato attivato. Le copie esatte
sono controllate sulla colonna `sha256` del manifest, cioè sulle immagini originali (cella C06 del notebook del progetto, 0 duplicati).
I quasi duplicati sono cercati nella stessa cella con l'impronta percettiva dHash a 64 bit (`quasi_duplicati` in
`p09/data.py`): distanza di Hamming minima e coppie entro 10 bit, fra split e dentro ogni split; le coppie sono in
`results/quasi_duplicati.csv`.

**Per ripeterlo**: stessi passi 1–4. Il notebook di avvio cerca per impostazione predefinita
`manifest.csv` alla radice di `PROJECT_DIR`: si può copiare lì `data/manifest.csv` (i percorsi restano
validi) oppure impostare in C02 `MANIFEST_PATH = PROJECT_DIR / "data/manifest.csv"`.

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
