# decadal_tool

Analisi di **esperimenti di previsione decadale** (progetto CONFESS, EC-Earth3)
e produzione delle figure per la relativa pubblicazione.

Il confronto è tra due set di esperimenti DCPP:

| Sigla  | Ruolo                | Etichetta nelle figure |
|--------|----------------------|------------------------|
| `a1ua` | esperimento *control*     | DCPP-CTRL |
| `a52o` | esperimento *sensitivity* | DCPP-SENS |

## Struttura del repository

```
decadal_tool/
├── environment.yml        # ambiente conda per eseguire i notebook
├── notebooks/             # pipeline di calcolo e plotting
│   ├── config.py             # percorsi centralizzati (radice sovrascrivibile via env) e file esclusi
│   ├── albedo_functions.py   # funzioni condivise (griglie, medie, maschere, bootstrap, plotting mappe)
│   ├── preprocessing/        # dai dati grezzi ai file aggregati (per ora: albedo mensile 00-albedo_calculation, medie annuali 01-decadal_data_aggregation, stagionali 03-decadal_season_aggregation, ERA5 stagionale 03c-era5_season_aggregation)
│   ├── vegetation/           # Fig. 1-2: variabilità interannuale e trend di cover e LAI
│   ├── bias/                 # Fig. 3-4: bias globale e mappe di bias (+ bias_lib.py, bias_leadyears_lib.py)
│   ├── skill/                # Fig. 5 e mappe ACC: skill annuale e stagionale, serie delle anomalie
│   ├── seasons/              # varianti stagionali (DJF/MAM/JJA/SON) di vegetation/, bias/, skill/, con i loro *_lib.py
│   ├── cover_mechanism/      # vegetazione -> albedo -> temperatura: differenze di stato medio SENS - CTRL
│   ├── cover_regression/     # regressioni delta cover / albedo / neve vs delta skill (+ seasons/)
│   └── altre_figure/         # figure supplementari
└── figures/               # figure finali della pubblicazione (PNG)
```

Ordine di esecuzione: `preprocessing/` prima di tutto il resto, poi le altre
cartelle in qualunque ordine (dentro ognuna, il calcolo prima delle figure).
`vegetation/`, `altre_figure/` e le varianti stagionali di vegetazione in
`seasons/` (`01-`, `02-`) leggono solo i file di vegetazione e non dipendono
da `preprocessing/`.

I moduli `*_lib.py` contengono le funzioni eseguite in parallelo: i notebook le
lanciano in processi `spawn` freschi (`multiprocessing.Pool(maxtasksperchild=1)`),
che non vedono le funzioni definite nel notebook.

## Pipeline

Ogni figura nasce da una **coppia** di notebook:

1. **Calcolo** — `NN-<nome>.ipynb` legge i dati grezzi degli esperimenti,
   calcola la statistica (deviazione standard interannuale, trend, bias, ACC…)
   e salva risultati intermedi in formato NetCDF.
2. **Plotting** — `NN-FigN_<nome>.ipynb` rilegge i NetCDF intermedi, produce i
   singoli pannelli (control / sensitivity / differenza) e li assembla nella
   figura composita finale salvata in `figures/`.

## Mappa notebook → figura

| Figura | Notebook di plotting | Contenuto |
|--------|----------------------|-----------|
| Fig. 1 | `vegetation/01-Fig1_lai_std` · `01-Fig1_cv_std` (calcolo: `01-vegetation_std`) | Deviazione standard interannuale di LAI e vegetation cover (LAI solo dove la cover media del suo tipo è almeno l'1%, `COVER_MIN`) |
| Fig. 2 | `vegetation/02-Fig2_lai_trend` · `02-Fig2_cv_trend` (calcolo: `02-vegetation_trend`) | Trend delle stesse variabili (stessa maschera del LAI) |
| Fig. 3 | `bias/03-Fig3_global_bias_tas` (calcolo: `03-global_bias_tas`) | Bias globale della temperatura (tas) |
| Fig. 4 | `bias/04-Fig4_BIAS_plot` (calcolo: `04-BIAS`) | Mappe di bias dal 1999 per combinazione di lead year: CTRL, SENS e differenza SENS − CTRL (bootstrap a blocchi), scala comune a tutte le combinazioni |
| Fig. 5 | `skill/05-Serie_temporale_anomalie` · `05-Fig5_global_acc` (calcolo: `05-global_acc`) | Serie temporali delle anomalie / ACC di media d'area per lead time e per combinazioni di lead year, con e senza trend lineare (`_detr`); box pieni dove la differenza SENS − CTRL è significativa (bootstrap), sbiaditi altrimenti, come il bias |
| Mappe ACC | `skill/ACC_plot` (calcolo: `yearly_ACC_calculation` · `seasonal_ACC_calculation`) | Mappe di ACC (anomaly correlation) per tutti i casi calcolati (variabile, stagione o annuale, lead): CTRL, SENS e differenza SENS − CTRL con significatività (p-value e bootstrap a blocchi), composito `fig_acc_{var}_{stag}_{lead}_1999.png` in `skill/mappe_acc/`, con e senza trend lineare (`fig_acc_detr_...`, vedi sotto); i tre pannelli coprono la stessa area (dove c'è l'ACC sia di CTRL sia di SENS); albedo solo su terra. `seasonal_ACC_calculation` calcola in un solo lancio tutti i casi della lista `CASES` (funzioni in `seasonal_acc_lib.py`) |
| Regressioni | `cover_regression/01`–`07` (calcolo e figure nello stesso notebook) | Delta skill (tas, albedo, neve) vs delta cover (cvh, cvl, cvt = cvh + cvl), albedo vs neve: mappe di slope / r per pixel e scatter sul box Siberia; figure in `regressioni/<sottocartella del notebook>/` |
| Meccanismo | `cover_mechanism/01-Fig_mean_state_delta` (calcolo: `01-mean_state_delta`) | Differenze di stato medio SENS − CTRL per stagione e lead (vegetazione, albedo, neve, tas): mappe (in quella della neve ghiacciai e calotte, con neve > 1 m tutto l'anno, in grigio; albedo solo su terra; LAI con la stessa maschera di Fig. 1-2, anche nelle relazioni), relazioni tra pixel per classi di Δcover (con / senza neve, fasce di latitudine, box Siberia) con intervalli bootstrap, coerenza tra lead |
| Suppl. | `altre_figure/`, `seasons/` | Cover, LAI e varianti stagionali (LAI con la stessa maschera di Fig. 1-2) |

> I notebook seguono in gran parte la convenzione `NN-<nome>` (calcolo) + `NN-FigN_<nome>`
> (plotting); alcuni ausiliari (es. `ACC_plot`, `yearly_ACC_calculation`) hanno nomi propri.
> Ogni notebook scrive il proprio log in `<nome-notebook>.log` (non versionato).

### Cartelle delle figure

Tutte le figure stanno in `FIG_DIR` (`figure-decadale/`), in una sottocartella per
figura; i nomi dei file (`fig1_...`, `fig4_...`) indicano la figura. Le
sottocartelle sono elencate in `config.FIG_SUB` e ogni notebook di plotting scrive
solo nella sua, con `fig_dir("bias/mappe")`, che la crea se manca. Le mappe ACC,
prima in `02-confess/figures_2025`, sono in `skill/mappe_acc/`.

```
figure-decadale/
  vegetazione/   std/ (Fig. 1)   std_stagionale/   trend/ (Fig. 2)   trend_stagionale/   periodo_intero/ (altre_figure)
  bias/          bias_globale/ (Fig. 3)   bias_globale_stagionale/   mappe/ (Fig. 4)   mappe_stagionali/
  skill/         acc_globale/ (Fig. 5)   acc_globale_stagionale/   mappe_acc/   serie_anomalie/
  meccanismo/
  regressioni/   01_adapted/ ... 07_cover_total/   01_adapted_seasons/   02_literal_seasons/
```

## Significatività della differenza SENS − CTRL

Le differenze di ACC e di bias tra i due esperimenti sono testate col
**bootstrap a blocchi** di Goddard et al. (2013), nella ricetta di Smith et al.
(2019, Methods): anni ricampionati con reinserimento a blocchi di 5, gli stessi
per SENS, CTRL e osservazione; membri ricampionati con reinserimento per
ciascun anno, separatamente per SENS e CTRL; 1000 iterazioni; test bilaterale
della differenza nulla. Su dati sintetici senza vera differenza è
leggermente conservativo (circa 1–2,5% di falsi positivi a p < 0.05).

Ogni notebook di calcolo interessato (`skill/yearly_ACC_calculation`,
`skill/seasonal_ACC_calculation`, `skill/05-global_acc`, `seasons/05-global_acc_seasons`, `bias/04-BIAS`, `seasons/04-BIAS_seasons`)
ha nella cella dei parametri:

```python
BOOTSTRAP = 'block'   # oppure 'pooled'
```

`'pooled'` usa il vecchio ricampionamento (membri di SENS e CTRL mescolati in un
unico pool, anni fissi), conservato come alternativa ma mal calibrato (12–20% di
falsi positivi). Le funzioni stanno in `albedo_functions.py` (`block_bootstrap_*`
e le vecchie `bootstrap_*`) e salvano i file nello stesso formato, quindi i
notebook di plotting non dipendono dal metodo scelto.

## ACC con e senza trend

L'ACC di media d'area (`skill/05-global_acc`, `seasons/05-global_acc_seasons`)
usa, per ogni lead, tutte le inizializzazioni che hanno l'osservazione dal 1999:
il periodo verificato si sposta quindi con il lead (come in Bilbao et al. 2021,
ESD 12, 173–196, per EC-Earth3: "the longest period available for each forecast
year"). Con il riscaldamento il trend contenuto nel periodo cambia con il lead e
pesa sull'ACC: i lead alti, che arrivano al 2017–2018, ne hanno di più. Per
questo i due notebook di calcolo hanno nella cella dei parametri

```python
DETREND = (False, True)   # ACC con il trend e senza trend lineare
```

e scrivono anche l'ACC senza trend: alle anomalie di ogni membro e di ERA5 si
toglie la retta nel tempo (`af.detrend_dim`) prima della correlazione e del
bootstrap. I file e le figure senza trend hanno `_detr` dopo `acc` (es.
`a1ua_tas_lead_0_1x1_global_acc_detr_em_1999.nc`, `fig5_tas_acc_detr_1999.png`);
quelli con il trend hanno i nomi di sempre. Le figure (`05-Fig5_global_acc`,
`seasons/05-Figx5_global_acc_seasons`) hanno lo stesso `DETREND` e fanno una
serie per ciascuna versione.

Lo stesso vale per le mappe di ACC: `skill/seasonal_ACC_calculation` e
`skill/yearly_ACC_calculation` hanno `DETREND` e scrivono anche i file senza
trend, con `_detr` dopo `ACC` e `bootstrap` (es.
`a1ua_tas_ACC_detr_r_3-4_DJF_1999_oce.nc`); `skill/ACC_plot` disegna i casi di
entrambe le versioni (`fig_acc_detr_tas_DJF_3-4_1999.png`). Per aggiungere la
versione senza trend a casi già calcolati basta `DETREND = (True,)`.

## Ambiente

```bash
conda env create -f environment.yml
conda activate decadal
jupyter lab
```

## Dati e percorsi

Tutti i percorsi dei dati (compresa la maschera terra-mare usata da
`land_seas_mask`) sono centralizzati in [`notebooks/config.py`](notebooks/config.py)
e derivano da un'unica radice. Sul cluster di calcolo la radice è `/confess/dicarlo`
(default); per eseguire altrove basta impostare una variabile d'ambiente prima di
avviare Jupyter:

```bash
export DECADAL_DATA_ROOT=/percorso/locale/ai/dati
jupyter lab
```

I dataset grezzi (esperimenti, rianalisi ERA5, boundary conditions) **non** sono
inclusi nel repository per dimensione: risiedono sul cluster sotto la radice sopra.

### Date delle medie stagionali su più lead

I file stagionali del modello per combinazione di lead year
(`..._lead_{y1}-{y2}_1x1_ensemble_m{stag}_rad.nc`) sono datati alla media delle
date d'inizio delle stagioni della finestra; i file ERA5 corrispondenti
(`ERA5_{var}_1x1_{n}{stag}.nc`, media mobile centrata, scritti da
`preprocessing/03c-era5_season_aggregation`: per ora la neve, le altre
variabili vengono ancora dall'originale fuori dal repository) alla stagione centrale o,
con finestre pari, a quella subito a destra del centro: ~6 mesi dopo il
modello. `af.season_window_time` porta le date del modello sulla convenzione di
ERA5 e va usata prima di abbinare modello e osservazione (lo fanno
`seasonal_ACC_calculation`, `05-Serie_temporale_anomalie`, `seasons/03-`,
`04-` e `05-`, `cover_regression/seasons/`). Le medie su più anni di modello e
osservazione si fanno sugli stessi anni.

### File esclusi

`EXCLUDED` in `config.py` elenca i file sorgente noti come sbagliati, da trattare
come mancanti anche se ci sono. Li rispettano `preprocessing/00-albedo_calculation`
e le aggregazioni (`01`, `03`): nei file aggregati quel membro manca per quelle
inizializzazioni (NaN nell'ensemble) e le medie d'ensemble, bootstrap compreso,
usano i membri presenti. Per ora c'è un solo caso: in SENS (`a52o`) l'output Amon
dei file CMOR (`tas`, `rsds`) di `r3i1p1f1` con inizializzazione 1993 è la copia
esatta di `r4i1p1f1`, quindi `tas` e albedo di quel membro e di quella
inizializzazione sono esclusi.
