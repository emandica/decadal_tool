"""Percorsi centralizzati per la pipeline decadale.

Tutti i percorsi derivano da un'unica radice, sovrascrivibile con la variabile
d'ambiente DECADAL_DATA_ROOT. Sul cluster di calcolo la radice e' /confess/dicarlo;
su un'altra macchina basta esportare la variabile prima di lanciare Jupyter::

    export DECADAL_DATA_ROOT=/percorso/locale/ai/dati

Nei notebook:  from config import POST_DATA, WORK_DIR, FIG_DIR, ...
Figure:        fig_dir("bias/mappe") = FIG_DIR/bias/mappe (vedi FIG_SUB)
"""
import os
from pathlib import Path

# Radice dei dati (default: cluster CONFESS). Sovrascrivibile via ambiente.
DATA_ROOT = Path(os.environ.get("DECADAL_DATA_ROOT", "/confess/dicarlo"))

# --- Dati in ingresso ---
CONFESS_DATA = DATA_ROOT / "00-dataset" / "02-confess" / "01-confess_data"   # dati grezzi degli esperimenti
BC_DATA      = DATA_ROOT / "00-dataset" / "02-confess" / "03-bc"             # boundary conditions (land/sea)
ERA5_ROOT    = DATA_ROOT / "00-dataset" / "01-reanalysis" / "01-era5"        # rianalisi ERA5
POST_DATA    = DATA_ROOT / "02-confess" / "05-confess-post-data"             # dati post-processati
LSM_FILE     = DATA_ROOT / "00-dataset" / "lsm_nemo_ifs_r1x1.nc"            # maschera terra-mare (af.land_seas_mask)

# --- Dati calcolati e output ---
WORK_DIR     = DATA_ROOT / "cartella_ordinata"        # .nc intermedi prodotti dai notebook di calcolo
FIG_DIR      = DATA_ROOT / "figure-decadale"          # tutte le figure, in sottocartelle per tema (FIG_SUB)

# Sottocartelle di FIG_DIR, una per figura; i nomi dei file (fig1_..., fig4_...)
# restano quelli di sempre. Ogni notebook di plotting scrive solo nella sua,
# con fig_dir("bias/mappe"). Prima le mappe ACC andavano in 02-confess/figures_2025,
# che non si usa piu'.
_REGRESSIONI = {"01_adapted": "01-cover_tas_regression_adapted", "02_literal": "02-cover_tas_regression_literal",
                "03_hybrid": "03-cover_tas_regression_hybrid", "04_cover_albedo": "04-cover_albedo_regression",
                "05_cover_snow": "05-cover_snow_regression", "06_albedo_snow": "06-albedo_snow_regression",
                "07_cover_total": "07-cover_total_regression",
                "01_adapted_seasons": "seasons/01-cover_tas_regression_adapted_seasons",
                "02_literal_seasons": "seasons/02-cover_tas_regression_literal_seasons"}
FIG_SUB = {
    "vegetazione/std":                 "Fig. 1, std di cover e LAI (vegetation/01-Fig1_*)",
    "vegetazione/std_stagionale":      "std stagionale della cover (seasons/01-Figx1_cv_std_seasons)",
    "vegetazione/trend":               "Fig. 2, trend di cover e LAI (vegetation/02-Fig2_*)",
    "vegetazione/trend_stagionale":    "trend stagionale del LAI (seasons/02-Figx2_lai_trend_seasons)",
    "vegetazione/periodo_intero":      "std 1993-2019 di cover e LAI (altre_figure/)",
    "bias/bias_globale":               "Fig. 3, bias globale per lead (bias/03-Fig3_global_bias_tas)",
    "bias/bias_globale_stagionale":    "bias globale stagionale (seasons/03-Figx3_global_bias_tas_seasons)",
    "bias/mappe":                      "Fig. 4, mappe di bias (bias/04-Fig4_BIAS_plot)",
    "bias/mappe_stagionali":           "mappe di bias stagionali (seasons/04-Fig4_BIAS_plot_seasons)",
    "skill/acc_globale":               "Fig. 5, ACC globale per lead (skill/05-Fig5_global_acc)",
    "skill/acc_globale_stagionale":    "ACC globale stagionale (seasons/05-Figx5_global_acc_seasons)",
    "skill/mappe_acc":                 "mappe di ACC (skill/ACC_plot)",
    "skill/serie_anomalie":            "serie temporali delle anomalie (skill/05-Serie_temporale_anomalie)",
    "meccanismo":                      "meccanismo vegetazione-albedo-temperatura (cover_mechanism/01-Fig_mean_state_delta)",
    **{f"regressioni/{d}": f"regressioni (cover_regression/{nb})" for d, nb in _REGRESSIONI.items()},
}


def fig_dir(sub):
    """Cartella FIG_DIR/sub per le figure di un tema (sub: una chiave di FIG_SUB),
    creata se manca."""
    if sub not in FIG_SUB:
        raise ValueError(f"sottocartella delle figure sconosciuta: {sub!r} (vedi config.FIG_SUB)")
    d = FIG_DIR / sub
    d.mkdir(parents=True, exist_ok=True)
    return d

# --- File da non usare ---
# (esperimento, inizializzazione, membro) -> variabili da trattare come
# mancanti anche se i file ci sono. Le rispettano preprocessing/00-albedo_calculation
# e le aggregazioni (01, 03): nei file aggregati quel membro manca per quelle
# date (NaN nell'ensemble) e le medie d'ensemble usano i membri presenti.
#   a52o s1993 r3i1p1f1: l'output Amon dei file CMOR (tas, rsds) e' la copia
#   esatta di r4i1p1f1 per tutti e 5 gli anni (verificato sul cluster il
#   2026-12-01); rss (Emon) e la neve (da output IFS) no. L'albedo usa rsds.
#   Un'altra variabile Amon di quel membro andrebbe aggiunta qui.
EXCLUDED = {("a52o", 1993, "r3i1p1f1"): {"tas", "rsds", "alb"}}


def is_excluded(exp, start, member, var):
    """True se la variabile var di (exp, inizializzazione start, member) e' in EXCLUDED."""
    return var in EXCLUDED.get((exp, int(start), member), ())
