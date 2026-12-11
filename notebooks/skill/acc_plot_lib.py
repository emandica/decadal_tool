"""Mappe di ACC (anomaly correlation) di CTRL, SENS e della differenza
SENS - CTRL, come Fig. 4: tre pannelli per caso e un composito.

Le funzioni stanno qui perche' il plotting gira in processi spawn freschi
(multiprocessing.Pool con maxtasksperchild=1): map_plot (cartopy) non libera
la memoria tra una figura e l'altra.

Casi (file scritti dai notebook di calcolo, in OBS_PATH = WORK_DIR):
  stagionali (seasonal_ACC_calculation), uno per variabile/stagione/lead:
    tas : {exp}_tas_ACC_{r|p}_{lead}_{stag}_1999_oce.nc, {sens}-{ctrl}_tas_bootstrap_{lead}_{stag}_1999_oce.nc
    alb : {exp}_albedo_ACC_{r|p}_{lead}_{stag}.nc,       {sens}-{ctrl}_albedo_bootstrap_{lead}_{stag}.nc
    snd : {exp}_snd_ACC_{r|p}_{lead}_{stag}.nc,          {sens}-{ctrl}_snd_bootstrap_{lead}_{stag}.nc
  annuali (yearly_ACC_calculation, per ora solo tas lead 3-4):
    tas : {exp}_tas_ACC_{r|p}_{lead}_1999.nc,            {sens}-{ctrl}_tas_bootstrap_{lead}_1999.nc
I file 'r' e 'p' contengono la variabile var (tas, alb, snd); il file
bootstrap i quantili della nulla della differenza (8, da 0.005 a 0.995).

Pannelli: a) CTRL e b) SENS con la 'x' dove l'ACC non e' significativo
(p-value bilaterale, type='pvalue'); c) SENS - CTRL con la 'x' dove la
differenza non e' significativa (bootstrap a blocchi, type='quantile').
I tre pannelli coprono la stessa area: CTRL e SENS sono disegnati solo dove
l'ACC c'e' per tutti e due. Per l'albedo la soglia di variabilita'
interannuale (seasonal_acc_lib.ALB_STD_MIN = 0.001) toglie a SENS gran parte
dei tropici e dei deserti (deviazione standard 0.0001-0.0007, contro
0.0006-0.0013 di CTRL e 0.007-0.009 di GLASS: verificato sul cluster il
2026-12-03, albedo JJA 0-1), e CTRL da solo li' passerebbe la soglia per poco.
L'albedo e' disegnato solo su terra (LAND_ONLY, af.land_seas_mask): sul mare
CTRL e SENS hanno un ACC positivo quasi ovunque, che non e' skill della
superficie. I file di ACC restano completi.
Uscite in OUTPUT_PATH (fig_dir('skill/mappe_acc') = FIG_DIR/skill/mappe_acc): pannelli {exp}_{var}_acc_{stag}_{lead}_1999.png
e composito fig_acc_{var}_{stag}_{lead}_1999.png ('annual' al posto della stagione).

ACC senza trend (calcolato con DETREND nei notebook di calcolo): file con
'_detr' dopo 'ACC' e 'bootstrap' (seasonal_acc_lib.output_files), figure con
'_detr' dopo 'acc' (fig_acc_detr_{var}_{stag}_{lead}_1999.png).
"""
import os
import sys

_cfg = os.path.dirname(os.path.abspath(__file__))
while _cfg != os.path.dirname(_cfg):
    if os.path.exists(os.path.join(_cfg, "config.py")):
        if _cfg not in sys.path:
            sys.path.insert(0, _cfg)
        break
    _cfg = os.path.dirname(_cfg)

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import datetime as dt
from pathlib import Path

import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import LinearSegmentedColormap

import albedo_functions as af

SEASONS = ["DJF", "MAM", "JJA", "SON"]
LEADS = [f"{y1}-{y2}" for y1 in range(5) for y2 in range(y1 + 1, 5)]
# livelli e colori delle mappe di ACC usati finora (ACC_plot): banda bianca tra -0.2 e 0.2
LEVELS = [-0.9, -0.7, -0.5, -0.3, -0.2, 0.2, 0.3, 0.5, 0.7, 0.9]
CMAP = LinearSegmentedColormap.from_list("acc_cmap", [(0.0, (0, 0.3, 0.75)), (0.5, (1, 1, 1)), (1.0, (0.8, 0, 0))])
# nome della variabile nei nomi dei file stagionali e suffisso, come li scrive seasonal_ACC_calculation
SEASONAL_TAG = {"tas": ("tas", "_1999_oce"), "alb": ("albedo", ""), "snd": ("snd", "")}
# variabili disegnate solo su terra (il mare in grigio, senza x)
LAND_ONLY = {"alb"}


def case_files(obs_path, exp_ctrl, exp_sens, var, lead, season=None, detrend=False):
    """File di un caso: dict con r/p di CTRL e SENS e il bootstrap della
    differenza. season=None -> annuale (yearly_ACC_calculation); detrend=True
    -> ACC senza trend ('_detr' dopo 'ACC' e 'bootstrap')."""
    if season is None:
        if var != "tas":
            raise ValueError("l'ACC annuale esiste solo per tas (yearly_ACC_calculation)")
        name, tail = "tas", f"{lead}_1999"
    else:
        name, suff = SEASONAL_TAG[var]
        tail = f"{lead}_{season}{suff}"
    d = "_detr" if detrend else ""
    p = Path(obs_path)
    return {"r_ctrl": p / f"{exp_ctrl}_{name}_ACC{d}_r_{tail}.nc",
            "p_ctrl": p / f"{exp_ctrl}_{name}_ACC{d}_p_{tail}.nc",
            "r_sens": p / f"{exp_sens}_{name}_ACC{d}_r_{tail}.nc",
            "p_sens": p / f"{exp_sens}_{name}_ACC{d}_p_{tail}.nc",
            "boot": p / f"{exp_sens}-{exp_ctrl}_{name}_bootstrap{d}_{tail}.nc"}


def find_cases(obs_path, exp_ctrl, exp_sens, variables=("tas", "alb", "snd"), seasons=SEASONS, leads=LEADS,
               annual=True, detrends=(False, True)):
    """Casi per cui esistono tutti e cinque i file, con il trend (False) e/o
    senza trend (True) secondo detrends. Stampa ogni caso con la data del
    file piu' recente, per riconoscere quelli rimasti da calcoli vecchi.
    Ritorna una lista di (var, stagione o None, lead, detrend)."""
    cases = []
    todo = [(v, s, l) for v in variables for s in seasons for l in leads]
    if annual:
        todo += [("tas", None, l) for l in leads]
    for detrend in detrends:
        for var, season, lead in todo:
            files = case_files(obs_path, exp_ctrl, exp_sens, var, lead, season, detrend)
            if all(f.exists() for f in files.values()):
                newest = max(f.stat().st_mtime for f in files.values())
                cases.append((var, season, lead, detrend))
                print(f"  {var:4s} {season or 'annual':6s} {lead} {'senza trend' if detrend else 'con il trend'}: "
                      f"file del {dt.datetime.fromtimestamp(newest):%Y-%m-%d %H:%M}")
    if not cases:
        print("  nessun caso con tutti i file: eseguire prima seasonal_ACC_calculation / yearly_ACC_calculation")
    return cases


def _load(path, var):
    with xr.open_dataset(path) as ds:
        return ds[var].load()


def plot_case(args):
    """Tre pannelli e composito per un caso. args: (obs_path, out_path,
    exp_ctrl, exp_sens, var, season, lead[, sign[, detrend]]); detrend=True
    disegna l'ACC senza trend (figure con '_detr' dopo 'acc'). Ritorna una
    stringa di esito (processi spawn)."""
    obs_path, out_path, exp_ctrl, exp_sens, var, season, lead, *rest = args
    sign = rest[0] if rest else 0.95
    detrend = bool(rest[1]) if len(rest) > 1 else False
    d = "_detr" if detrend else ""
    stag = season or "annual"
    what = f"{var} {stag} {lead}{' senza trend' if detrend else ''}"
    try:
        f = case_files(obs_path, exp_ctrl, exp_sens, var, lead, season, detrend)
        r_c, p_c = _load(f["r_ctrl"], var), _load(f["p_ctrl"], var)
        r_s, p_s = _load(f["r_sens"], var), _load(f["p_sens"], var)
        boot = _load(f["boot"], var)
        out = Path(out_path)
        out.mkdir(parents=True, exist_ok=True)
        pngs = [out / f"{exp_ctrl}_{var}_acc{d}_{stag}_{lead}_1999.png",
                out / f"{exp_sens}_{var}_acc{d}_{stag}_{lead}_1999.png",
                out / f"{exp_sens}-{exp_ctrl}_{var}_acc{d}_{stag}_{lead}_1999.png"]
        # stessa area nei tre pannelli: CTRL e SENS solo dove ci sono tutti e due,
        # cioe' dove c'e' anche la differenza (per l'albedo la soglia di variabilita'
        # toglie a SENS molti punti tropicali che a CTRL restano)
        both = r_c.notnull() & r_s.notnull()
        fields = [fd.where(both) for fd in (r_c, r_s, r_s - r_c)]
        if var in LAND_ONLY:
            # basta mascherare il campo: significance_mask non mette la x dove e' NaN
            fields = [af.land_seas_mask(fd).transpose(*fd.dims) for fd in fields]
        panels = [(fields[0], p_c, "pvalue", "a) DCPP-CTRL"),
                  (fields[1], p_s, "pvalue", "b) DCPP-SENS"),
                  (fields[2], boot, "quantile", "c) DCPP-SENS minus DCPP-CTRL")]
        for (field, sig, kind, title), png in zip(panels, pngs):
            af.map_plot(field, sig, levels=LEVELS, title=title, type=kind, sign=sign, cmap=CMAP, antartica=False)
            plt.savefig(png, dpi=600, bbox_inches="tight")
            plt.close("all")
        af.triple_figure(*[mpimg.imread(p) for p in pngs], out / f"fig_acc{d}_{var}_{stag}_{lead}_1999.png")
        plt.close("all")
        return f"{what} ok"
    except Exception as e:
        return f"{what} ERRORE: {type(e).__name__}: {e}"
