"""ACC globale/land/ocean stagionale (seasons/05-global_acc_seasons): lead
singolo (0..4) e combinazioni di lead year (range contigui y1-y2), con la
significativita' bootstrap della differenza SENS - CTRL dell'ACC della media
d'ensemble, come la Fig. 5 annuale (skill/05-global_acc).

Le funzioni stanno qui (e non nel notebook) perche' il calcolo gira in processi
'spawn' freschi (multiprocessing.Pool con maxtasksperchild=1), come seasons/03
(bias_leadyears_lib): i processi spawn non vedono le funzioni definite nel
notebook, e il ProcessPoolExecutor con fork di prima scriveva gli errori solo
nel log.

La SON del modello e' settembre-novembre, con il novembre preso dal lead year
dopo: il lead 4 non ha SON, quindi niente SON del lead 4 ne' combinazioni SON
fino al 4 (has_data, la stessa di seasons/03). I file ACC SON di quei casi
rimasti da prima (SON di due mesi) si spostano con retire_son_lead4.

Date e periodo come seasons/03, cosi' bias e ACC stagionali usano le stesse
stagioni:
- lead singolo: modello ed ERA5 datati al primo mese della stagione, dal
  1999-09-01;
- combinazioni: date comuni con af.season_window_time (con finestre pari ERA5
  e' datato ~6 mesi dopo il modello), poi abbinamento per anno solare, dal 1999.
In entrambi i casi CTRL, SENS ed ERA5 si riducono alle stagioni in comune prima
delle anomalie. Per ogni lead si usano tutte le stagioni disponibili, quindi il
periodo verificato si sposta con il lead (come Bilbao et al. 2021 per EC-Earth3:
"the longest period available for each forecast year").

Senza trend (detrend=True): alle anomalie di ogni serie (membri ed ERA5) si
toglie la retta nel tempo (af.detrend_dim) prima della correlazione e del
bootstrap, sugli stessi anni. Toglie la parte di ACC dovuta al trend, che
cambia con il periodo verificato e quindi con il lead.

Nomi di uscita (in save_path):
  {exp}_{var}_{tag}_1x1_global_acc[_detr][_em][_land|_ocean]_{season}_1999.nc   (variabile var)
  {sens}-{ctrl}_{var}_{tag}_1x1_global_accsig[_detr][_land|_ocean]_{season}_1999.nc  (variabile 'sig', 1 = significativa)
con tag = 'lead_{k}' (lead singolo, nomi di sempre) o 'leadyears_{y1}-{y2}', e
'_detr' per l'ACC senza trend.
"""
import os
import sys
from pathlib import Path

# rende importabili config.py (in notebooks/) e i moduli accanto a questo
# (bias_leadyears_lib) anche nei processi spawn
_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)
_cfg = _here
while _cfg != os.path.dirname(_cfg):
    if os.path.exists(os.path.join(_cfg, "config.py")):
        if _cfg not in sys.path:
            sys.path.insert(0, _cfg)
        break
    _cfg = os.path.dirname(_cfg)

# HDF5/netCDF4 su NFS + processi: niente file locking (prima di importare xarray)
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import pandas as pd
import xarray as xr

from config import POST_DATA, WORK_DIR
import albedo_functions as af
from bias_leadyears_lib import has_data, OBSOLETE_DIR   # stessa regola SON di seasons/03

DOMAINS = (("", None), ("_land", "land"), ("_ocean", "ocean"))
SEASONS = ("DJF", "MAM", "JJA", "SON")

# lead singoli + combinazioni, nell'ordine dell'asse x della Fig. 5 annuale
LABELS = ["0", "1", "2", "3", "4",
          "0-1", "1-2", "2-3", "3-4",
          "0-2", "1-3", "2-4",
          "0-3", "1-4",
          "0-4"]


def tag(label):
    """'2' -> 'lead_2' (lead singolo), '0-3' -> 'leadyears_0-3' (combinazione)."""
    return f"leadyears_{label}" if "-" in str(label) else f"lead_{label}"


def _detr(detrend):
    return "_detr" if detrend else ""


def acc_file(save_path, exp, var, label, season, suff="", em=False, detrend=False):
    return (f"{save_path}/{exp}_{var}_{tag(label)}_1x1_global_acc{_detr(detrend)}"
            f"{'_em' if em else ''}{suff}_{season}_1999.nc")


def sig_file(save_path, exp_sens, exp_ctrl, var, label, season, suff="", detrend=False):
    return f"{save_path}/{exp_sens}-{exp_ctrl}_{var}_{tag(label)}_1x1_global_accsig{_detr(detrend)}{suff}_{season}_1999.nc"


def labels_for(season):
    """Etichette (lead singoli e combinazioni) che esistono per la stagione:
    tutte e 15, ma per SON niente lead 4 ne' combinazioni fino al 4 (10)."""
    return [l for l in LABELS if has_data(season, l.split("-")[-1])]


def retire_son_lead4(var, save_path):
    """Sposta in <save_path>/OBSOLETE_DIR i file ACC e di significativita' SON
    del lead 4 e delle combinazioni fino al 4 rimasti da prima (SON di due
    mesi), cosi' la figura non li legge. Ritorna quanti file ha spostato."""
    base = Path(save_path)
    n = 0
    for t in ["lead_4"] + [f"leadyears_{y1}-4" for y1 in range(4)]:
        for f in sorted(base.glob(f"*_{var}_{t}_1x1_global_acc*_SON_1999.nc")):
            (base / OBSOLETE_DIR).mkdir(exist_ok=True)
            f.replace(base / OBSOLETE_DIR / f.name)
            n += 1
    return n


def _region_mean(da, mask):
    return af.global_average(da if mask is None else af.land_seas_mask(da, mask))


def _acc_regions(ctrl, sens, era, var, era_var, bootstrap, detrend=False):
    """ACC per membro e della media d'ensemble (CTRL e SENS) e significativita'
    della differenza SENS - CTRL, per globale/land/ocean. Le anomalie sono
    rispetto alla media nel tempo di ciascuna serie, come nella versione
    annuale; con detrend=True senza la retta nel tempo (af.detrend_dim, per
    ogni membro e per ERA5). Correlazione di Pearson con xr.corr (= xs.pearson_r)."""
    acc_sig = af.block_bootstrap_acc_significance if bootstrap == "block" else af.bootstrap_acc_significance
    out = {}
    for suff, mask in DOMAINS:
        c = _region_mean(ctrl[var], mask)
        s = _region_mean(sens[var], mask)
        e = _region_mean(era[era_var], mask)
        ca, sa, ea = c - c.mean("time"), s - s.mean("time"), e - e.mean("time")
        if detrend:
            ca, sa, ea = af.detrend_dim(ca), af.detrend_dim(sa), af.detrend_dim(ea)
        out[suff] = {
            "ctrl": xr.corr(ea, ca, dim="time"),
            "sens": xr.corr(ea, sa, dim="time"),
            "ctrl_em": xr.corr(ea, ca.mean("member"), dim="time"),
            "sens_em": xr.corr(ea, sa.mean("member"), dim="time"),
            "sig": float(acc_sig(sa, ca, ea)),
        }
    return out


def _save(out, var, exp_ctrl, exp_sens, label, season, save_path, detrend=False):
    files = []
    for suff, r in out.items():
        for exp, key in ((exp_ctrl, "ctrl"), (exp_sens, "sens")):
            for em in (False, True):
                f = acc_file(save_path, exp, var, label, season, suff, em, detrend)
                r[key + ("_em" if em else "")].to_dataset(name=var).to_netcdf(f)
                files.append(f)
        f = sig_file(save_path, exp_sens, exp_ctrl, var, label, season, suff, detrend)
        xr.DataArray(r["sig"], name="sig").to_netcdf(f)
        files.append(f)
    return files


def _common(ctrl, sens, era, what):
    common = np.intersect1d(np.intersect1d(ctrl["time"].values, sens["time"].values), era["time"].values)
    if common.size < 3:
        raise ValueError(f"{what}: solo {common.size} stagioni in comune tra CTRL, SENS ed ERA5")
    return tuple(x.sel(time=common) for x in (ctrl, sens, era))


def _load_single(var, era_var, exp_ctrl, exp_sens, lead, season, save_path):
    """Lead singolo: file annuali per membro (come seasons/03, _bias_single_lead)."""
    def open_exp(exp):
        p = f"{save_path}/{exp}/{exp}_{var}_Amon_EC-Earth3_dcppA-hindcast_*_gr_1x1_lead{lead}_rad_{season}.nc"
        ds = xr.open_mfdataset(p, concat_dim="member", combine="nested", chunks="auto").load()
        ds["time"] = pd.to_datetime(ds["time"].values).to_period("M").to_timestamp()
        return ds

    ctrl, sens = open_exp(exp_ctrl), open_exp(exp_sens)
    era = xr.open_dataset(f"{WORK_DIR}/ERA5_{era_var}_1x1_{season}.nc").load()
    era["time"] = pd.to_datetime(era["time"].values).to_period("M").to_timestamp()

    start_date = "1999-09-01"
    ctrl, sens, era = (x.sel(time=slice(start_date, None)) for x in (ctrl, sens, era))
    return _common(ctrl, sens, era, f"{season} lead{lead}")


def _load_leadyears(var, era_var, exp_ctrl, exp_sens, y1, y2, season):
    """Combinazione y1-y2: file multi-anno ensemble (come seasons/03, _bias_leadyears)."""
    lead, n = f"{y1}-{y2}", y2 - y1 + 1

    def open_exp(exp):
        ds = xr.open_dataset(Path(POST_DATA) / exp / "1x1" / var /
                             f"{exp}_{var}_Amon_EC-Earth3_dcppA-hindcast_lead_{lead}_1x1_ensemble_m{season}_rad.nc").load()
        ds["time"] = af.season_window_time(ds["time"].values, n, "model")
        return ds

    ctrl, sens = open_exp(exp_ctrl), open_exp(exp_sens)
    era = xr.open_dataset(Path(WORK_DIR) / f"ERA5_{era_var}_1x1_{n}{season}.nc").load()
    era["time"] = af.season_window_time(era["time"].values, n, "obs")

    # abbinamento per anno solare, dal 1999 (come seasons/03)
    ctrl, sens, era = (x.assign_coords(time=pd.to_datetime(x["time"].values).year).sel(time=slice(1999, None))
                       for x in (ctrl, sens, era))
    return _common(ctrl, sens, era, f"{season} {lead}")


def _summary(out, detrend):
    g = out[""]
    star = " *" if g["sig"] else ""
    return (f"{'senza trend' if detrend else 'ACC'} CTRL {float(g['ctrl_em']):.2f} "
            f"SENS {float(g['sens_em']):.2f}{star}")


def _compute_all(ctrl, sens, era, var, era_var, exp_ctrl, exp_sens, label, season, save_path, bootstrap, detrends):
    """ACC con e/o senza trend (detrends, es. (False, True)) sugli stessi dati
    letti una volta. Ritorna (tutti i file scritti esistono, riassunto)."""
    files, parts = [], []
    for detrend in detrends:
        out = _acc_regions(ctrl, sens, era, var, era_var, bootstrap, detrend)
        files += _save(out, var, exp_ctrl, exp_sens, label, season, save_path, detrend)
        parts.append(_summary(out, detrend))
    ok = all(os.path.exists(f) for f in files)
    return ok, f"{ctrl.sizes['time']} stagioni; media d'ensemble globale: {'; '.join(parts)}"


def run_one_single(args):
    """Adattatore per Pool.imap_unordered (lead singolo): ritorna una stringa di
    esito invece di loggare su file (i processi spawn non condividono il log).
    args = (var, era_var, exp_ctrl, exp_sens, lead, season, save_path,
    bootstrap[, detrends]); detrends di base (False,): solo con il trend."""
    var, era_var, exp_ctrl, exp_sens, lead, season, save_path, bootstrap, *rest = args
    detrends = tuple(rest[0]) if rest else (False,)
    try:
        ctrl, sens, era = _load_single(var, era_var, exp_ctrl, exp_sens, lead, season, save_path)
        ok, txt = _compute_all(ctrl, sens, era, var, era_var, exp_ctrl, exp_sens, lead, season,
                               save_path, bootstrap, detrends)
        return f"{season} lead{lead} {'ok' if ok else 'ATTENZIONE: file non trovato dopo il salvataggio'} ({txt})"
    except Exception as e:
        return f"{season} lead{lead} ERRORE: {type(e).__name__}: {e}"


def run_one(args):
    """Adattatore per Pool.imap_unordered (combinazione di lead year y1-y2).
    args = (var, era_var, exp_ctrl, exp_sens, y1, y2, season, save_path,
    bootstrap[, detrends])."""
    var, era_var, exp_ctrl, exp_sens, y1, y2, season, save_path, bootstrap, *rest = args
    detrends = tuple(rest[0]) if rest else (False,)
    lead = f"{y1}-{y2}"
    try:
        ctrl, sens, era = _load_leadyears(var, era_var, exp_ctrl, exp_sens, y1, y2, season)
        ok, txt = _compute_all(ctrl, sens, era, var, era_var, exp_ctrl, exp_sens, lead, season,
                               save_path, bootstrap, detrends)
        return f"{season} {lead} {'ok' if ok else 'ATTENZIONE: file non trovato dopo il salvataggio'} ({txt})"
    except Exception as e:
        return f"{season} {lead} ERRORE: {type(e).__name__}: {e}"
