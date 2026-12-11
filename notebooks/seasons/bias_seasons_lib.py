"""Mappe di bias stagionali (seasons/04): calcolo (04-BIAS_seasons) e figure
(04-Fig4_BIAS_plot_seasons), come la Fig. 4 annuale (bias/bias_lib.py).

Calcolo e figure girano in processi 'spawn' freschi (multiprocessing.Pool con
maxtasksperchild=1): ogni task usa un processo che esce subito dopo, cosi' il
sistema operativo recupera tutta la memoria (map_plot lascia memoria a ogni
figura e ne' plt.close ne' gc la recuperano) e non si usano handle di file
ereditati con un fork. I processi spawn non vedono le funzioni definite nel
notebook: devono stare in un modulo importabile come questo. Ogni task
ritorna una stringa di esito, errori compresi, che il notebook stampa.

SON: la SON del modello e' settembre-novembre, con il novembre preso dal lead
year dopo (preprocessing/season_aggregation_lib), quindi non ci sono
combinazioni SON fino al lead 4 (combos, has_data di bias_leadyears_lib). I
risultati SON di quelle combinazioni rimasti da prima (SON di due mesi) si
spostano con retire_son_lead4.
"""
import os
import sys

# rende config.py (in notebooks/) importabile anche da questa sottocartella
_cfg = os.path.dirname(os.path.abspath(__file__))
while _cfg != os.path.dirname(_cfg):
    if os.path.exists(os.path.join(_cfg, "config.py")):
        if _cfg not in sys.path:
            sys.path.insert(0, _cfg)
        break
    _cfg = os.path.dirname(_cfg)
# e bias_leadyears_lib, qui accanto
_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

# HDF5/netCDF4 su NFS + processi: disabilita il file locking (prima di xarray)
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import xskillscore as xs
import dask
import matplotlib
matplotlib.use("Agg")          # backend headless: niente ritenzione di figure
import matplotlib.pyplot as plt
from scipy import stats

from config import POST_DATA, WORK_DIR, fig_dir
import albedo_functions as af
from bias_leadyears_lib import has_data, OBSOLETE_DIR

DPI = 600   # come la Fig. 4 annuale


def combos(season):
    """Combinazioni di lead year (y1, y2) che esistono per la stagione: per
    SON niente combinazioni fino al lead 4."""
    return [(y1, y2) for y1 in range(5) for y2 in range(y1 + 1, 5) if has_data(season, y2)]


def _outputs(exp_ctrl, exp_sens, var, lead, season):
    """Nomi dei file di process_lead_years_season (in save_path)."""
    return {"bias_ctrl": f"{exp_ctrl}_{var}_lead_{lead}_bias_{season}.nc",
            "bias_sens": f"{exp_sens}_{var}_lead_{lead}_bias_{season}.nc",
            "p_ctrl": f"{exp_ctrl}_{var}_lead_{lead}_bias_p_{season}.nc",
            "p_sens": f"{exp_sens}_{var}_lead_{lead}_bias_p_{season}.nc",
            "delta_q": f"delta_{var}_lead_{lead}_bias_quantile_{season}.nc",
            "delta_p": f"delta_{var}_lead_{lead}_bias_p_{season}.nc"}


def retire_son_lead4(exp_ctrl, exp_sens, var, save_path):
    """Sposta in <save_path>/OBSOLETE_DIR i risultati SON delle combinazioni
    fino al lead 4 rimasti da prima (SON di due mesi), cosi' le figure non li
    leggono. Ritorna quanti file ha spostato."""
    base = Path(save_path)
    n = 0
    for y1 in range(4):
        for name in _outputs(exp_ctrl, exp_sens, var, f"{y1}-4", "SON").values():
            f = base / name
            if f.exists():
                (base / OBSOLETE_DIR).mkdir(exist_ok=True)
                f.replace(base / OBSOLETE_DIR / name)
                n += 1
    return n


# ------------------------------------------------------------------ calcolo

def bootstrap_quantile_bias(sens, ctrl, ref, iterations=1000):
    """Vecchio bootstrap a pool SENS+CTRL (BOOTSTRAP='pooled'), com'era nel
    notebook: media su membri e tempo prima di compute, cosi' si materializza
    solo (iteration, lat, lon)."""
    with dask.config.set(**{"array.slicing.split_large_chunks": True}):
        f = xr.concat([sens, ctrl], dim="member").chunk({"member": -1})
        f_ra = xs.resampling.resample_iterations(f, iterations, "member", replace=True).mean("member").squeeze()
        f_rb = xs.resampling.resample_iterations(f, iterations, "member", replace=True).mean("member").squeeze()
        bias_f_ra = (f_ra.mean("time") - ref).compute()
        bias_f_rb = (f_rb.mean("time") - ref).compute()
        delta_bias = bias_f_ra - bias_f_rb
        sig_delta = delta_bias.quantile([0.025, 0.05, 0.10, 0.90, 0.95, 0.975], dim="iteration")
    return sig_delta


def process_lead_years_season(exp_ctrl, exp_sens, var, era_var, y1, y2, season, save_path, bootstrap="block"):
    """Mappe di bias (media d'ensemble - ERA5, media nel tempo) + t-test per
    punto + bootstrap della differenza SENS - CTRL, per una combinazione di
    lead year (y1-y2) e una stagione. Era la funzione del notebook
    04-BIAS_seasons; stessa logica, in piu':
      - le date usate sono solo gli anni comuni a CTRL, SENS ed ERA5 (prima
        ogni bias si allineava con ERA5 per conto suo: stessi anni nei fatti);
      - p-value bilaterale della differenza (delta_..._bias_p_{season}.nc),
        per il pannello c) della figura, dalla stessa estrazione dei quantili
        (af.block_bootstrap_bias_quantiles_pvalue), come bias_lib annuale;
      - attributo 'periodo' (anni usati) nei file.
    File: esperimenti POST_DATA/<exp>/1x1/<var>/..._lead_{y1}-{y2}_1x1_ensemble_m{season}_rad.nc,
    osservazioni WORK_DIR/ERA5_{era_var}_1x1_{n}{season}.nc (famiglia 2t,
    spaziale). Ritorna una stringa di esito."""
    lead = f"{y1}-{y2}"
    lead_number = y2 - y1 + 1
    try:
        if not has_data(season, y2):
            raise ValueError("SON fino al lead 4: non esiste (novembre nel lead year dopo)")
        dset = {}
        for exp in (exp_ctrl, exp_sens):
            path = POST_DATA / exp / "1x1" / var / f"{exp}_{var}_Amon_EC-Earth3_dcppA-hindcast_lead_{lead}_1x1_ensemble_m{season}_rad.nc"
            ds = xr.open_dataset(path)
            ds["time"] = af.season_window_time(ds["time"].values, lead_number, "model")
            dset[exp] = ds
        obs = xr.open_dataset(WORK_DIR / f"ERA5_{era_var}_1x1_{lead_number}{season}.nc")
        obs = obs.rename({era_var: var})
        obs["time"] = af.season_window_time(obs["time"].values, lead_number, "obs")

        # Abbinamento per anno solare: dopo af.season_window_time modello ed
        # ERA5 della stessa finestra hanno la stessa data. Analisi dal 1999,
        # sugli anni comuni ai tre.
        dset_ctrl, dset_sens = (dset[e].assign_coords(time=pd.to_datetime(dset[e]["time"].values).year)
                                for e in (exp_ctrl, exp_sens))
        obs = obs.assign_coords(time=pd.to_datetime(obs["time"].values).year)
        dset_ctrl, dset_sens, obs = (x.sel(time=slice(1999, None)) for x in (dset_ctrl, dset_sens, obs))
        common = np.intersect1d(np.intersect1d(dset_ctrl["time"].values, dset_sens["time"].values), obs["time"].values)
        if common.size < 3:
            raise ValueError(f"solo {common.size} anni in comune tra CTRL, SENS ed ERA5")
        dset_ctrl, dset_sens, obs = (x.sel(time=common) for x in (dset_ctrl, dset_sens, obs))
        periodo = f"anni {common[0]}-{common[-1]} ({common.size}), comuni a CTRL, SENS ed ERA5"

        # bias medio nel tempo e t-test per punto (bias != 0 nel tempo)
        bias_ctrl_ts = dset_ctrl[var].mean("member") - obs[var]
        bias_sens_ts = dset_sens[var].mean("member") - obs[var]
        bias_ctrl = bias_ctrl_ts.mean("time")
        bias_sens = bias_sens_ts.mean("time")
        _, ctrl_p = stats.ttest_1samp(bias_ctrl_ts, popmean=0, axis=0)
        _, sens_p = stats.ttest_1samp(bias_sens_ts, popmean=0, axis=0)
        ctrl_p = xr.DataArray(ctrl_p, coords=bias_ctrl.coords, dims=["lat", "lon"], name="p")
        sens_p = xr.DataArray(sens_p, coords=bias_sens.coords, dims=["lat", "lon"], name="p")

        # differenza SENS - CTRL: quantili (formato di prima) e p-value bilaterale
        if bootstrap == "block":
            delta_q, delta_p, _ = af.block_bootstrap_bias_quantiles_pvalue(dset_sens[var], dset_ctrl[var], obs[var])
        else:
            delta_q = bootstrap_quantile_bias(dset_ctrl, dset_sens, obs.mean("time"))
            delta_p, _ = af.pooled_bootstrap_delta_pvalue(dset_sens[var], dset_ctrl[var], obs[var], statistic="bias")

        out = {k: Path(save_path) / v for k, v in _outputs(exp_ctrl, exp_sens, var, lead, season).items()}
        attrs = {"periodo": periodo}
        bias_ctrl.to_dataset(name=var).assign_attrs(attrs).to_netcdf(out["bias_ctrl"])
        bias_sens.to_dataset(name=var).assign_attrs(attrs).to_netcdf(out["bias_sens"])
        ctrl_p.to_dataset().assign_attrs(attrs).to_netcdf(out["p_ctrl"])
        sens_p.to_dataset().assign_attrs(attrs).to_netcdf(out["p_sens"])
        delta_q.assign_attrs(attrs).to_netcdf(out["delta_q"])
        delta_p.to_dataset(name="p").assign_attrs(attrs).to_netcdf(out["delta_p"])
        return f"{season} {lead} ok ({periodo})"
    except Exception as e:
        return f"{season} {lead} ERRORE: {type(e).__name__}: {e}"


def run_one(args):
    """Adattatore per Pool.imap_unordered: (exp_ctrl, exp_sens, var, era_var,
    y1, y2, season, save_path[, bootstrap])."""
    return process_lead_years_season(*args)


# ------------------------------------------------------------------ figure

def _load(save_path, fname, v):
    """Carica un array (piccolo) chiudendo subito il file."""
    with xr.open_dataset(Path(save_path) / fname) as ds:
        return ds[v].load()


def common_levels(exp_ctrl, exp_sens, var, save_path, cases):
    """Livelli di colore comuni a tutte le stagioni e combinazioni in cases
    [(y1, y2, stagione), ...] (af.symmetric_levels): (livelli del bias di CTRL
    e SENS, livelli della differenza SENS - CTRL)."""
    biases, deltas = [], []
    for y1, y2, season in cases:
        names = _outputs(exp_ctrl, exp_sens, var, f"{y1}-{y2}", season)
        c = _load(save_path, names["bias_ctrl"], var)
        s = _load(save_path, names["bias_sens"], var)
        biases += [c.values, s.values]
        deltas.append((s - c).values)
    return af.symmetric_levels(*biases), af.symmetric_levels(*deltas)


def plot_bias_season(exp_ctrl, exp_sens, var, y1, y2, season, save_path, levels=None, levels_delta=None):
    """Figura di bias per una combinazione di lead year e una stagione, come
    bias_lib.plot_lead_years_bias (Fig. 4 annuale): a) CTRL e b) SENS (x dove
    il bias non e' significativo, t-test), c) SENS - CTRL (x dove la
    differenza non e' significativa, bootstrap di 04-BIAS_seasons), montati in
    fig4_{var}_bias_{y1}-{y2}_{stagione}_1999.png in FIG_DIR/bias/mappe_stagionali. Senza livelli si calcolano
    da questa figura; per confrontare stagioni e combinazioni conviene passare
    quelli di common_levels."""
    lead = f"{y1}-{y2}"
    try:
        names = _outputs(exp_ctrl, exp_sens, var, lead, season)
        if not (Path(save_path) / names["delta_p"]).exists():
            return (f"{season} {lead} ERRORE: manca {names['delta_p']}: rifare 04-BIAS_seasons "
                    "(ora salva il p-value della differenza)")
        bias_ctrl = _load(save_path, names["bias_ctrl"], var)
        bias_sens = _load(save_path, names["bias_sens"], var)
        p_ctrl = _load(save_path, names["p_ctrl"], "p")
        p_sens = _load(save_path, names["p_sens"], "p")
        p_delta = _load(save_path, names["delta_p"], "p")
        delta = bias_sens - bias_ctrl

        levels = levels if levels is not None else af.symmetric_levels(bias_ctrl, bias_sens)
        levels_delta = levels_delta if levels_delta is not None else af.symmetric_levels(delta)

        out = fig_dir("bias/mappe_stagionali")
        pngs = [f"{out}/{exp_ctrl}_{var}_bias_{season}_{lead}.png",
                f"{out}/{exp_sens}_{var}_bias_{season}_{lead}.png",
                f"{out}/delta_{var}_bias_{season}_{lead}.png"]
        # p di ttest_1samp e del bootstrap = bilaterali -> type="pvalue"
        panels = [(bias_ctrl, p_ctrl, levels, "a) DCPP-CTRL"),
                  (bias_sens, p_sens, levels, "b) DCPP-SENS"),
                  (delta, p_delta, levels_delta, "c) DCPP-SENS minus DCPP-CTRL")]
        for (field, p, lev, title), png in zip(panels, pngs):
            af.map_plot(field, p, levels=lev, title=title, type="pvalue", cmap="RdBu_r", antartica=False)
            plt.savefig(png, dpi=DPI, bbox_inches="tight")
            plt.close("all")

        import matplotlib.image as mpimg
        af.triple_figure(*[mpimg.imread(p) for p in pngs], f"{out}/fig4_{var}_bias_{lead}_{season}_1999.png")
        plt.close("all")
        return f"{season} {lead} ok"
    except Exception as e:
        return f"{season} {lead} ERRORE: {type(e).__name__}: {e}"


def _plot_one(args):
    """Adattatore per Pool.imap_unordered (che passa un solo argomento: una tupla)."""
    return plot_bias_season(*args)
