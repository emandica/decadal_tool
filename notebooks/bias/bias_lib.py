"""Bias globale annuale (04-BIAS.ipynb): per combinazione di lead year (y1-y2).

Le funzioni stanno qui (e non nel notebook) perche' il calcolo gira in processi
'spawn' freschi (multiprocessing.Pool con maxtasksperchild=1): stesso motivo e
stessa soluzione gia' applicata a notebooks/seasons/bias_leadyears_lib.py - il
ProcessPoolExecutor con worker riusati (usato qui in precedenza) si e'
rivelato fragile su questo cluster (BrokenProcessPool: "A process in the
process pool was terminated abruptly"), probabile netCDF4/HDF5 su NFS con
processi forkati. I processi spawn non vedono le funzioni definite nel
notebook: devono stare in un modulo importabile come questo.
"""
import os
import sys

# rende config.py (in notebooks/) importabile
_cfg = os.path.dirname(os.path.abspath(__file__))
while _cfg != os.path.dirname(_cfg):
    if os.path.exists(os.path.join(_cfg, "config.py")):
        if _cfg not in sys.path:
            sys.path.insert(0, _cfg)
        break
    _cfg = os.path.dirname(_cfg)

# HDF5/netCDF4 su NFS + processi possono soffrire di problemi di locking;
# disabilita il file locking HDF5 (fix standard per NFS). Va fatto PRIMA di
# importare xarray/netCDF4.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import pandas as pd
import xarray as xr
import xskillscore as xs
import dask
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from config import POST_DATA, WORK_DIR, fig_dir
import albedo_functions as af

# Inizio del periodo analizzato, come 03-global_bias_tas e 05-global_acc (che
# leggono gli stessi file d'ensemble con lo stesso allineamento a ERA5) e come
# la versione stagionale seasons/04-BIAS_seasons.
START_DATE = "1999-09-01"


def bootstrap_quantile_bias(sens, ctrl, ref, iterations=1000):
    """Identica alla funzione originale nel notebook (era la cella 3): logica
    non toccata, solo spostata qui perche' serve dentro process_lead_years."""
    with dask.config.set(**{"array.slicing.split_large_chunks": True}):
        f = xr.concat([sens, ctrl], dim="member").chunk({"member": -1})
        f_ra = xs.resampling.resample_iterations(f, iterations, "member", replace=True).mean("member").squeeze().compute()
        f_rb = xs.resampling.resample_iterations(f, iterations, "member", replace=True).mean("member").squeeze().compute()
        bias_f_ra = f_ra.mean("time") - ref
        bias_f_rb = f_rb.mean("time") - ref
        delta_bias = bias_f_ra - bias_f_rb
        sig_delta = delta_bias.chunk(dict(iteration=-1)).quantile([0.025, 0.05, 0.10, 0.90, 0.95, 0.975], dim="iteration")
    return sig_delta


def process_lead_years(exp_ctrl, exp_sens, var, era_var, y1, y2, save_path, bootstrap="block", start=START_DATE):
    """Identica alla funzione originale nel notebook (era la cella 4), stessa
    logica bit-per-bit. Unico cambiamento strutturale: 'DATA_PATH'/'OBS_PATH'/
    'era_var' erano variabili GLOBALI del notebook (invisibili a un processo
    spawn, che parte da un interprete pulito) - qui 'era_var' e' un parametro
    esplicito, 'DATA_PATH'/'OBS_PATH' sono sostituiti dai loro valori diretti
    (POST_DATA/WORK_DIR, cosi' erano definiti nel notebook originale: DATA_PATH
    = POST_DATA, OBS_PATH = WORK_DIR). Nessuna modifica di logica scientifica.

    Gli errori non vengono piu' loggati su file (logging.exception): i
    processi spawn non condividono l'handler di logging del notebook, quindi
    quei messaggi non arrivavano mai a destinazione. Si ritorna invece una
    stringa di esito, stampata dal notebook - stesso schema gia' in uso in
    bias_leadyears_lib.py e in tutta la pipeline cover_regression.

    Periodo: dal 2026-12-01 bias, t-test e bootstrap usano solo le date da
    `start` (default START_DATE = '1999-09-01'), come 03-global_bias_tas,
    05-global_acc e seasons/04-BIAS_seasons. Nell'originale le serie dal 1999
    (dset_ctrl_1999, dset_sens_1999, obs_1999) venivano calcolate ma non
    usate, e tutto girava sulla serie COMPLETA (inizializzazioni dal 1993):
    la Fig. 4 annuale non era confrontabile con le altre figure ne' con la
    sua versione stagionale. start=None riproduce la serie completa. I nomi
    dei file in uscita non cambiano (il periodo e' nell'attributo 'periodo').

    bootstrap: metodo per i quantili della differenza di bias SENS - CTRL.
    'block' (default) = af.block_bootstrap_quantile_bias, Goddard 2013 /
    Smith 2019, sugli stessi anni delle mappe di bias; 'pooled' = la
    bootstrap_quantile_bias originale qui sopra. Stesso formato di uscita."""
    lead = f"{y1}-{y2}"
    lead_number = y2 - y1 + 1
    try:
        dset_ctrl_path = POST_DATA / exp_ctrl / "1x1" / var / f"{exp_ctrl}_{var}_Amon_EC-Earth3_dcppA-hindcast_lead_{lead}_1x1_ensemble_rad.nc"
        dset_ctrl = xr.open_dataset(dset_ctrl_path)
        dset_ctrl["time"] = pd.to_datetime(dset_ctrl["time"].values).normalize().to_period("M").start_time

        dset_sens_path = POST_DATA / exp_sens / "1x1" / var / f"{exp_sens}_{var}_Amon_EC-Earth3_dcppA-hindcast_lead_{lead}_1x1_ensemble_rad.nc"
        dset_sens = xr.open_dataset(dset_sens_path)
        dset_sens["time"] = pd.to_datetime(dset_sens["time"].values).normalize().to_period("M").start_time

        obs_path = WORK_DIR / f"ERA5_{era_var}_1x1_{lead_number}year.nc"
        obs = xr.open_dataset(obs_path)
        if lead_number in [2, 4]:
            obs["time"] = pd.to_datetime(obs["time"].values) - pd.DateOffset(months=1)
        obs["time"] = pd.to_datetime(obs["time"].values).normalize().to_period("M").start_time
        obs = obs.rename({f"{era_var}": f"{var}"})
        obs = obs.sel(time=slice(dset_ctrl.time[0], dset_ctrl.time[-1]))

        if start is not None:          # stesso taglio di 05-global_acc (main_script_ly)
            dset_ctrl = dset_ctrl.sel(time=slice(start, None))
            dset_sens = dset_sens.sel(time=slice(start, None))
            obs = obs.sel(time=slice(start, None))
        periodo = (f"date da {start}: {str(obs.time.values[0])[:7]} ... {str(obs.time.values[-1])[:7]}, "
                   f"{obs.sizes['time']} tempi" if start is not None else "serie completa")

        bias_ctrl_time_series = dset_ctrl[var].mean("member") - obs[var]
        bias_ctrl = bias_ctrl_time_series.mean("time")

        bias_sens_time_series = dset_sens[var].mean("member") - obs[var]
        bias_sens = bias_sens_time_series.mean("time")

        _, ctrl_p_value = stats.ttest_1samp(bias_ctrl_time_series, popmean=0, axis=0)
        _, sens_p_value = stats.ttest_1samp(bias_sens_time_series, popmean=0, axis=0)

        ctrl_p_value = xr.DataArray(data=ctrl_p_value, coords=bias_ctrl.coords, dims=["lat", "lon"], name="p")
        sens_p_value = xr.DataArray(data=sens_p_value, coords=bias_sens.coords, dims=["lat", "lon"], name="p")

        # differenza SENS - CTRL: quantili (formato di prima) e p-value bilaterale
        # per punto, che serve al pannello c) di Fig. 4
        if bootstrap == "block":
            delta, delta_p, _ = af.block_bootstrap_bias_quantiles_pvalue(dset_sens[var], dset_ctrl[var], obs[var])
        else:
            delta = bootstrap_quantile_bias(dset_ctrl, dset_sens, obs.mean("time"))
            delta_p, _ = af.pooled_bootstrap_delta_pvalue(dset_sens[var], dset_ctrl[var], obs[var], statistic="bias")

        ctrl_outfile = f"{save_path}/{exp_ctrl}_{var}_lead_{lead}_bias.nc"
        sens_outfile = f"{save_path}/{exp_sens}_{var}_lead_{lead}_bias.nc"
        ctrl_p_outfile = f"{save_path}/{exp_ctrl}_{var}_lead_{lead}_bias_p.nc"
        sens_p_outfile = f"{save_path}/{exp_sens}_{var}_lead_{lead}_bias_p.nc"
        delta_outfile = f"{save_path}/delta_{var}_lead_{lead}_bias_quantile.nc"
        delta_p_outfile = f"{save_path}/delta_{var}_lead_{lead}_bias_p.nc"

        attrs = {"periodo": periodo}
        bias_ctrl.to_dataset(name=var).assign_attrs(attrs).to_netcdf(ctrl_outfile)
        bias_sens.to_dataset(name=var).assign_attrs(attrs).to_netcdf(sens_outfile)
        ctrl_p_value.to_dataset().assign_attrs(attrs).to_netcdf(ctrl_p_outfile)
        sens_p_value.to_dataset().assign_attrs(attrs).to_netcdf(sens_p_outfile)
        delta.assign_attrs(attrs).to_netcdf(delta_outfile)
        delta_p.to_dataset(name="p").assign_attrs(attrs).to_netcdf(delta_p_outfile)

        return f"{lead} ok ({periodo})"
    except Exception as e:
        return f"{lead} ERRORE: {type(e).__name__}: {e}"


def run_one(args):
    """Adattatore per Pool.imap_unordered: un solo argomento (tupla); l'ottavo
    elemento (metodo di bootstrap, default 'block') e il nono (inizio del
    periodo, default START_DATE) sono facoltativi."""
    exp_ctrl, exp_sens, var, era_var, y1, y2, save_path, *rest = args
    return process_lead_years(exp_ctrl, exp_sens, var, era_var, y1, y2, save_path, *rest)


def common_levels(exp_ctrl, exp_sens, var, save_path, leads):
    """Livelli di colore comuni a tutte le combinazioni di lead year (af.symmetric_levels):
    (livelli del bias di CTRL e SENS, livelli della differenza SENS - CTRL)."""
    biases, deltas = [], []
    for lead in leads:
        b = {}
        for exp in (exp_ctrl, exp_sens):
            with xr.open_dataset(f"{save_path}/{exp}_{var}_lead_{lead}_bias.nc") as ds:
                b[exp] = ds[var].load()
        biases += [b[exp_ctrl].values, b[exp_sens].values]
        deltas.append((b[exp_sens] - b[exp_ctrl]).values)
    return af.symmetric_levels(*biases), af.symmetric_levels(*deltas)


def plot_lead_years_bias(args):
    """Figure di bias per una combinazione di lead-year (04-Fig4_BIAS_plot),
    a partire dai file .nc salvati da process_lead_years/run_one. Corregge
    due bug dell'originale (era ProcessPoolExecutor + funzione nel notebook):

    1. I p-value salvati da process_lead_years hanno nome variabile 'p' (vedi
       xr.DataArray(..., name="p") sopra), non var/'tas': passare l'intero
       Dataset a af.map_plot falliva dentro significance_mask ("cannot
       directly convert an xarray.Dataset into a numpy array") - va
       indicizzato esplicitamente con ["p"].
    2. Il nome del PNG salvato nell'originale non includeva la combinazione
       di lead-year (era sempre '{exp}_{var}_bias.png'): con 10 combinazioni
       elaborate in parallelo, ogni chiamata sovrascriveva lo stesso file -
       restava visibile solo l'ultima completata (ordine non deterministico
       coi processi paralleli), le altre 9 andavano perse silenziosamente.
       Qui il nome include '{lead}'.

    Dal 2026-12-02 la figura ha tre pannelli, come Fig. 1-2: a) CTRL, b) SENS
    (x dove il bias non e' significativo, t-test) e c) SENS - CTRL (x dove la
    differenza non e' significativa, bootstrap a blocchi: file
    delta_{var}_lead_{lead}_bias_p.nc di process_lead_years), montati in
    fig4_{var}_bias_{lead}_1999.png (in FIG_DIR/bias/mappe). args: (exp_ctrl, exp_sens, var, y1, y2,
    save_path[, levels, levels_delta]); senza livelli si calcolano da questa
    combinazione (af.symmetric_levels), ma per confrontare le combinazioni
    conviene passare quelli comuni di common_levels: la vecchia scala fissa
    +-0.5 K saturava quasi tutta la mappa.
    """
    exp_ctrl, exp_sens, var, y1, y2, save_path, *rest = args
    lead = f"{y1}-{y2}"
    try:
        dset_ctrl = xr.open_dataset(f"{save_path}/{exp_ctrl}_{var}_lead_{lead}_bias.nc")
        dset_sens = xr.open_dataset(f"{save_path}/{exp_sens}_{var}_lead_{lead}_bias.nc")
        dset_ctrl_p = xr.open_dataset(f"{save_path}/{exp_ctrl}_{var}_lead_{lead}_bias_p.nc")
        dset_sens_p = xr.open_dataset(f"{save_path}/{exp_sens}_{var}_lead_{lead}_bias_p.nc")
        delta_p_file = f"{save_path}/delta_{var}_lead_{lead}_bias_p.nc"
        if not os.path.exists(delta_p_file):
            return f"{lead} ERRORE: manca {os.path.basename(delta_p_file)}: rifare 04-BIAS (ora salva il p-value della differenza)"
        delta_p = xr.open_dataset(delta_p_file)
        delta = dset_sens[var] - dset_ctrl[var]

        levels = rest[0] if len(rest) > 0 and rest[0] is not None else af.symmetric_levels(dset_ctrl[var], dset_sens[var])
        levels_delta = rest[1] if len(rest) > 1 and rest[1] is not None else af.symmetric_levels(delta)

        out = fig_dir("bias/mappe")
        pngs = [f"{out}/{exp_ctrl}_{var}_lead_{lead}_bias.png",
                f"{out}/{exp_sens}_{var}_lead_{lead}_bias.png",
                f"{out}/delta_{var}_lead_{lead}_bias.png"]
        # p di ttest_1samp e del bootstrap = bilaterali -> type="pvalue"
        panels = [(dset_ctrl[var], dset_ctrl_p["p"], levels, "a) DCPP-CTRL"),
                  (dset_sens[var], dset_sens_p["p"], levels, "b) DCPP-SENS"),
                  (delta, delta_p["p"], levels_delta, "c) DCPP-SENS minus DCPP-CTRL")]
        for (field, p, lev, title), png in zip(panels, pngs):
            # blu = piu' freddo, rosso = piu' caldo (prima BrBG, col freddo in marrone)
            af.map_plot(field, p, levels=lev, title=title, type="pvalue", cmap="RdBu_r", antartica=False)
            plt.savefig(png, dpi=600, bbox_inches="tight")
            plt.close("all")

        import matplotlib.image as mpimg
        af.triple_figure(*[mpimg.imread(p) for p in pngs], f"{out}/fig4_{var}_bias_{lead}_1999.png")
        plt.close("all")
        return f"{lead} ok"
    except Exception as e:
        return f"{lead} ERRORE: {type(e).__name__}: {e}"
