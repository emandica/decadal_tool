"""Plotting delle varianti stagionali della vegetazione (seasons/01-Figx1_cv_std_seasons,
seasons/02-Figx2_lai_trend_seasons).

Come in bias_seasons_lib, la funzione sta qui (e non nel notebook) perche' il
plotting gira in processi 'spawn' freschi (multiprocessing.Pool con
maxtasksperchild=1): ogni figura usa un processo che esce subito dopo, cosi' il
sistema operativo recupera tutta la memoria (map_plot lascia memoria a ogni
figura e il composito rilegge tre PNG a 600 dpi). I processi spawn non vedono le
funzioni definite nel notebook: devono stare in un modulo importabile.
Con il ProcessPoolExecutor del notebook originale (fork, 8 processi insieme) il
Pool moriva sul cluster.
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

import logging

import xarray as xr
import matplotlib
matplotlib.use("Agg")          # backend headless: niente ritenzione di figure
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from config import fig_dir
import albedo_functions as af

DPI = 600                      # come Fig. 1 (vegetation/01-Fig1_cv_std)
# caratteri come nei notebook di Fig. 1 e di prima: il processo spawn non vede
# il plt.rcParams.update fatto nel notebook
plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 20,
})
CV_STD_LEVELS = [0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]
# stessi livelli della differenza della cover in Fig. 1
CV_STD_DELTA_LEVELS = [-0.06, -0.05, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
# trend del LAI (per decennio): stessi livelli di Fig. 2 (vegetation/02-Fig2_lai_trend)
LAI_TREND_LEVELS = [-0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5]
LAI_TREND_DELTA_LEVELS = [-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def _load(save_path, fname, v):
    """Carica un array (piccolo) chiudendo subito il file."""
    with xr.open_dataset(os.path.join(save_path, fname)) as ds:
        return ds[v].load()


def _save(path):
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close("all")


def plot_cv_std_season(exp_ctrl, exp_sens, var, season, save_path):
    """std interannuale stagionale della cover (dal 1999): a) CTRL, b) SENS,
    c) SENS - CTRL con il p del test F, e composito fig1_{var}_{season}_1999.png."""
    try:
        ctrl = _load(save_path, f"{exp_ctrl}_{var}_{season}_std_1999.nc", "std")
        sens = _load(save_path, f"{exp_sens}_{var}_{season}_std_1999.nc", "std")
        p_value = _load(save_path, f"delta_{var}_{season}_std_p_1999.nc", "p")

        out = fig_dir("vegetazione/std_stagionale")
        files = [f"{out}/{exp_ctrl}_{var}_{season}_std_1999.png",
                 f"{out}/{exp_sens}_{var}_{season}_std_1999.png",
                 f"{out}/delta_{var}_{season}_std_1999.png"]

        af.map_plot(af.fix_longitude(ctrl), [], levels=CV_STD_LEVELS, title="a) DCPP-CTRL",
                    cmap="Greens", antartica=False)
        _save(files[0])
        af.map_plot(af.fix_longitude(sens), [], levels=CV_STD_LEVELS, title="b) DCPP-SENS",
                    cmap="Greens", antartica=False)
        _save(files[1])
        af.map_plot(af.fix_longitude(sens - ctrl), af.fix_longitude(p_value), levels=CV_STD_DELTA_LEVELS,
                    title="c) DCPP-SENS minus DCPP-CTRL", cmap="BrBG", antartica=False)
        _save(files[2])

        af.triple_figure(*[mpimg.imread(f) for f in files], f"{out}/fig1_{var}_{season}_1999.png")
        plt.close("all")
        return f"{var} {season} ok"
    except Exception as e:
        logging.exception(f"Error {var} {season}: {e}")
        return f"{var} {season} ERRORE: {e}"


def _plot_cv_std(args):
    """Adattatore per Pool.imap_unordered (che passa un solo argomento: una tupla)."""
    return plot_cv_std_season(*args)


def plot_lai_trend_season(exp_ctrl, exp_sens, var, season, save_path):
    """Trend stagionale del LAI (dal 1999, per decennio: pendenza per anno x 10):
    a) CTRL, b) SENS con il p della pendenza, c) SENS - CTRL con il p del test
    sulla differenza delle pendenze, e composito fig2_{var}_trend_{season}_1999.png."""
    try:
        ctrl = af.land_seas_mask(_load(save_path, f"{exp_ctrl}_{var}_trend_{season}_1999.nc", "slope"))
        sens = af.land_seas_mask(_load(save_path, f"{exp_sens}_{var}_trend_{season}_1999.nc", "slope"))
        p_ctrl = _load(save_path, f"{exp_ctrl}_{var}_trend_p_{season}_1999.nc", "p")
        p_sens = _load(save_path, f"{exp_sens}_{var}_trend_p_{season}_1999.nc", "p")
        p_delta = _load(save_path, f"delta_{var}_trend_p_{season}_1999.nc", "p_delta")

        out = fig_dir("vegetazione/trend_stagionale")
        files = [f"{out}/{exp_ctrl}_{var}_slope_{season}_1999.png",
                 f"{out}/{exp_sens}_{var}_slope_{season}_1999.png",
                 f"{out}/delta_{var}_slope_{season}_1999.png"]

        af.map_plot(af.fix_longitude(ctrl * 10), af.fix_longitude(p_ctrl), levels=LAI_TREND_LEVELS,
                    title="a) DCPP-CTRL", cmap="BrBG", type="pvalue", antartica=False)
        _save(files[0])
        af.map_plot(af.fix_longitude(sens * 10), af.fix_longitude(p_sens), levels=LAI_TREND_LEVELS,
                    title="b) DCPP-SENS", cmap="BrBG", type="pvalue", antartica=False)
        _save(files[1])
        af.map_plot(af.fix_longitude(sens * 10 - ctrl * 10), af.fix_longitude(p_delta),
                    levels=LAI_TREND_DELTA_LEVELS, title="c) DCPP-SENS minus DCPP-CTRL",
                    cmap="BrBG", type="pvalue", antartica=False)
        _save(files[2])

        af.triple_figure(*[mpimg.imread(f) for f in files], f"{out}/fig2_{var}_trend_{season}_1999.png")
        plt.close("all")
        return f"{var} {season} ok"
    except Exception as e:
        logging.exception(f"Error {var} {season}: {e}")
        return f"{var} {season} ERRORE: {e}"


def _plot_lai_trend(args):
    """Adattatore per Pool.imap_unordered (che passa un solo argomento: una tupla)."""
    return plot_lai_trend_season(*args)
