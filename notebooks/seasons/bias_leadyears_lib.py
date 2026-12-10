"""Bias globale/land/ocean stagionale: lead singolo (0..4) e combinazioni di
lead year (range contigui y1-y2).

Le funzioni stanno qui (e non nel notebook) perche' il calcolo gira in processi
'spawn' freschi (multiprocessing.Pool con maxtasksperchild=1): ogni task usa un
processo che esce subito dopo, cosi' il SO recupera tutta la memoria e non si
accumula stato tra un task e il successivo (il ProcessPoolExecutor con worker
riusati si e' rivelato fragile, per entrambi i percorsi: il pool crashava dopo
alcuni task senza una causa Python catturabile, probabile netCDF4/HDF5 su NFS
con processi forkati). I processi spawn non vedono le funzioni definite nel
notebook: devono stare in un modulo importabile come questo.

La SON del modello e' settembre-novembre, con il novembre preso dal lead year
dopo (preprocessing/season_aggregation_lib): il lead 4 non ha SON, quindi non
ci sono ne' la SON del lead 4 ne' le combinazioni SON fino al 4 (has_data).
I bias SON di quei casi rimasti da prima (SON di due mesi) si spostano con
retire_son_lead4.
"""
import os
import sys
from pathlib import Path

# rende config.py (in notebooks/) importabile anche da questa sottocartella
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

import numpy as np
import pandas as pd
import xarray as xr

from config import POST_DATA, WORK_DIR
import albedo_functions as af

OBSOLETE_DIR = "obsoleti_SON_2mesi"   # come in preprocessing/season_aggregation_lib


def has_data(season, last_lead):
    """False per la SON del lead 4 e per le combinazioni SON che arrivano al
    lead 4 (last_lead = lead singolo o y2 della combinazione): il novembre
    della SON sta nel lead year dopo, che per il lead 4 non c'e'."""
    return not (season == "SON" and int(last_lead) == 4)


def retire_son_lead4(var, exps, save_path):
    """Sposta in <save_path>/OBSOLETE_DIR i bias SON del lead 4 e delle
    combinazioni fino al 4 rimasti da prima (SON di due mesi), cosi' le figure
    non li leggono. Ritorna quanti file ha spostato."""
    base = Path(save_path)
    tags = ["lead_4"] + [f"leadyears_{y1}-4" for y1 in range(4)]
    n = 0
    for exp in exps:
        for tag in tags:
            for suff in ("", "_land", "_ocean"):
                f = base / f"{exp}_{var}_{tag}_1x1_global_average_all_members{suff}_SON_1999.nc"
                if f.exists():
                    (base / OBSOLETE_DIR).mkdir(exist_ok=True)
                    f.replace(base / OBSOLETE_DIR / f.name)
                    n += 1
    return n


def global_average(dset):
    lat_dim = "lat" if "lat" in dset.dims else "latitude"
    lon_dim = "lon" if "lon" in dset.dims else "longitude"
    weights = np.cos(np.deg2rad(dset[lat_dim]))
    weights.name = "weights"
    return dset.weighted(weights).mean((lat_dim, lon_dim))


def _compute_and_save(var, era_var, exp_ctrl, exp_sens, dset_ctrl, dset_sens, era, tag, season, save_path):
    """Bias scalare per membro (mean(ctrl) - mean(obs)), globale/land/ocean.
    Nomi di output: '{exp}_{var}_{tag}_1x1_global_average_all_members[_land|_ocean]_{season}_1999.nc'."""
    outputs = {}
    for suff, mask in (("", None), ("_land", "land"), ("_ocean", "ocean")):
        if mask is None:
            c, s, e = dset_ctrl[var], dset_sens[var], era[era_var]
        else:
            c = af.land_seas_mask(dset_ctrl[var], mask)
            s = af.land_seas_mask(dset_sens[var], mask)
            e = af.land_seas_mask(era[era_var], mask)
        cg = global_average(c).to_dataset(name=var)
        sg = global_average(s).to_dataset(name=var)
        eg = global_average(e).to_dataset(name=var)

        bias_ctrl = cg.mean("time", skipna=True) - eg.mean("time", skipna=True)
        bias_sens = sg.mean("time", skipna=True) - eg.mean("time", skipna=True)

        n_members = dset_ctrl.sizes["member"]
        member_ids = xr.DataArray(np.arange(1, n_members + 1), dims="member", name="member")
        bias_ctrl["member"] = member_ids
        bias_sens["member"] = member_ids

        ctrl_out = f"{save_path}/{exp_ctrl}_{var}_{tag}_1x1_global_average_all_members{suff}_{season}_1999.nc"
        sens_out = f"{save_path}/{exp_sens}_{var}_{tag}_1x1_global_average_all_members{suff}_{season}_1999.nc"
        bias_ctrl.to_netcdf(ctrl_out)
        bias_sens.to_netcdf(sens_out)
        outputs[suff or "global"] = ctrl_out

    return outputs


def _bias_leadyears(var, era_var, exp_ctrl, exp_sens, y1, y2, season, save_path):
    """Per un range di lead year (combinazione, y1-y2): legge i file multi-anno
    ensemble e calcola il bias. Salva con tag 'leadyears_{y1}-{y2}'."""
    lead = f"{y1}-{y2}"
    lead_number = y2 - y1 + 1

    dset_ctrl = xr.open_dataset(
        POST_DATA / exp_ctrl / "1x1" / var /
        f"{exp_ctrl}_{var}_Amon_EC-Earth3_dcppA-hindcast_lead_{lead}_1x1_ensemble_m{season}_rad.nc")
    dset_sens = xr.open_dataset(
        POST_DATA / exp_sens / "1x1" / var /
        f"{exp_sens}_{var}_Amon_EC-Earth3_dcppA-hindcast_lead_{lead}_1x1_ensemble_m{season}_rad.nc")
    era = xr.open_dataset(WORK_DIR / f"ERA5_{era_var}_1x1_{lead_number}{season}.nc")
    # NON rinominare: si accede a era[era_var] col nome originale ('2t').

    # Date del modello sulla convenzione dei file ERA5 stagionali
    # (af.season_window_time): con finestre pari ERA5 e' datato ~6 mesi dopo il
    # modello, e l'abbinamento per anno solare (sotto) da solo sfasava di un
    # anno MAM e JJA. Dopo questo passaggio le date coincidono.
    dset_ctrl["time"] = af.season_window_time(dset_ctrl["time"].values, lead_number, "model")
    dset_sens["time"] = af.season_window_time(dset_sens["time"].values, lead_number, "model")
    era["time"] = af.season_window_time(era["time"].values, lead_number, "obs")

    # Abbinamento per ANNO solare
    dset_ctrl = dset_ctrl.assign_coords(time=pd.to_datetime(dset_ctrl["time"].values).year)
    dset_sens = dset_sens.assign_coords(time=pd.to_datetime(dset_sens["time"].values).year)
    era = era.assign_coords(time=pd.to_datetime(era["time"].values).year)
    dset_ctrl = dset_ctrl.sel(time=slice(1999, None))
    dset_sens = dset_sens.sel(time=slice(1999, None))
    era = era.sel(time=slice(1999, None))
    # Stessi anni per modello e osservazione (come nella versione annuale): il
    # bias e' media(modello) - media(ERA5) fatte separatamente, e prima ERA5
    # includeva anche gli anni dopo l'ultima finestra del modello.
    common = np.intersect1d(np.intersect1d(dset_ctrl["time"].values, dset_sens["time"].values), era["time"].values)
    dset_ctrl, dset_sens, era = (x.sel(time=common) for x in (dset_ctrl, dset_sens, era))

    return _compute_and_save(var, era_var, exp_ctrl, exp_sens, dset_ctrl, dset_sens, era,
                             f"leadyears_{lead}", season, save_path)


def _bias_single_lead(var, era_var, exp_ctrl, exp_sens, lead, season, save_path):
    """Per un singolo lead time (0..4): legge i file annuali ensemble e calcola
    il bias. Salva con tag 'lead_{lead}' (stessi nomi di sempre, nessun prefisso)."""
    ctrl_path = f"{save_path}/{exp_ctrl}/{exp_ctrl}_{var}_Amon_EC-Earth3_dcppA-hindcast_*_gr_1x1_lead{lead}_rad_{season}.nc"
    dset_ctrl = xr.open_mfdataset(ctrl_path, concat_dim="member", combine="nested", chunks="auto").load()
    dset_ctrl["time"] = pd.to_datetime(dset_ctrl["time"].values).to_period("M").to_timestamp()

    sens_path = f"{save_path}/{exp_sens}/{exp_sens}_{var}_Amon_EC-Earth3_dcppA-hindcast_*_gr_1x1_lead{lead}_rad_{season}.nc"
    dset_sens = xr.open_mfdataset(sens_path, concat_dim="member", combine="nested", chunks="auto").load()
    dset_sens["time"] = pd.to_datetime(dset_sens["time"].values).to_period("M").to_timestamp()

    era = xr.open_dataset(f"{WORK_DIR}/ERA5_{era_var}_1x1_{season}.nc", chunks="auto").load()
    era["time"] = pd.to_datetime(era["time"].values).to_period("M").to_timestamp()

    start_date = "1999-09-01"
    dset_ctrl = dset_ctrl.sel(time=slice(start_date, None))
    dset_sens = dset_sens.sel(time=slice(start_date, None))
    era = era.sel(time=slice(start_date, None))
    # Stesse stagioni per modello e osservazione, come per le combinazioni e
    # nella versione annuale (877eb31): il bias e' media(modello) - media(ERA5)
    # fatte separatamente. Modello ed ERA5 sono datati all'inizio della stagione.
    common = np.intersect1d(np.intersect1d(dset_ctrl["time"].values, dset_sens["time"].values), era["time"].values)
    if common.size == 0:
        raise ValueError(f"{season} lead{lead}: nessuna stagione in comune tra CTRL, SENS ed ERA5")
    dset_ctrl, dset_sens, era = (x.sel(time=common) for x in (dset_ctrl, dset_sens, era))

    return _compute_and_save(var, era_var, exp_ctrl, exp_sens, dset_ctrl, dset_sens, era,
                             f"lead_{lead}", season, save_path)


def run_one(args):
    """Adattatore per Pool.imap_unordered (combinazioni di lead year): un solo
    argomento (tupla), ritorna una stringa di esito invece di loggare su file (i
    processi spawn non condividono l'handler di logging del notebook)."""
    var, era_var, exp_ctrl, exp_sens, y1, y2, season, save_path = args
    lead = f"{y1}-{y2}"
    try:
        outputs = _bias_leadyears(var, era_var, exp_ctrl, exp_sens, y1, y2, season, save_path)
        ok = all(os.path.exists(p) for p in outputs.values())
        return f"{season} {lead} {'ok' if ok else 'ATTENZIONE: file non trovato dopo il salvataggio'}"
    except Exception as e:
        return f"{season} {lead} ERRORE: {type(e).__name__}: {e}"


def run_one_single(args):
    """Adattatore per Pool.imap_unordered (lead singolo)."""
    var, era_var, exp_ctrl, exp_sens, lead, season, save_path = args
    try:
        outputs = _bias_single_lead(var, era_var, exp_ctrl, exp_sens, lead, season, save_path)
        ok = all(os.path.exists(p) for p in outputs.values())
        return f"{season} lead{lead} {'ok' if ok else 'ATTENZIONE: file non trovato dopo il salvataggio'}"
    except Exception as e:
        return f"{season} lead{lead} ERRORE: {type(e).__name__}: {e}"
