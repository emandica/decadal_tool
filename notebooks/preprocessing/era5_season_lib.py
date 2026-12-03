"""Medie stagionali di ERA5 (DJF, MAM, JJA, SON) e loro medie mobili su 2-5
anni: i file osservati ERA5_{var}_1x1_{stag}.nc e ERA5_{var}_1x1_{n}{stag}.nc
in WORK_DIR, letti da seasonal_ACC_calculation, 05-Serie_temporale_anomalie,
seasons/ e cover_regression/seasons/.

Portato da decadal_tool/decadal/00-process_2025/03c_seasonal_era5_aggregation
(originale, fuori dal repo). Stessi passaggi, stesse date e stessi nomi di
file, con queste differenze:

1. Per ogni variabile il file mensile d'ingresso e la variabile che deve
   contenere sono scritti in ERA5_INPUTS; se il file non la contiene ci si
   ferma prima di scrivere. Nell'originale il nome dei file d'uscita veniva
   da `var`, il contenuto da qualunque file si aprisse: il 2025-05-22 tutti i
   20 file stagionali ERA5_snd_* sono stati riscritti con la temperatura (2t),
   mentre gli annuali ERA5_snd_1x1_{n}year.nc sono rimasti giusti.
2. Nei file d'uscita c'e' solo quella variabile.
3. Ogni file scritto viene riletto per controllare la variabile; se ne
   sostituisce uno con un contenuto diverso, lo dice.

Calcolo (come l'originale):
  - serie mensile da novembre 1993 a ottobre 2019 (PERIOD); il primo mese
    (novembre 1993) si scarta;
  - stagioni con resample trimestrale ('QS-DEC' ecc.), tenendo i trimestri che
    iniziano a dicembre, marzo, giugno, settembre: data = primo giorno della
    stagione. SON e' settembre-novembre, tranne l'ultimo (2019: settembre-
    ottobre, la serie finisce a ottobre);
  - medie mobili rolling(time=n, center=True) per n = 2..5 (WINDOWS), senza
    le date ai bordi (dropna su tutte NaN). Con n pari la data e' quella della
    stagione subito a destra del centro: e' la convenzione su cui si basa
    af.season_window_time, da non cambiare.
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

# HDF5/netCDF4 su NFS: disabilita il file locking (prima di xarray)
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from pathlib import Path

import pandas as pd
import xarray as xr

from config import ERA5_ROOT, WORK_DIR

# var nei nomi dei file d'uscita -> (file mensile sotto ERA5_ROOT, variabile che deve contenere).
# Per aggiungere una variabile: il suo file mensile e il nome della variabile dentro.
ERA5_INPUTS = {
    # snow depth in m: 1000 * sd / rsn (00-process_2025/01e_era5_snow_depth, fuori dal repo)
    "snd": ("snd/snd_era5_mon_194001_202212_r.nc", "snd"),
}
PERIOD = ("1993-11", "2019-10")
WINDOWS = (2, 3, 4, 5)
# stagione -> (frequenza del resample, mese d'inizio dei trimestri da tenere)
SEASONS = {"DJF": ("QS-DEC", 12), "MAM": ("QS-MAR", 3), "JJA": ("QS-JUN", 6), "SON": ("QS-SEP", 9)}


def seasonal_means(ds, period=PERIOD):
    """Medie stagionali di un Dataset mensile: dict stagione -> Dataset con
    una data per stagione (il primo giorno)."""
    ds = ds.sel(time=slice(*period)).isel(time=slice(1, None))   # via il primo mese (novembre)
    out = {}
    for season, (freq, month) in SEASONS.items():
        res = ds.resample(time=freq).mean(dim="time", keep_attrs=True)
        out[season] = res.sel(time=res["time.month"] == month)
    return out


def rolling_mean(ds, n):
    """Media mobile centrata su n stagioni, senza le date ai bordi."""
    return ds.rolling(time=n, center=True).mean().dropna("time", how="all")


def output_file(var, season, n=None, out_dir=WORK_DIR):
    """ERA5_{var}_1x1_{stag}.nc (n=None) o ERA5_{var}_1x1_{n}{stag}.nc."""
    return Path(out_dir) / f"ERA5_{var}_1x1_{'' if n is None else n}{season}.nc"


def _variables(path):
    """Variabili di un file .nc gia' presente (None se non c'e')."""
    if not Path(path).exists():
        return None
    with xr.open_dataset(path) as ds:
        return list(ds.data_vars)


def load_monthly(var, era5_root=ERA5_ROOT):
    """Il file mensile di var (ERA5_INPUTS), con la sola variabile attesa."""
    if var not in ERA5_INPUTS:
        raise ValueError(f"variabile {var!r} non in ERA5_INPUTS ({', '.join(ERA5_INPUTS)}): "
                         "aggiungere il suo file mensile e il nome della variabile")
    rel, name = ERA5_INPUTS[var]
    src = Path(era5_root) / rel
    if not src.exists():
        raise FileNotFoundError(f"manca il file mensile {src}")
    with xr.open_dataset(src) as ds:
        if name not in ds.data_vars:
            raise ValueError(f"{src.name} non contiene '{name}' ma {list(ds.data_vars)}: non scrivo niente")
        return ds[[name]].load(), src


def make_seasonal(var, era5_root=ERA5_ROOT, out_dir=WORK_DIR, period=PERIOD, windows=WINDOWS):
    """Scrive i 4 file stagionali e i 4 x len(windows) file di medie mobili
    di var. Ritorna le righe di esito, una per file."""
    ds, src = load_monthly(var, era5_root)
    name = ERA5_INPUTS[var][1]
    lines = [f"{var}: da {src} ({name}, {ds.sizes['time']} mesi), periodo {period[0]} - {period[1]}"]
    for season, seasonal in seasonal_means(ds, period).items():
        for n in (None,) + tuple(windows):
            out = seasonal if n is None else rolling_mean(seasonal, n)
            path = output_file(var, season, n, out_dir)
            before = _variables(path)
            out.to_netcdf(path)
            after = _variables(path)
            if after != [name]:
                raise RuntimeError(f"{path.name}: dopo la scrittura contiene {after}, non ['{name}']")
            t = pd.DatetimeIndex(out["time"].values)
            note = "" if before in (None, [name]) else f"  (sostituito: conteneva {before})"
            lines.append(f"  {path.name}: {t.size} date, {t[0]:%Y-%m-%d} ... {t[-1]:%Y-%m-%d}{note}")
    return lines
