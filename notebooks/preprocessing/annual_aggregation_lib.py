"""Aggregazione annuale dei file mensili delle previsioni decadali, per lead
singolo e per combinazione di lead year.

Portato da decadal_tool/decadal/00-process_2025/01-decadal_data_aggregation
(originale, fuori dal repo), con queste differenze:

1. File in ingresso: si cercano con season_aggregation_lib.monthly_file, che
   trova sia il nome CMOR ({var}_<realm>_EC-Earth3_dcppA-hindcast_s<i>-<m>_gr_<a>11-<a+1>10_1x1.nc)
   sia quello non CMOR ({var}_s<i>-<m>_<a>11-<a+1>10_1x1.nc), piu' SUFFIX
   (es. '_rad' per l'albedo di 00-albedo_calculation). L'originale cercava
   un solo nome (da cambiare a mano per variabile) e saltava in silenzio i
   file mancanti; per le medie su piu' anni usava invece un glob generico,
   che nella cartella alb prendeva insieme i file vecchi (..._1x1.nc, con
   'bb_albedo') e quelli nuovi (..._1x1_rad.nc).
2. Ogni file deve contenere la variabile richiesta e 12 mesi da novembre,
   altrimenti errore; nei file in uscita c'e' solo quella variabile.
3. Le medie su piu' lead year usano solo le inizializzazioni con TUTTI gli
   anni richiesti, scelti per anno (l'originale li prendeva per posizione
   nella lista dei file: se ne mancava uno, la finestra scivolava sugli anni
   dopo).
4. Date: la media annuale non dipende da come sono datati i mesi, ma la data
   assegnata alle medie si'. I file CMOR sono datati a meta' mese e si
   tengono quelle date, cosi' le uscite hanno le stesse date dell'originale.
   I file non CMOR di SENS (es. la neve) sono datati al primo giorno del mese
   dopo (af.fix_monthly_time): i loro mesi vengono riportati indietro e datati
   a meta' mese come i CMOR. Nell'originale le loro medie erano datate ~15
   giorni dopo quelle CMOR: per le medie su 2 e 4 anni, che con le date CMOR
   cadono il 31 ottobre, la data passava a meta' novembre, e chi allinea per
   mese con ERA5 (bias_lib, 05-global_acc) non trovava le date di CTRL e
   dell'osservazione.
5. Esecuzione in processi spawn freschi (multiprocessing.Pool,
   maxtasksperchild=1) come nel resto del repo, invece di ProcessPoolExecutor.
6. Le combinazioni in config.EXCLUDED (es. tas e albedo di a52o s1993
   r3i1p1f1, copia di r4) si saltano anche se i file ci sono: in uscita quel
   membro non ha quelle inizializzazioni.

Per il resto stessi passaggi, stesse medie (semplici sui 12 mesi) e stessi
nomi di file dell'originale, compreso 'Amon' per ogni variabile, cosi' i
notebook che li leggono (bias/04-BIAS, bias/03-global_bias_tas,
skill/05-global_acc, skill/yearly_ACC_calculation, cover_regression/) non
cambiano.
  CONFESS_DATA/<exp>/1x1/yearly_start_dates/<var>/
      <var>_Amon_EC-Earth3_dcppA-hindcast_s<i>-<m>_gr_<a>11-<a+1>10_1x1_ym_rad.nc
      media annuale per inizializzazione i, membro m, anno di previsione a
  WORK_DIR/<exp>/ (RUN_PATH)
      <exp>_<var>_Amon_EC-Earth3_dcppA-hindcast_<m>_gr_1x1_ym_lead<k>_rad.nc
          serie sulle inizializzazioni per lead singolo k
      <exp>_<var>_Amon_EC-Earth3_dcppA-hindcast_s<i>-<m>_lead_<y1>-<y2>_1x1_mym_rad.nc
          media sui lead year y1..y2 per inizializzazione
  POST_DATA/<exp>/1x1/<var>/ (OUT_PATH)
      <exp>_<var>_Amon_EC-Earth3_dcppA-hindcast_<m>_lead_<y1>-<y2>_1x1_mym_rad.nc
      <exp>_<var>_Amon_EC-Earth3_dcppA-hindcast_lead_<y1>-<y2>_1x1_ensemble_rad.nc
          membri uniti lungo 'member', con la coordinata 'member_name'

Data delle medie, come l'originale: media annuale -> data del sesto mese
(aprile); media su piu' anni -> media delle date di tutti i mesi.
"""
import os
import re
import sys

# rende importabili config.py (in notebooks/) e season_aggregation_lib (qui accanto)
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

# HDF5/netCDF4 su NFS + processi: disabilita il file locking (prima di xarray)
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from pathlib import Path

import pandas as pd
import xarray as xr

from config import CONFESS_DATA, is_excluded
import albedo_functions as af
import season_aggregation_lib as sal

N_LEADS = sal.N_LEADS
LEAD_COMBOS = [(y1, y2) for y1 in range(N_LEADS) for y2 in range(y1 + 1, N_LEADS)]


def paths(exp, var):
    """(cartella delle medie annuali per file, RUN_PATH, OUT_PATH), come l'originale."""
    _, run, out = sal.paths(exp, var)
    return Path(CONFESS_DATA) / exp / "1x1" / "yearly_start_dates" / var, run, out


def stem(exp, var):
    """Inizio dei nomi in uscita: 'Amon' per ogni variabile, come l'originale."""
    return f"{exp}_{var}_Amon_EC-Earth3_dcppA-hindcast"


def _mid_month(months):
    """Meta' di ogni mese (PeriodIndex mensile), come le date dei file CMOR:
    1993-11-16 00:00, 1993-12-16 12:00, ..."""
    start = months.to_timestamp()
    end = (months + 1).to_timestamp()
    return start + (end - start) / 2


def read_monthly(path, var):
    """La variabile 'var' di un file mensile nov-ott, con le date su cui fare
    le medie: quelle del file se coerenti col nome (CMOR, a meta' mese, come
    l'originale); se il file e' datato al mese dopo, i mesi giusti datati a
    meta' mese. Ritorna (Dataset, True se le date sono state spostate)."""
    with xr.open_dataset(path) as ds:
        sal._check_variable(ds, var, path)
        ds = ds[[var]].load()      # solo la variabile (senza limiti temporali e di griglia)
    fixed, shifted = af.fix_monthly_time(ds, path, return_shift=True, verbose=False)
    months = pd.DatetimeIndex(fixed["time"].values).to_period("M")
    if len(months) != 12 or months[0].month != 11:
        raise ValueError(f"{Path(path).name}: attesi 12 mesi da novembre, trovati {len(months)} da {months[0]}")
    if shifted:
        ds = ds.assign_coords(time=_mid_month(months))
    return ds, shifted


def annual_mean(ds):
    """Media dei 12 mesi, datata al sesto mese (aprile), come l'originale."""
    return (ds.mean("time", keep_attrs=True).expand_dims("time")
            .assign_coords(time=[ds["time"].values[5]]))


def multi_year_mean(parts):
    """Media di tutti i mesi di piu' anni, datata alla media delle loro date,
    come l'originale."""
    cat = xr.concat(parts, "time")
    return (cat.mean("time", keep_attrs=True).expand_dims("time")
            .assign_coords(time=[cat["time"].mean().values]))


def check_inputs(exp, var, start_years, members, suffix=""):
    """Da eseguire prima: quanti file mensili ci sono per membro e come sono
    datati (su un file d'esempio, che deve contenere 'var' e 12 mesi da
    novembre)."""
    expected = len(start_years) * N_LEADS
    counts, example, excluded = [], None, []
    for m in members:
        n = 0
        for i in start_years:
            if is_excluded(exp, i, m, var):
                excluded.append(f"s{i} {m}")
                continue
            for k in range(N_LEADS):
                f = sal.monthly_file(exp, var, i, m, i + k, suffix)
                if f is not None:
                    n += 1
                    example = example or f
        counts.append(f"{m}:{n}")
    print(f"{exp} {var}: file mensili per membro (attesi {expected}):")
    print("   " + "  ".join(counts))
    if excluded:
        print(f"   esclusi da config.EXCLUDED ({N_LEADS} anni ciascuno): {', '.join(excluded)}")
    if example is None:
        raise ValueError(f"nessun file mensile di {var} in {sal.paths(exp, var)[0]} con SUFFIX={suffix!r}: "
                         "controllare exp, var e SUFFIX")
    ds, shifted = read_monthly(example, var)     # si ferma qui se il file non e' quello atteso
    t = ds["time"].values
    print(f"   esempio {example.name}: {'datato al mese dopo, mesi riportati indietro e datati a meta mese' if shifted else 'date gia giuste, si tengono'}"
          f" ({str(t[0])[:10]} ... {str(t[-1])[:10]})")
    print(f"   uscite: {paths(exp, var)[0]}, {paths(exp, var)[1]}, {paths(exp, var)[2]}")


def run_member(args):
    """Tutti i passaggi che dipendono da un solo membro: medie annuali per
    inizializzazione e anno, serie per lead singolo, medie sui lead year e
    serie per membro. Ritorna una stringa di esito (processi spawn)."""
    exp, var, member, start_years, *rest = args
    suffix = rest[0] if rest else ""
    ydir, run, out = paths(exp, var)
    for d in (ydir, run, out):
        d.mkdir(parents=True, exist_ok=True)
    s = stem(exp, var)
    try:
        per_year, per_combo = {}, {c: [] for c in LEAD_COMBOS}
        missing, excluded, n_files, n_shift = [], [], 0, 0
        for i in start_years:
            if is_excluded(exp, i, member, var):
                excluded.append(f"s{i}")
                continue
            monthly = {}
            for k in range(N_LEADS):
                a = i + k
                f = sal.monthly_file(exp, var, i, member, a, suffix)
                if f is None:
                    missing.append(f"s{i}/{a}")
                    continue
                ds, shifted = read_monthly(f, var)
                n_files += 1
                n_shift += shifted
                monthly[k] = ds
                ym = annual_mean(ds)
                ym.to_netcdf(ydir / f"{var}_Amon_EC-Earth3_dcppA-hindcast_s{i}-{member}_gr_{a}11-{a + 1}10_1x1_ym_rad.nc")
                per_year[(i, k)] = ym
            for y1, y2 in LEAD_COMBOS:
                if all(k in monthly for k in range(y1, y2 + 1)):   # solo inizializzazioni con tutti gli anni
                    mean = multi_year_mean([monthly[k] for k in range(y1, y2 + 1)])
                    mean.to_netcdf(run / f"{s}_s{i}-{member}_lead_{y1}-{y2}_1x1_mym_rad.nc")
                    per_combo[(y1, y2)].append(mean)

        for k in range(N_LEADS):
            parts = [per_year[(i, k)] for i in start_years if (i, k) in per_year]
            if parts:
                xr.concat(parts, "time").to_netcdf(run / f"{s}_{member}_gr_1x1_ym_lead{k}_rad.nc")
        for (y1, y2), series in per_combo.items():
            if series:
                xr.concat(series, "time").to_netcdf(out / f"{s}_{member}_lead_{y1}-{y2}_1x1_mym_rad.nc")

        msg = f"{member} ok: {n_files} file mensili, "
        msg += f"date di {n_shift} riportate indietro di un mese" if n_shift else "date gia' giuste"
        if missing:
            msg += f"; mancano {len(missing)} anni ({', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''})"
        if excluded:
            msg += f"; escluse da config.EXCLUDED: {', '.join(excluded)}"
        return msg
    except Exception as e:
        return f"{member} ERRORE: {type(e).__name__}: {e}"


def run_ensemble(args):
    """Per una combinazione di lead year: unisce le serie dei membri lungo
    'member', con i nomi dei membri nella coordinata 'member_name', come
    l'originale. Ritorna una stringa di esito."""
    exp, var, y1, y2 = args
    _, _, out = paths(exp, var)
    s = stem(exp, var)
    try:
        files = sorted(out.glob(f"{s}_r*_lead_{y1}-{y2}_1x1_mym_rad.nc"))
        if not files:
            return f"{y1}-{y2}: nessun file per membro"
        parts, names = [], []
        for f in files:
            with xr.open_dataset(f) as ds:
                parts.append(ds.load())
            names.append(re.search(r"_(r\d+i\d+p\d+f\d+)_lead_", f.name).group(1))
        ens = xr.concat(parts, "member").assign_coords(member_name=("member", names))
        ens.to_netcdf(out / f"{s}_lead_{y1}-{y2}_1x1_ensemble_rad.nc")
        return f"{y1}-{y2} ok: {len(files)} membri"
    except Exception as e:
        return f"{y1}-{y2} ERRORE: {type(e).__name__}: {e}"
