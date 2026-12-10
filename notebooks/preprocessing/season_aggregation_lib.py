"""Aggregazione stagionale (DJF, MAM, JJA, SON) dei file mensili delle
previsioni decadali, per lead singolo e per combinazione di lead year.

Portato da decadal_tool/decadal/00-process_2025/03-decadal_season_aggregation
(originale, fuori dal repo), con queste differenze:

1. Date: ogni file mensile viene aperto con af.fix_monthly_time. I file non
   CMOR di SENS (es. snd_s1999-r1i1p1f1_199911-200010_1x1.nc, medie mensili
   degli output IFS) sono datati al primo giorno del mese DOPO; l'originale
   raggruppava i mesi per data, quindi per quei file le stagioni erano
   sfasate di un mese (il "JJA" della neve di SENS era mag-lug e il "DJF"
   solo dic-gen). I file CMOR, datati a meta' mese, restano invariati.
2. Le medie su piu' lead year usano solo le inizializzazioni con TUTTI gli
   anni richiesti (l'originale prendeva i file disponibili per posizione: se
   ne mancava uno, la finestra scivolava sugli anni dopo).
3. Esecuzione in processi spawn freschi (multiprocessing.Pool,
   maxtasksperchild=1) come nel resto del repo, invece di ProcessPoolExecutor.
4. Ogni file mensile deve contenere la variabile richiesta (var), altrimenti
   errore; nei file in uscita c'e' solo quella variabile. L'originale
   stagionalizzava qualunque contenuto: nella cartella alb del cluster ci
   sono file con 'bb_albedo' e valori non fisici per l'albedo del modello.
5. Le combinazioni in config.EXCLUDED (es. tas e albedo di a52o s1993
   r3i1p1f1, copia di r4) si saltano anche se i file ci sono: in uscita quel
   membro non ha quelle inizializzazioni.
6. SON = settembre-novembre: settembre e ottobre dal file del lead year,
   novembre dal primo mese del file del lead year dopo (stessa
   inizializzazione e membro). L'originale aveva SON = settembre-ottobre,
   mentre ERA5 (ERA5_{var}_1x1_SON.nc) e' settembre-novembre: dal 1999 al
   2018 la SON del modello risultava piu' calda di 0.53 K globale, 1.56 K
   sulla terra e 0.06 K sul mare (verificato sul cluster il 2026-12-10).
   Il lead 4 non ha SON (non c'e' un lead year dopo), e nemmeno un lead year
   il cui file dopo manca; quindi niente serie SON del lead 4 ne'
   combinazioni SON che arrivano al lead 4. I file con quei nomi rimasti da
   prima (SON di due mesi) vengono spostati in OBSOLETE_DIR, una
   sottocartella che i glob di chi legge non vedono.
7. seasons (argomento facoltativo di run_member): si possono rifare solo
   alcune stagioni (es. solo SON); i file delle altre non si toccano.

Per il resto stessi passaggi e stessi nomi di file dell'originale, cosi' i
notebook che li leggono (seasons/, cover_mechanism/) non cambiano. In
RUN_PATH = WORK_DIR/<exp>:
  <exp>_<var>_<realm>_EC-Earth3_dcppA-hindcast_s<i>-<m>_gr_<a>11-<a+1>10_1x1_<stag>_rad.nc
      media stagionale per inizializzazione i, membro m, anno di previsione a
  <exp>_<var>_<realm>_EC-Earth3_dcppA-hindcast_<m>_gr_1x1_lead<k>_rad_<stag>.nc
      serie sulle inizializzazioni per lead singolo k
  <exp>_<var>_<realm>_EC-Earth3_dcppA-hindcast_s<i>-<m>_lead_<y1>-<y2>_1x1_m<stag>_rad.nc
      media sui lead year y1..y2 per inizializzazione
In OUT_PATH = POST_DATA/<exp>/1x1/<var>:
  <exp>_<var>_<realm>_EC-Earth3_dcppA-hindcast_<m>_lead_<y1>-<y2>_1x1_m<stag>_rad.nc
  <exp>_<var>_<realm>_EC-Earth3_dcppA-hindcast_lead_<y1>-<y2>_1x1_ensemble_m<stag>_rad.nc

Stagioni: ogni file mensile copre nov(a) - ott(a+1); il suo novembre (che
appartiene alla SON dell'anno prima) si scarta, poi DJF = dic-feb, MAM, JJA e
SON = set-nov con novembre(a+1) preso dal file dopo (punto 6). Etichetta =
primo giorno della stagione (resample trimestrale 'QS-DEC'), uguale a quella
dell'originale.
"""
import os
import re
import sys

# rende config.py (in notebooks/) importabile anche da questa sottocartella
_cfg = os.path.dirname(os.path.abspath(__file__))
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

from config import CONFESS_DATA, POST_DATA, WORK_DIR, is_excluded
import albedo_functions as af

SEASONS = ["DJF", "MAM", "JJA", "SON"]
SEASON_OF_START_MONTH = {12: "DJF", 3: "MAM", 6: "JJA", 9: "SON"}
MONTHS_PER_SEASON = {"DJF": 3, "MAM": 3, "JJA": 3, "SON": 3}   # SON con il novembre del file dopo
N_LEADS = 5
OBSOLETE_DIR = "obsoleti_SON_2mesi"   # sottocartella per i file che non vanno piu' prodotti (punto 6)
TIME_ENCODING = {"time": {"units": "days since 1994-06-01T12:00:00", "dtype": "float64"}}  # come l'originale


def paths(exp, var):
    """(cartella dei file mensili, RUN_PATH, OUT_PATH), come l'originale."""
    return (Path(CONFESS_DATA) / exp / "1x1" / "monthly_start_dates" / var,
            Path(WORK_DIR) / exp,
            Path(POST_DATA) / exp / "1x1" / var)


def stem(exp, var, realm):
    return f"{exp}_{var}_{realm}_EC-Earth3_dcppA-hindcast"


def monthly_file(exp, var, start, member, year, suffix=""):
    """File mensile dell'anno di previsione nov(year) - ott(year+1). Trova sia
    il nome CMOR ({var}_<realm>_EC-Earth3_dcppA-hindcast_s<i>-<m>_gr_<a>11-<a+1>10_1x1.nc)
    sia quello non CMOR ({var}_s<i>-<m>_<a>11-<a+1>10_1x1.nc, es. la neve di
    SENS). suffix: parte finale prima di '.nc' (es. '_rad' per l'albedo di
    00-albedo_calculation, ..._1x1_rad.nc; nella stessa cartella ci sono file
    vecchi ..._1x1.nc con un altro albedo). None se manca, errore se i
    candidati sono piu' di uno."""
    data, _, _ = paths(exp, var)
    found = sorted(data.glob(f"{var}_*s{start}-{member}_*{year}11-{year + 1}10_1x1{suffix}.nc"))
    if len(found) > 1:
        raise ValueError(f"piu' file per s{start} {member} {year}: {[f.name for f in found]}")
    return found[0] if found else None


def _check_variable(ds, var, path):
    """Il file deve contenere la variabile 'var'. Errore altrimenti: nella
    cartella monthly_start_dates/alb del cluster ci sono file con la
    variabile 'bb_albedo' (nome di GLASS) e un andamento non fisico per
    l'albedo del modello (2026-11-23); senza questo controllo verrebbero
    stagionalizzati e sovrascriverebbero i file buoni."""
    if var not in ds.data_vars:
        raise ValueError(f"{Path(path).name}: manca la variabile '{var}' "
                         f"(il file contiene {list(ds.data_vars)}): non e' il file atteso, fermarsi e controllare")


def load_months(path, var):
    """I 12 mesi nov-ott della variabile 'var' di un file mensile, con le date
    sistemate da af.fix_monthly_time: (Dataset, True se le date sono state
    spostate)."""
    with xr.open_dataset(path) as ds:
        _check_variable(ds, var, path)
        ds = ds[[var]].load()      # solo la variabile (senza limiti temporali e di griglia)
    ds, shifted = af.fix_monthly_time(ds, path, return_shift=True, verbose=False)
    months = ds["time"].dt.month.values
    if ds.sizes["time"] != 12 or months[0] != 11:
        raise ValueError(f"{Path(path).name}: attesi 12 mesi da novembre, trovati {ds.sizes['time']} "
                         f"da {str(ds['time'].values[0])[:7]}")
    return ds, shifted


def seasonal_means(ds, next_ds=None, name="", next_name=""):
    """Medie stagionali di un lead year (ds: i 12 mesi nov-ott di load_months).
    SON = set-ott di ds + novembre di next_ds (i mesi del lead year dopo, stessa
    inizializzazione e membro); senza next_ds niente SON. name, next_name: nomi
    dei file, per i messaggi d'errore. Ritorna dict stagione -> Dataset con un
    solo tempo (il primo giorno della stagione)."""
    ds = ds.isel(time=slice(1, None))     # via novembre: appartiene alla SON dell'anno prima
    if next_ds is not None:
        nov = next_ds.isel(time=[0])
        expected = (pd.Timestamp(ds["time"].values[-1]) + pd.DateOffset(months=1)).to_period("M")
        found = pd.Timestamp(nov["time"].values[0]).to_period("M")
        if found != expected:
            raise ValueError(f"{next_name}: il primo mese e' {found}, atteso {expected} "
                             f"(il novembre che completa la SON di {name})")
        ds = xr.concat([ds, nov], "time", join="exact")   # errore se le griglie dei due file differiscono
    means = ds.resample(time="QS-DEC").mean("time", keep_attrs=True)
    counts = ds["time"].resample(time="QS-DEC").count()
    out = {}
    for t, n in zip(means["time"].values, counts.values):
        season = SEASON_OF_START_MONTH[pd.Timestamp(t).month]
        if season == "SON" and next_ds is None:
            continue                       # solo settembre-ottobre: niente SON
        if n != MONTHS_PER_SEASON[season]:
            raise ValueError(f"{name}: {season} con {n} mesi invece di {MONTHS_PER_SEASON[season]}")
        out[season] = means.sel(time=[t])
    return out


def _retire(path):
    """Sposta in OBSOLETE_DIR (sottocartella accanto) un file che con le regole
    attuali non va piu' prodotto, es. la SON di due mesi del lead 4, cosi' chi
    legge i file con un glob non lo trova. Ritorna 1 se l'ha spostato."""
    path = Path(path)
    if not path.exists():
        return 0
    dest = path.parent / OBSOLETE_DIR
    dest.mkdir(exist_ok=True)
    path.replace(dest / path.name)
    return 1


def existing_realms(exp, var):
    """Realm nei nomi dei file stagionali per lead singolo gia' presenti in
    RUN_PATH (per sovrascriverli invece di creare doppioni)."""
    _, run, _ = paths(exp, var)
    pat = re.compile(rf"^{exp}_{var}_(\w+?)_EC-Earth3_dcppA-hindcast_r\d+i\d+p\d+f\d+_gr_1x1_lead\d_rad_"
                     rf"(DJF|MAM|JJA|SON)\.nc$")
    return sorted({m.group(1) for f in run.glob(f"{exp}_{var}_*_lead*_rad_*.nc") if (m := pat.match(f.name))})


def check_inputs(exp, var, start_years, members, suffix=""):
    """Da eseguire prima: quanti file mensili ci sono per membro, se le date
    di un file d'esempio vanno corrette, e il realm dei file gia' prodotti."""
    expected = len(start_years) * N_LEADS
    counts, example, excluded = [], None, []
    for m in members:
        n = 0
        for i in start_years:
            if is_excluded(exp, i, m, var):
                excluded.append(f"s{i} {m}")
                continue
            for k in range(N_LEADS):
                f = monthly_file(exp, var, i, m, i + k, suffix)
                if f is not None:
                    n += 1
                    example = example or f
        counts.append(f"{m}:{n}")
    print(f"{exp} {var}: file mensili per membro (attesi {expected}):")
    print("   " + "  ".join(counts))
    if excluded:
        print(f"   esclusi da config.EXCLUDED ({N_LEADS} anni ciascuno): {', '.join(excluded)}")
    if example is not None:
        with xr.open_dataset(example) as ds:
            _check_variable(ds, var, example)   # si ferma qui, prima di calcolare
            t = ds["time"].values
        _, shifted = af.fix_monthly_time(xr.Dataset(coords={"time": t}), example, return_shift=True, verbose=False)
        print(f"   esempio {example.name}: date {str(t[0])[:10]} ... {str(t[-1])[:10]} -> "
              f"{'datate al mese dopo, verranno riportate indietro di un mese' if shifted else 'gia giuste'}")
    realms = existing_realms(exp, var)
    print(f"   file stagionali gia' presenti in {paths(exp, var)[1]}: realm {realms or 'nessuno'}")
    return realms


def run_member(args):
    """Tutti i passaggi che dipendono da un solo membro: medie stagionali per
    inizializzazione e anno, serie per lead singolo, medie sui lead year e
    serie per membro. args = (exp, var, realm, member, start_years[, suffix[,
    seasons]]): seasons = stagioni da rifare (di base tutte). Ritorna una
    stringa di esito (processi spawn)."""
    exp, var, realm, member, start_years, *rest = args
    suffix = rest[0] if rest else ""
    seasons = list(rest[1]) if len(rest) > 1 else list(SEASONS)
    _, run, out = paths(exp, var)
    run.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    s = stem(exp, var, realm)
    try:
        per_year, missing, n_files, n_shift, n_retired = {}, [], 0, 0, 0
        starts = [i for i in start_years if not is_excluded(exp, i, member, var)]
        excluded = [f"s{i}" for i in start_years if i not in starts]
        for i in starts:
            months, names = {}, {}            # lead year k -> i suoi 12 mesi e il nome del file
            for k in range(N_LEADS):
                f = monthly_file(exp, var, i, member, i + k, suffix)
                if f is None:
                    missing.append(f"s{i}/{i + k}")
                    continue
                months[k], shifted = load_months(f, var)
                names[k] = f.name
                n_files += 1
                n_shift += shifted
            for k in range(N_LEADS):
                a = i + k
                if k in months:               # il novembre della SON sta nel lead year dopo
                    means = seasonal_means(months[k], months.get(k + 1), names[k], names.get(k + 1, ""))
                    for season, ds in means.items():
                        if season in seasons:
                            ds.to_netcdf(run / f"{s}_s{i}-{member}_gr_{a}11-{a + 1}10_1x1_{season}_rad.nc")
                            per_year[(i, k, season)] = ds
                for season in seasons:        # es. SON del lead 4: il file di prima non vale piu'
                    if (i, k, season) not in per_year:
                        n_retired += _retire(run / f"{s}_s{i}-{member}_gr_{a}11-{a + 1}10_1x1_{season}_rad.nc")

        for season in seasons:
            for k in range(N_LEADS):
                parts = [per_year[(i, k, season)] for i in starts if (i, k, season) in per_year]
                target = run / f"{s}_{member}_gr_1x1_lead{k}_rad_{season}.nc"
                if parts:
                    xr.concat(parts, "time").to_netcdf(target)
                else:
                    n_retired += _retire(target)

            for y1 in range(N_LEADS):
                for y2 in range(y1 + 1, N_LEADS):
                    series = []
                    for i in starts:
                        parts = [per_year.get((i, k, season)) for k in range(y1, y2 + 1)]
                        target = run / f"{s}_s{i}-{member}_lead_{y1}-{y2}_1x1_m{season}_rad.nc"
                        if any(p is None for p in parts):
                            n_retired += _retire(target)
                            continue          # solo inizializzazioni con tutti gli anni y1..y2
                        cat = xr.concat(parts, "time")
                        mean = (cat.mean("time", keep_attrs=True).expand_dims("time")
                                .assign_coords(time=[cat["time"].mean().values]))
                        mean.to_netcdf(target)
                        series.append(mean)
                    target = out / f"{s}_{member}_lead_{y1}-{y2}_1x1_m{season}_rad.nc"
                    if series:
                        xr.concat(series, "time").to_netcdf(target, encoding=TIME_ENCODING)
                    else:
                        n_retired += _retire(target)

        msg = f"{member} ok ({' '.join(seasons)}): {n_files} file mensili, "
        msg += f"date di {n_shift} riportate indietro di un mese" if n_shift else "date gia' giuste"
        if missing:
            msg += f"; mancano {len(missing)} anni ({', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''})"
        if excluded:
            msg += f"; escluse da config.EXCLUDED: {', '.join(excluded)}"
        if n_retired:
            msg += f"; {n_retired} file di prima spostati in {OBSOLETE_DIR}/"
        return msg
    except Exception as e:
        return f"{member} ERRORE: {type(e).__name__}: {e}"


def run_ensemble(args):
    """Per una stagione: unisce i membri di ogni combinazione di lead year
    (file ..._ensemble_m<stag>_rad.nc). Ritorna una stringa di esito."""
    exp, var, realm, season = args
    _, _, out = paths(exp, var)
    s = stem(exp, var, realm)
    try:
        done, n_retired = [], 0
        for y1 in range(N_LEADS):
            for y2 in range(y1 + 1, N_LEADS):
                files = sorted(out.glob(f"{s}_r*_lead_{y1}-{y2}_1x1_m{season}_rad.nc"))
                if not files:     # es. SON fino al lead 4: l'ensemble di prima non vale piu'
                    n_retired += _retire(out / f"{s}_lead_{y1}-{y2}_1x1_ensemble_m{season}_rad.nc")
                    continue
                parts = []
                for f in files:
                    with xr.open_dataset(f) as ds:
                        parts.append(ds.load())
                xr.concat(parts, "member").to_netcdf(out / f"{s}_lead_{y1}-{y2}_1x1_ensemble_m{season}_rad.nc")
                done.append(f"{y1}-{y2}({len(files)})")
        msg = f"{season} ok: {' '.join(done) if done else 'nessun file per membro'}"
        if n_retired:
            msg += f"; {n_retired} ensemble di prima spostati in {OBSOLETE_DIR}/"
        return msg
    except Exception as e:
        return f"{season} ERRORE: {type(e).__name__}: {e}"
