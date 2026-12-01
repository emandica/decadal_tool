"""Albedo superficiale mensile del modello: alb = 1 - rss / rsds, per ogni
inizializzazione, membro e anno di previsione, poi regrid a 1x1.

Portato da decadal_tool/decadal/00-process_2025/00-albedo_calculation
(originale, fuori dal repo) piu' il comando cdo di regrid che stava a parte,
con queste correzioni:

1. Unita' di rss. Nei file CMOR di rss (Emon, 'Net Shortwave Surface
   Radiation') l'attributo dice 'W m-2', ma i valori sono J m-2 accumulati su
   6 ORE (verificato sul cluster il 2026-11-30: nel box Siberia rss/rsds vale
   18400-18700 a luglio-agosto, cioe' (1 - 0.14) * 21600). L'originale
   divideva per 86400 (un giorno): il flusso netto risultava 4 volte troppo
   piccolo e l'albedo calcolato valeva 0.75 + albedo_vero / 4. Qui si divide
   per RSS_SECONDS (default 21600) e un controllo di plausibilita' ferma il
   calcolo se il fattore non torna (vedi check_albedo).
2. Dove rsds e' quasi zero (notte polare) l'albedo e' NaN invece di -inf.
3. Esecuzione in processi spawn freschi (un membro per processo).
4. Le combinazioni con 'alb' in config.EXCLUDED (a52o s1993 r3i1p1f1: rsds
   e' la copia di quello di r4) non si calcolano. I loro file vecchi restano
   nella cartella, ma le aggregazioni li saltano.

File in uscita, stessi nomi dell'originale:
  CONFESS_DATA/<exp>/original_resolution/alb/alb_s<i>_<m>_<a>11-<a+1>10_rad.nc
  CONFESS_DATA/<exp>/1x1/monthly_start_dates/alb/alb_s<i>-<m>_<a>11-<a+1>10_1x1_rad.nc
(il secondo con `cdo remapbil,r360x180`, come prima). Poi vanno rifatte le
aggregazioni: stagionale con preprocessing/03-decadal_season_aggregation
(SUFFIX = '_rad') e annuale.
"""
import os
import shutil
import subprocess
import sys

# rende config.py (in notebooks/) importabile anche da questa sottocartella
_cfg = os.path.dirname(os.path.abspath(__file__))
while _cfg != os.path.dirname(_cfg):
    if os.path.exists(os.path.join(_cfg, "config.py")):
        if _cfg not in sys.path:
            sys.path.insert(0, _cfg)
        break
    _cfg = os.path.dirname(_cfg)

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from pathlib import Path

import numpy as np
import xarray as xr

from config import CONFESS_DATA, is_excluded

N_LEADS = 5
SUNLIT = 50.0                  # W m-2: punti "illuminati" usati nel controllo di plausibilita'
PLAUSIBLE_MEDIAN = (0.03, 0.40)  # mediana dell'albedo sui punti illuminati (oceano e terre senza neve dominano)


def source_pair(exp, start, member, year, templates):
    """(rsds, rss) del primo schema di percorsi in cui esistono entrambi, o None.
    templates: lista di coppie di stringhe con {exp} {start} {member} {year} {year1}."""
    keys = dict(exp=exp, start=start, member=member, year=year, year1=year + 1)
    for t_rsds, t_rss in templates:
        p = Path(t_rsds.format(**keys)), Path(t_rss.format(**keys))
        if p[0].exists() and p[1].exists():
            return p
    return None


def out_paths(exp, start, member, year):
    """(file a risoluzione originale, file 1x1), nomi dell'originale."""
    base = Path(CONFESS_DATA) / exp
    orig = base / "original_resolution" / "alb" / f"alb_s{start}_{member}_{year}11-{year + 1}10_rad.nc"
    reg = base / "1x1" / "monthly_start_dates" / "alb" / f"alb_s{start}-{member}_{year}11-{year + 1}10_1x1_rad.nc"
    return orig, reg


def compute_albedo(rsds_path, rss_path, rss_seconds, rsds_min):
    """alb = 1 - (rss / rss_seconds) / rsds, NaN dove rsds < rsds_min.
    rss_seconds = durata dell'accumulo di rss in secondi (1 se rss e' gia' in W m-2)."""
    with xr.open_dataset(rsds_path) as a, xr.open_dataset(rss_path) as b:
        rsds, rss = a["rsds"].load(), b["rss"].load()
    rsds, rss = xr.align(rsds, rss, join="exact")   # stessi tempi e griglia, altrimenti errore
    alb = 1 - (rss / rss_seconds) / rsds
    alb = alb.where(rsds >= rsds_min)
    alb.name = "alb"
    alb.attrs = {"long_name": "surface albedo", "units": "1",
                 "comment": f"1 - (rss / {rss_seconds}) / rsds; NaN dove rsds < {rsds_min} W m-2. "
                            f"rss dei file CMOR e' accumulato su {rss_seconds} s nonostante l'attributo 'W m-2'"}
    return alb.astype("float32"), rsds, rss


def check_albedo(alb, rsds, rss, name):
    """Ferma il calcolo se l'albedo non e' plausibile: mediana sui punti
    illuminati fuori da PLAUSIBLE_MEDIAN o piu' dell'1% dei valori fuori da
    [-0.05, 1.05]. Con il fattore sbagliato di 4 (divisione per 86400) la
    mediana sarebbe ~0.77; con rss gia' in W m-2 diviso per 21600 sarebbe ~1."""
    sun = rsds >= SUNLIT
    vals = alb.where(sun).values
    vals = vals[np.isfinite(vals)]
    med = float(np.median(vals))
    bad = float(np.mean((vals < -0.05) | (vals > 1.05)))
    if not (PLAUSIBLE_MEDIAN[0] <= med <= PLAUSIBLE_MEDIAN[1]) or bad > 0.01:
        ratio = float(np.nanmedian((rss / rsds).where(sun).values))
        raise ValueError(f"{name}: albedo non plausibile (mediana sui punti illuminati {med:.3f}, "
                         f"{100 * bad:.1f}% fuori da [-0.05, 1.05]); mediana di rss/rsds = {ratio:.4g}: "
                         "se la mediana e' lontana da ~0.06-0.15 controllare RSS_SECONDS (1 se rss e' in W m-2, "
                         "21600 se accumulato su 6 ore); se e' plausibile ma molti valori sono fuori, rsds e rss "
                         "potrebbero non venire dalla stessa simulazione (vedi config.EXCLUDED)")
    return med


def regrid_1x1(src, dst, cdo="cdo"):
    """Regrid bilineare a 1x1 con cdo, come prima (`cdo remapbil,r360x180`)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run([cdo, "-O", "remapbil,r360x180", str(src), str(dst)], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"cdo remapbil fallito per {src.name}: {res.stderr.strip()[-500:]}")


def write_albedo(alb, orig, reg, cdo):
    """Salva a risoluzione originale (con le unita' di lat/lon che servono a
    cdo, come faceva ncatted) e regridda a 1x1."""
    orig.parent.mkdir(parents=True, exist_ok=True)
    ds = alb.to_dataset()
    ds["lat"].attrs.update(units="degrees_north", standard_name="latitude")
    ds["lon"].attrs.update(units="degrees_east", standard_name="longitude")
    ds.to_netcdf(orig)
    regrid_1x1(orig, reg, cdo)


def check_inputs(exp, start_years, members, templates, rss_seconds, rsds_min, cdo="cdo"):
    """Da eseguire prima: quanti file rsds/rss si trovano per membro, se cdo
    c'e', e l'albedo di un file d'esempio col fattore scelto (si ferma se non
    e' plausibile)."""
    expected = len(start_years) * N_LEADS
    counts, example, excluded = [], None, []
    for m in members:
        n = 0
        for i in start_years:
            if is_excluded(exp, i, m, "alb"):
                excluded.append(f"s{i} {m}")
                continue
            for k in range(N_LEADS):
                pair = source_pair(exp, i, m, i + k, templates)
                if pair:
                    n += 1
                    example = example or pair
        counts.append(f"{m}:{n}")
    print(f"{exp}: coppie rsds/rss per membro (attese {expected}):")
    print("   " + "  ".join(counts))
    if excluded:
        print(f"   esclusi da config.EXCLUDED ({N_LEADS} anni ciascuno, non calcolati): {', '.join(excluded)}")
    print(f"   cdo: {shutil.which(cdo) or 'NON TROVATO'}")
    if example is None:
        print("   nessuna coppia trovata: controllare gli schemi dei percorsi")
        return
    alb, rsds, rss = compute_albedo(*example, rss_seconds, rsds_min)
    med = check_albedo(alb, rsds, rss, example[1].name)
    print(f"   esempio {example[0].parent}: rss in {rss.attrs.get('units')!r} secondo l'attributo, "
          f"mediana rss/rsds = {float(np.nanmedian((rss / rsds).where(rsds >= SUNLIT).values)):.4g}; "
          f"con RSS_SECONDS = {rss_seconds}: albedo mediano sui punti illuminati {med:.3f} (plausibile)")


def run_member(args):
    """Albedo di tutti gli anni di un membro. Ritorna una stringa di esito
    (processi spawn); al primo file non plausibile si ferma senza scriverlo."""
    exp, member, start_years, templates, rss_seconds, rsds_min, cdo = args
    done, missing, excluded = 0, [], []
    try:
        for i in start_years:
            if is_excluded(exp, i, member, "alb"):
                excluded.append(f"s{i}")
                continue
            for k in range(N_LEADS):
                a = i + k
                pair = source_pair(exp, i, member, a, templates)
                if pair is None:
                    missing.append(f"s{i}/{a}")
                    continue
                alb, rsds, rss = compute_albedo(*pair, rss_seconds, rsds_min)
                check_albedo(alb, rsds, rss, pair[1].name)
                write_albedo(alb, *out_paths(exp, i, member, a), cdo)
                done += 1
        msg = f"{member} ok: {done} file"
        if missing:
            msg += f"; mancano {len(missing)} anni ({', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''})"
        if excluded:
            msg += f"; escluse da config.EXCLUDED: {', '.join(excluded)}"
        return msg
    except Exception as e:
        return f"{member} ERRORE dopo {done} file: {type(e).__name__}: {e}"
