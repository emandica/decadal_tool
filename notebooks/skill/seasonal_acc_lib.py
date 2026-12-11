"""ACC stagionale (anomaly correlation con le osservazioni) di CTRL e SENS per
variabile, stagione e combinazione di lead year, con i quantili della
differenza SENS - CTRL dal bootstrap: il calcolo di seasonal_ACC_calculation.

Sta qui perche' il notebook lo esegue per piu' casi in processi spawn freschi
(multiprocessing.Pool con maxtasksperchild=1), che non vedono le funzioni
definite nel notebook.

Ingressi:
  modello  : {POST_DATA}/{exp}/1x1/{var}/{exp}_{var}_{realm}_EC-Earth3_dcppA-hindcast_lead_{lead}_1x1_ensemble_m{stag}_rad.nc
             (realm Amon per tas e albedo, LImon per la neve: cercato, ne deve esistere uno solo)
  osservato: {WORK_DIR}/GLASS_1x1_{n}{stag}.nc (alb), ERA5_tas_1x1_{n}{stag}.nc (tas),
             ERA5_snd_1x1_{n}{stag}.nc (snd), con n = numero di anni della combinazione
Uscite in WORK_DIR (le leggono ACC_plot / acc_plot_lib e cover_regression):
  tas : {exp}_tas_ACC_{r|p}_{lead}_{stag}_1999_oce.nc,  {sens}-{ctrl}_tas_bootstrap_{lead}_{stag}_1999_oce.nc
  alb : {exp}_albedo_ACC_{r|p}_{lead}_{stag}.nc,        {sens}-{ctrl}_albedo_bootstrap_{lead}_{stag}.nc
  snd : {exp}_snd_ACC_{r|p}_{lead}_{stag}.nc,           {sens}-{ctrl}_snd_bootstrap_{lead}_{stag}.nc
I file r e p contengono la variabile var (tas, alb, snd); il file bootstrap i
quantili della nulla della differenza (8, da 0.005 a 0.995), nello stesso
formato con entrambi i metodi di bootstrap.

Senza trend (detrends con True, parametro DETREND del notebook): alle anomalie
di CTRL, SENS e osservazione si toglie la retta nel tempo (af.detrend_dim)
prima di ACC, p-value e bootstrap, come l'ACC di media d'area
(skill/05-global_acc). Stessi nomi con '_detr' dopo 'ACC' e 'bootstrap', es.
{exp}_tas_ACC_detr_r_{lead}_{stag}_1999_oce.nc,
{sens}-{ctrl}_tas_bootstrap_detr_{lead}_{stag}_1999_oce.nc.

Periodo: dalla settima data del modello (inizializzazione 1999: le
inizializzazioni partono dal 1993) all'ultima, sugli anni comuni a CTRL, SENS e
osservazione. Le date del modello sono portate sulla convenzione dei file
osservati con af.season_window_time prima dell'abbinamento.

Griglia: longitudini in 0-360; quelle centrate a mezzo grado (la neve di CTRL,
-179.5..179.5) sono interpolate sui gradi interi (_fix_lon, lo dice il
messaggio del caso). CTRL, SENS e osservazione devono avere gli stessi punti,
altrimenti errore con le tre griglie (_check_grid).
"""
import os
import re
import sys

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

from config import POST_DATA, WORK_DIR
import albedo_functions as af

SEASONS = ["DJF", "MAM", "JJA", "SON"]
LEADS = [f"{y1}-{y2}" for y1 in range(5) for y2 in range(y1 + 1, 5)]
FIRST = 6   # indice della prima data usata: settima inizializzazione = 1999
# file osservato e nome della sua variabile
OBS = {"tas": ("ERA5_tas_1x1_{n}{stag}.nc", "2t"),
       "alb": ("GLASS_1x1_{n}{stag}.nc", "bb_albedo"),
       "snd": ("ERA5_snd_1x1_{n}{stag}.nc", "snd")}
# nome della variabile nei file di uscita e suffisso
OUT_TAG = {"tas": ("tas", "_1999_oce"), "alb": ("albedo", ""), "snd": ("snd", "")}
# albedo: punti tenuti dove la deviazione standard interannuale e' almeno questa,
# la stessa soglia per osservazione, CTRL e SENS (prima SENS aveva 0.005, che
# lasciava a SENS quasi solo le zone con neve)
ALB_STD_MIN = 0.001


def output_files(obs_path, exp_ctrl, exp_sens, var, lead, season, detrend=False):
    """I cinque file di uscita di un caso (gli stessi che cerca acc_plot_lib);
    detrend=True: quelli dell'ACC senza trend ('_detr' dopo 'ACC' e 'bootstrap')."""
    name, suff = OUT_TAG[var]
    tail = f"{lead}_{season}{suff}"
    d = "_detr" if detrend else ""
    p = Path(obs_path)
    return {"r_ctrl": p / f"{exp_ctrl}_{name}_ACC{d}_r_{tail}.nc",
            "p_ctrl": p / f"{exp_ctrl}_{name}_ACC{d}_p_{tail}.nc",
            "r_sens": p / f"{exp_sens}_{name}_ACC{d}_r_{tail}.nc",
            "p_sens": p / f"{exp_sens}_{name}_ACC{d}_p_{tail}.nc",
            "boot": p / f"{exp_sens}-{exp_ctrl}_{name}_bootstrap{d}_{tail}.nc"}


def _fix_lon(da):
    """Longitudini in 0-360 crescenti (alcuni file di neve sono in -180/180).

    Se sono tutte centrate a mezzo grado (la neve di CTRL: -179.5..179.5,
    contro 0..359 di SENS e di ERA5) il campo e' interpolato sui gradi interi
    con la media dei due punti vicini (af.lon_to_integer_grid, come
    cover_mechanism/mechanism_lib._fix_grid e
    cover_regression/cover_tas_lib._load_snow_ensemble). Ritorna (da, True se
    interpolato)."""
    return af.lon_to_integer_grid(da)


def _check_grid(fields):
    """fields: dict nome -> DataArray. Errore se lat o lon non sono gli stessi
    punti in tutti (a meno di 1e-3 gradi, in qualunque ordine), con le
    griglie di tutti nel messaggio. Senza questo controllo alb_corr
    calcolerebbe l'ACC solo sui punti in comune, senza dirlo."""
    def desc(x):
        return (f"lat {x['lat'].values.min():g}..{x['lat'].values.max():g} ({x.sizes['lat']}), "
                f"lon {x['lon'].values.min():g}..{x['lon'].values.max():g} ({x.sizes['lon']})")
    ref = next(iter(fields.values()))
    for da in fields.values():
        for d in ("lat", "lon"):
            a, b = np.sort(ref[d].values), np.sort(da[d].values)
            if a.size != b.size or not np.allclose(a, b, atol=1e-3):
                raise ValueError(f"griglie diverse lungo '{d}': "
                                 + "; ".join(f"{n} {desc(x)}" for n, x in fields.items()))


def model_file(data_path, exp, var, lead, season):
    """File stagionale d'ensemble del modello. Il realm nel nome e' libero
    (Amon per tas e albedo, LImon per la neve, come li scrive
    preprocessing/03-decadal_season_aggregation): deve essercene uno solo."""
    folder = Path(data_path) / exp / "1x1" / var
    tail = f"_EC-Earth3_dcppA-hindcast_lead_{lead}_1x1_ensemble_m{season}_rad.nc"
    pat = re.compile(rf"^{re.escape(f'{exp}_{var}_')}[A-Za-z0-9]+{re.escape(tail)}$")
    found = sorted(f for f in folder.glob(f"{exp}_{var}_*{tail}") if pat.match(f.name))
    if len(found) != 1:
        what = "nessun file" if not found else f"{len(found)} file con realm diversi: {[f.name for f in found]}"
        raise FileNotFoundError(f"{what} per {folder / (exp + '_' + var + '_<realm>' + tail)}")
    return found[0]


def _load_model(data_path, exp, var, lead, season, n_years):
    with xr.open_dataset(model_file(data_path, exp, var, lead, season)) as ds:
        da, shifted = _fix_lon(ds[var].load())
    # date del modello sulla convenzione dei file osservati stagionali: con finestre
    # pari l'osservazione e' datata ~6 mesi dopo il modello (af.season_window_time)
    return da.assign_coords(time=af.season_window_time(da["time"].values, n_years, "model")), shifted


def _load_obs(obs_path, var, season, n_years):
    fname, name = OBS[var]
    with xr.open_dataset(Path(obs_path) / fname.format(n=n_years, stag=season)) as ds:
        da, shifted = _fix_lon(ds[name].load().rename(var))
    return da.assign_coords(time=af.season_window_time(da["time"].values, n_years, "obs")), shifted


def compute_case(args):
    """ACC di CTRL e SENS e bootstrap della differenza per un caso; salva i
    cinque file per ogni versione. args: (exp_ctrl, exp_sens, var, season,
    lead[, bootstrap[, detrends[, data_path, obs_path]]]): bootstrap 'block'
    (default) o 'pooled'; detrends le versioni da calcolare, False = con il
    trend, True = senza trend lineare (default (False,)).
    Ritorna una stringa di esito (processi spawn)."""
    exp_ctrl, exp_sens, var, season, lead, *rest = args
    bootstrap = rest[0] if len(rest) > 0 else "block"
    detrends = tuple(rest[1]) if len(rest) > 1 else (False,)
    data_path = rest[2] if len(rest) > 2 else POST_DATA
    obs_path = rest[3] if len(rest) > 3 else WORK_DIR
    try:
        if var not in OUT_TAG:
            raise ValueError(f"variabile non prevista: {var} (solo {', '.join(OUT_TAG)})")
        y1, y2 = (int(x) for x in lead.split("-"))
        n_years = y2 - y1 + 1
        ctrl, sh_c = _load_model(data_path, exp_ctrl, var, lead, season, n_years)
        sens, sh_s = _load_model(data_path, exp_sens, var, lead, season, n_years)
        obs, sh_o = _load_obs(obs_path, var, season, n_years)
        shifted = [n for n, s in ((exp_ctrl, sh_c), (exp_sens, sh_s), ("osservazione", sh_o)) if s]
        _check_grid({exp_ctrl: ctrl, exp_sens: sens, "osservazione": obs})

        # dal 1999 (settima data del modello) alla fine, sugli anni comuni
        t0, t1 = ctrl["time"].values[FIRST], ctrl["time"].values[-1]
        common = np.intersect1d(np.intersect1d(ctrl["time"].values, sens["time"].values), obs["time"].values)
        common = common[(common >= t0) & (common <= t1)]
        if common.size < 3:
            raise ValueError(f"solo {common.size} date comuni tra modello e osservazione")
        ctrl, sens, obs = (d.sel(time=common) for d in (ctrl, sens, obs))

        if var == "alb":
            # valori non validi (< 0) -> NaN, poi via i punti con variabilita' troppo bassa
            obs, ctrl, sens = (xr.where(d < 0, np.nan, d) for d in (obs, ctrl, sens))
            obs, ctrl, sens = (d.where(d.std("time") >= ALB_STD_MIN) for d in (obs, ctrl, sens))

        if bootstrap not in ("block", "pooled"):
            raise ValueError(f"bootstrap non previsto: {bootstrap} ('block' o 'pooled')")
        ctrl_anom = ctrl - ctrl.mean("time")
        sens_anom = sens - sens.mean("time")
        obs_anom = obs - obs.mean("time")

        for detrend in detrends:
            if detrend:
                # senza la retta nel tempo (punto per punto, membro per membro)
                c_an, s_an, o_an = (af.detrend_dim(d) for d in (ctrl_anom, sens_anom, obs_anom))
            else:
                c_an, s_an, o_an = ctrl_anom, sens_anom, obs_anom
            r_c, p_c = af.alb_corr(o_an, c_an)
            r_s, p_s = af.alb_corr(o_an, s_an)
            if bootstrap == "block":
                boot = af.block_bootstrap_quantile_correlation(s_an, c_an, o_an)
            else:
                boot = af.bootstrap_quantile_correlation(s_an, c_an, o_an.transpose("lat", "lon", "time"))

            files = output_files(obs_path, exp_ctrl, exp_sens, var, lead, season, detrend)
            for key, da in (("r_ctrl", r_c), ("p_ctrl", p_c), ("r_sens", r_s), ("p_sens", p_s), ("boot", boot)):
                da.to_dataset(name=var).to_netcdf(files[key])
        years = common.astype("datetime64[Y]").astype(int) + 1970
        note = f"; {', '.join(shifted)} interpolato dal mezzo grado ai gradi interi di lon" if shifted else ""
        versions = " e ".join("senza trend" if d else "con il trend" for d in detrends)
        return f"{var} {season} {lead} ok ({common.size} anni, {years[0]}-{years[-1]}; {versions}{note})"
    except Exception as e:
        return f"{var} {season} {lead} ERRORE: {type(e).__name__}: {e}"
