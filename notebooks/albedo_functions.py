import xarray as xr
import pandas as pd
import numpy as np
import xskillscore as xs
import dask
from scipy import stats

import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import matplotlib.ticker as mticker
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

import logging

from config import LSM_FILE

def global_average(dset):
    lat_dim = 'lat' if 'lat' in dset.dims else 'latitude'
    lon_dim = 'lon' if 'lon' in dset.dims else 'longitude'
    
    weights = np.cos(np.deg2rad(dset[lat_dim]))
    weights.name = "weights"
    
    return dset.weighted(weights).mean((lat_dim, lon_dim))
    
##################################################################################
def fix_longitude(ds):
    """Shift longitudes from 0–360 to -180–180 and sort them."""
    if 'lon' in ds.dims or 'longitude' in ds.dims:
        lon_name = 'lon' if 'lon' in ds.dims else 'longitude'
        ds = ds.assign_coords({lon_name: (((ds[lon_name] + 180) % 360) - 180)})
        ds = ds.sortby(lon_name)
    return ds

##################################################################################
END_OF_MONTH_TOL = pd.Timedelta(hours=12)   # fix_monthly_time: date cosi' vicine alla fine del mese = inizio del mese dopo


def fix_monthly_time(da, path, return_shift=False, verbose=True):
    """Data di ogni media mensile -> primo giorno del mese a cui si riferisce.

    I file di vegetazione di SENS con il periodo nel nome
    (a52o_effective_cvh_199311-201910_1x1.nc,
    original_resolution/lai_hv/a52o_lai_hv_199311-201910_1x1.nc, ...) hanno 312
    medie mensili, novembre 1993 - ottobre 2019, ma datate al primo giorno del
    mese SUCCESSIVO (1993-12-01 ... 2019-11-01, cioe' la fine dell'intervallo;
    verificato sul cluster il 2026-11-23). Quelli di CTRL (a1ua_effective_*,
    icmcl_a1ua_regular_1x1.nc) sono datati a meta' mese. Senza correzione ogni
    selezione per mese (stagioni, anni, inizio al 1999) legge SENS un mese
    avanti rispetto a CTRL: il "DJF" di SENS sarebbe nov-gen.

    Se il nome del file dichiara il periodo (AAAAMM-AAAAMM) lo si usa come
    riferimento: date coerenti col periodo -> si tiene il mese; spostate
    esattamente di un mese in avanti -> indietro di un mese; altrimenti errore
    (meglio fermarsi che indovinare). Senza periodo nel nome si tiene il mese
    della data. In ogni caso la data diventa il primo giorno del mese, cosi'
    SENS e CTRL hanno date confrontabili anche in .sel(time=slice(...)).

    Prima di tutto, una data a meno di END_OF_MONTH_TOL (12 ore) dalla fine di
    un mese (dopo le 12:00 dell'ultimo giorno) e' presa come le 00:00 del primo
    giorno del mese dopo, e lo si dice sempre (caso raro). Nella neve di SENS
    snd_s2011-r3i1p1f1_201111-201210_1x1.nc, datata al mese dopo come gli
    altri file di SENS, l'ultima media (ottobre)
    porta 2012-10-31 18:00 invece di 2012-11-01 00:00: probabilmente mancava
    l'ultimo passo a 6 ore, i dati di ottobre sono giusti (verificato sul
    cluster il 2026-12-09). Senza questo i mesi del file sarebbero due ottobre
    e l'aggregazione stagionale si fermava. Le date a meta' mese o al primo
    del mese non cambiano.

    da: DataArray o Dataset con 'time'; path: il file da cui viene.
    return_shift=True: ritorna anche True/False (date spostate o no).
    verbose=False: niente messaggio quando sposta le date (per chi apre
    centinaia di file e conta da se' quelli corretti)."""
    name = Path(str(path)).name
    times = pd.DatetimeIndex(pd.to_datetime(da['time'].values))
    next_start = (times.to_period('M') + 1).to_timestamp()
    near_end = np.asarray((next_start - times) < END_OF_MONTH_TOL)
    if near_end.any():
        print(f'{name}: {", ".join(str(t) for t in times[near_end])} a meno di '
              f'{END_OF_MONTH_TOL / pd.Timedelta(hours=1):g} ore dalla fine del mese: presa come inizio del mese dopo')
        times = times.where(~near_end, next_start)
    months = times.to_period('M')
    if not months.is_unique or not months.is_monotonic_increasing:
        raise ValueError(f'{name}: mesi ripetuti o non ordinati')
    shifted = False
    m = re.search(r'_(\d{4})(\d{2})-(\d{4})(\d{2})', name)
    if m:
        first = pd.Period(f'{m.group(1)}-{m.group(2)}', freq='M')
        last = pd.Period(f'{m.group(3)}-{m.group(4)}', freq='M')
        if months[0] == first + 1 and months[-1] == last + 1:
            months, shifted = months - 1, True
            if verbose:
                print(f'{name}: date riportate indietro di un mese (erano datate al mese dopo)')
        elif not (months[0] == first and months[-1] == last):
            raise ValueError(f'{name}: le date vanno da {months[0]} a {months[-1]}, il nome dichiara '
                             f'{first}-{last} (ne\' uguali ne\' spostate di un mese)')
    out = da.assign_coords(time=months.to_timestamp())
    return (out, shifted) if return_shift else out


def mask_by_cover(field, cover, thr):
    """field (DataArray o Dataset con lat, lon) con NaN dove la cover media del
    tipo di vegetazione e' sotto thr (anche dove la cover e' NaN).

    Serve per il LAI di un tipo di vegetazione (alta o bassa): LPJ-GUESS (CTRL)
    da' LAI anche dove la cover di quel tipo e' ~0 (es. lai_hv nel Sahara,
    lai_lv in Amazzonia), e li' il LAI non ha effetto sul modello.
    cover: DataArray con lat, lon (e 'time', che viene mediato). La griglia
    deve essere la stessa di field a meno di arrotondamenti (1e-3 gradi),
    dell'ordine e della convenzione delle longitudini (0..360 o -180..180):
    altrimenti errore."""
    if 'time' in cover.dims:
        cover = cover.mean('time')
    c = cover.assign_coords(lon=cover['lon'] % 360).sortby('lat').sortby('lon')
    try:
        c = c.sel(lat=field['lat'].values, lon=field['lon'].values % 360, method='nearest', tolerance=1e-3)
    except KeyError:
        raise ValueError('griglie diverse tra il campo e la cover: maschera non applicabile')
    c = c.assign_coords(lat=field['lat'].values, lon=field['lon'].values)
    return field.where(c >= thr)


def lon_to_integer_grid(da):
    """Longitudini in [0, 360) crescenti e, se sono tutte a mezzo grado, campo
    riportato sui gradi interi. Ritorna (da, True se interpolato).

    Il file della neve di CTRL (a1ua, 'snd') ha longitudini -179.5..179.5,
    SENS ed ERA5 0..359 (latitudini uguali). Il valore su ogni grado intero e'
    la media dei due punti vicini a mezzo grado (interpolazione lineare a meta'
    strada, centrata); dove uno dei due e' NaN (coste) resta l'altro.
    Spostare le etichette di 0.5 gradi, come si faceva prima, spostava il campo
    verso ovest: dove la neve cambia bruscamente (bordi della Groenlandia,
    coste dell'Alaska, Karakoram) la differenza SENS - CTRL aveva dipoli fino
    a +-0.8 m (visti nelle mappe di cover_mechanism il 2026-12-04).
    Le etichette sono giuste, i dati sono davvero a mezzo grado (verificato sul
    cluster il 2026-12-04, clima DJF lead 3-4): l'RMS CTRL - SENS e' minimo
    leggendo CTRL alle sue longitudini (0.28 m) e uguale spostandolo di -0.5 o
    di +0.5 (0.48 e 0.47 m). Con la stessa griglia e le longitudini scritte
    male uno dei due spostamenti avrebbe dato il minimo. Il tas mensile 1x1 di
    CTRL e' invece su 0..359 (cdo remapbil,r360x180, come SENS).
    Funziona solo su un giro completo a passo 1 grado (360 punti), altrimenti
    errore."""
    lon = np.asarray(da['lon'].values, dtype=float)
    frac = lon % 1
    half = bool(not np.allclose(frac, 0, atol=1e-6) and np.allclose(frac, 0.5, atol=1e-6))
    if half or (lon < 0).any() or (lon >= 360).any() or not np.all(np.diff(lon) > 0):
        da = da.assign_coords(lon=np.round(lon % 360, 4)).sortby('lon')
    if not half:
        return da, False
    lon = np.asarray(da['lon'].values, dtype=float)
    if lon.size != 360 or not np.allclose(np.diff(lon), 1.0):
        raise ValueError(f"longitudini a mezzo grado ma non un giro completo a passo 1 ({lon.size} punti, "
                         f"{lon.min():g}..{lon.max():g}): interpolazione non applicabile")
    west = da.roll(lon=1, roll_coords=False)          # in posizione i il punto a lon[i] - 1
    out = xr.concat([west, da], dim='_vicini').mean('_vicini', skipna=True, keep_attrs=True)
    out = out.assign_coords(lon=np.round(lon - 0.5, 4))   # meta' strada tra lon[i] - 1 e lon[i]
    if np.issubdtype(da.dtype, np.floating):
        out = out.astype(da.dtype)
    return out, True


def season_window_time(times, n_seasons, source='model'):
    """Date comuni, per modello ed ERA5, delle medie di n_seasons stagioni
    consecutive (la stessa stagione in n anni di fila, es. DJF lead 0-1).

    Convenzione = quella dei file ERA5 stagionali (ERA5_{var}_1x1_{n}{stag}.nc,
    da preprocessing/03c-era5_season_aggregation, come l'originale
    03c_seasonal_era5_aggregation): rolling(center=True) sulla serie
    stagionale datata all'inizio della stagione; con n dispari la data e'
    quella della stagione centrale, con n pari quella della stagione subito a
    destra del centro (es. DJF 1993/94 + 1994/95 -> 1994-12-01).
    I file del modello (03-decadal_season_aggregation) datano invece la media
    alla media delle date d'inizio stagione: uguale a ERA5 per n dispari (a
    meno di un giorno negli anni bisestili, es. 1996-11-30), ~6 mesi prima per
    n pari (es. 1994-06-01 contro 1994-12-01; verificato sul cluster il
    2026-12-02). Abbinare per data o per anno solare senza questa correzione
    sfasava di un anno MAM e JJA con n pari e perdeva gli anni bisestili.

    source='model': + 6 mesi se n_seasons e' pari; poi (anche con
    source='obs') la data va al primo del mese piu' vicino.
    Ritorna un DatetimeIndex: dopo, modello ed ERA5 della stessa finestra
    hanno la stessa data."""
    if source not in ('model', 'obs'):
        raise ValueError(f"source deve essere 'model' o 'obs', non {source!r}")
    t = pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))
    if source == 'model' and int(n_seasons) % 2 == 0:
        t = t + pd.DateOffset(months=6)
    return (t + pd.Timedelta(days=15)).to_period('M').to_timestamp()


def open_monthly(path, var, **kwargs):
    """xr.open_dataset(path, **kwargs)[var] con le date sistemate da
    fix_monthly_time. Da usare per i file mensili di vegetazione (cover
    efficace, LAI) di SENS e CTRL."""
    return fix_monthly_time(xr.open_dataset(path, **kwargs)[var], path)

##################################################################################
def domain_selection(var, lat_min, lat_max, lon_min, lon_max):
#select domain
    var = var.sel(**{'lat': slice(lat_min,lat_max), 'lon': slice(lon_min,lon_max)})

#weighed mean
    weights = np.cos(np.deg2rad(var.lat))
    weights.name = "weights"

    var = var.weighted(weights)
    var = var.mean(("lon", "lat"))
    
    return var

##################################################################################
# Function to compute the slope and p-value for a single point (lat, lon)
def compute_slope_and_pvalue(albedo, temp):
    mask = ~np.isnan(albedo) & ~np.isnan(temp)
    if np.sum(mask) < 2 or np.all(x[mask] == x[mask][0]):  # If less than two valid data points, return NaN
        return np.nan, np.nan
    slope, intercept, r_value, p_value, std_err = stats.linregress(albedo[mask], temp[mask])
    return slope, p_value    
    
##################################################################################
def cdf_matching_single(obs, start, mid_1, mid_2, end, type='post'):
    obs_a = obs.sel(time=slice(start, mid_1))
    obs_a_mean = obs_a.mean('time')
    obs_a_std = obs_a.std('time')

    obs_b = obs.sel(time=slice(mid_2, end))
    obs_b_mean = obs_b.mean('time')
    obs_b_std = obs_b.std('time')

    if type == 'post':
        #alpha_parameter = obs_a_std / obs_b_std
        #obs_b = alpha_parameter * (obs_b - obs_b_mean) + obs_a_mean
        obs_b = (obs_b - obs_b_mean) + obs_a_mean
    elif type == 'pre':
        alpha_parameter = obs_b_std / obs_a_std
        obs_a = alpha_parameter * (obs_a - obs_a_mean) + obs_b_mean

    return xr.concat([obs_a, obs_b], dim='time')
    
##################################################################################
def detrend_dim(da, deg=1, dim='time'):
    """Toglie lungo 'dim' il polinomio di grado deg (di base la retta) ai
    minimi quadrati, ignorando i NaN; ritorna i residui con le coordinate di
    partenza. Usata per l'ACC senza trend (skill/05-global_acc,
    seasons/acc_seasons_lib), come l'ACC "after removing a linear trend" di
    Bilbao et al. 2021 (ESD 12, 173-196).

    Se 'dim' sono date, il tempo entra in anni trascorsi dalla prima data
    (giorni / 365.25), non come date: con le date polyfit e polyval di xarray
    lavorano su nanosecondi (~1e18) e, a seconda della versione, non con la
    stessa origine. Se sono numeri (es. anni) si usano cosi'. da: DataArray o
    Dataset (si detrendizzano le variabili che hanno 'dim')."""
    if isinstance(da, xr.Dataset):
        return da.map(lambda v: detrend_dim(v, deg, dim) if dim in v.dims else v)
    t = da[dim].values
    if np.issubdtype(t.dtype, np.datetime64):
        x = (t - t[0]) / np.timedelta64(1, 'D') / 365.25
    else:
        x = np.asarray(t, dtype=float)
    num = da.assign_coords({dim: x})
    coeffs = num.polyfit(dim, deg=deg, skipna=True).polyfit_coefficients
    return (num - xr.polyval(num[dim], coeffs)).assign_coords({dim: da[dim]})
    
##################################################################################
def DJF_seasonal_mean(dset):
    # Resample the dataset to compute seasonal means starting in December
    dset_resampled = dset.resample(time="QS-DEC").mean(dim="time")
    
    # Select only the times corresponding to the DJF season
    #djf_season = dset_resampled.sel(time=dset_resampled.time.dt.season=="DJF")
    djf_season = dset_resampled.sel(time=dset_resampled.time.dt.month.isin([12, 1, 2]))

    return djf_season

##################################################################################
def yearly_mean(dset):
    # Resample the dataset to compute yearly means
    dset_resampled = dset.resample(time="YE").mean(dim="time")
    
    return dset_resampled

##################################################################################
def time_values(dset):
    # Extract the time values from the numpy.datetime64 array
    time_values = dset['time'].values

    # Convert the time values to a pandas DateTimeIndex
    time_index = pd.DatetimeIndex(time_values)

    # Set the time to the first day of the month at midnight
    time_index = time_index.to_period('M').to_timestamp()

    # Update the time coordinate in the dataset
    dset['time'] = time_index
    return dset

##################################################################################
def albedo_data(obs, initial_date):
    # Select time slice
    obs = obs.sel(time=slice(str(initial_date) + '-11', '2014-02'))
    #obs['lon'] = obs['lon'] - 180

    # Calculate broadband albedo
    RSUN_UV = 0.459760
    RSUN_NI = 0.540240
    obs_bb_alb = RSUN_NI * obs['AL_DH_NI'] + RSUN_UV * obs['AL_DH_VI']
    obs_bb_alb = obs_bb_alb.to_dataset(name='bb_albedo')

    # Adjust longitude values
    obs_bb_alb['lon'] = (obs_bb_alb['lon'] + 180) % 360 - 180

    # Calculate DJF seasonal mean
    obs_bb_alb = DJF_seasonal_mean(obs_bb_alb)
    
    # Adjust time values
    #obs_bb_alb = time_values(obs_bb_alb) 

    # Handle invalid data
    obs_bb_alb_ = xr.where(obs_bb_alb < 0, np.nan, obs_bb_alb)
    obs_bb_alb = xr.where(obs_bb_alb_.std('time') < 0.001, np.nan, obs_bb_alb_)
    
    return obs_bb_alb

##################################################################################
def load_seasonal_experiment_data(DATA_PATH, exp, var, initial_date):
    '''
    Load and process seasonal experiment data.
    
    Parameters:
    DATA_PATH (str): Path to experiment folders
    exp (str): Experiment name
    var (str): Variable to retrieve
    initial_date (str): Initial date in 'YYYY' format
    
    Returns:
    xarray.Dataset: Processed dataset
    '''
    # Construct the file path
    path = f'{DATA_PATH}/{exp}/{var}/msmm_{exp}-fal_DJF_sm_1x1.nc'

    # Load the dataset
    dset = xr.open_dataset(path, chunks=-1).load()

    # Select the specified time slice
    dset=dset.sel(time=slice(f'{initial_date}-11', '2014-2'))

    # Adjust longitude values to the range [-180, 180]
    dset['lon'] = (dset['lon'] + 180) % 360 - 180
    dset = dset.sortby('lon')

    # Adjust time values
    dset = time_values(dset)

    # Handle invalid data    
    dset_ = xr.where(dset < 0, np.nan, dset)
    dset = xr.where(dset_.std('time') < 0.001, np.nan, dset_)
    
    return dset

##################################################################################
def alb_corr(obs, dset):
    """
    Calculate the Pearson correlation between observed data and the mean of an experimental dataset.

    Parameters:
    obs (xarray.DataArray): Observed data.
    dset (xarray.DataArray): Experimental dataset.

    Returns:
    tuple: Adjusted correlation values and p-values.
        - em_corr_ (xarray.DataArray): Correlation values with negative correlations set to 0.
        - em_p (xarray.DataArray): p-values for the correlations.
    """
    # Controllo su deviazioni standard nulle
    #if obs.std(dim='time').min() == 0:
    #    print("Attenzione: 'obs' ha regioni con deviazione standard pari a zero.")
    #if dset.mean('number').std(dim='time').min() == 0:
    #if dset.std(dim='time').min() == 0:
    #   print("Attenzione: 'dset' ha regioni con deviazione standard pari a zero.")

    # Pulizia dei dati
    #obs = obs.where(~np.isnan(obs))
    #dset = dset.where(~np.isnan(dset))

    # Calcolo della correlazione con gestione dei warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        #em_corr = xs.pearson_r(obs, dset.mean('number'), dim='time', skipna=True)
        #em_p = xs.pearson_r_eff_p_value(obs, dset.mean('number'), dim='time', skipna=True)
        em_corr = xs.pearson_r(obs, dset.mean('member'), dim='time', skipna=True)
        em_p = xs.pearson_r_eff_p_value(obs, dset.mean('member'), dim='time', skipna=True)

    # Imposta a zero le correlazioni negative
    #em_corr_ = xr.where(em_corr < 0, 0, em_corr)

    # Mascheratura dei NaN per coerenza
    #em_corr_ = em_corr_.where(~np.isnan(obs) & ~np.isnan(dset.mean('number')))
    #em_p = em_p.where(~np.isnan(obs) & ~np.isnan(dset.mean('number')))

    return em_corr, em_p

##################################################################################
def land_seas_mask(dset, tipo = 'land'):

    dset = dset.assign_coords({
    "lon": dset.lon.assign_attrs({"standard_name": "longitude", "units": "degrees_east", "axis": "X"}),
    "lat": dset.lat.assign_attrs({"standard_name": "latitude", "units": "degrees_north", "axis": "Y"})
})
    # Load the land-sea mask dataset
    lsm = xr.open_dataset(LSM_FILE)

    # Adjust longitudes to the range [-180, 180]
    #lsm['lon'] = (lsm['lon'] + 180) % 360 - 180

    # Broadcast the mask to match the input dataset
    lsm = lsm.lsm.broadcast_like(dset)

    if tipo == 'land':
    # Apply the mask: retain values where lsm > 0.5 (land), otherwise set to NaN
        land = xr.where(lsm > 0.5, dset, np.nan)
    elif tipo == 'ocean':
        land = xr.where(lsm > 0.5, np.nan, dset)
    
    return land

##################################################################################
def bootstrap_quantile_correlation(sens, ctrl, ref, iterations=1000):
    """
    Perform bootstrap analysis to estimate uncertainty in correlation between sensitivity and control datasets with a reference dataset.

    Parameters:
    sens (xarray.DataArray or xarray.Dataset): Sensitivity dataset.
    ctrl (xarray.DataArray or xarray.Dataset): Control dataset.
    ref (xarray.DataArray or xarray.Dataset): Reference dataset.
    iterations (int): Number of bootstrap iterations.

    Returns:
    xarray.DataArray: Quantiles of correlation differences (delta_corr).
    """
    sens = sens.chunk({'member':-1,'time': -1, 'lon': -1, 'lat': -1})
    ctrl = ctrl.chunk({'member':-1,'time': -1, 'lon': -1, 'lat':-1})
    ref = ref.chunk({'time': -1, 'lon': -1, 'lat': -1})
    
    with dask.config.set(**{'array.slicing.split_large_chunks': True}):
        # Perform your slicing operation here    
        # Concatenate sensitivity and control datasets along 'number' dimension    
        combined = xr.concat([sens, ctrl], dim='member').chunk({'member':-1})
        
        # Perform bootstrap resampling once to get both f_ra and f_rb
        #bootstrapped = xs.resampling.resample_iterations(combined, iterations*2, 'member', replace=True).mean('member').squeeze()
        
        # Split resampled data
        #midpoint = combined.sizes['member'] // 2
        #f_ra = bootstrapped.isel(iteration=slice(0, midpoint))
        #f_rb = bootstrapped.isel(iteration=slice(midpoint, None))
        
        # Resample iterations with replacement and compute mean    
        f_ra = xs.resampling.resample_iterations(combined, iterations, 'member', replace=True).mean('member').squeeze().compute()
        f_rb = xs.resampling.resample_iterations(combined, iterations, 'member', replace=True).mean('member').squeeze().compute()

        # Calculate Pearson correlation with the reference dataset
        cor_f_ra = xs.pearson_r(f_ra, ref.chunk({'time':-1, 'lon':'auto', 'lat': 'auto'}), 'time', skipna=True)
        cor_f_rb = xs.pearson_r(f_rb, ref.chunk({'time':-1, 'lon':'auto', 'lat': 'auto'}), 'time', skipna=True)

        # Calculate difference in correlations    
        delta_corr = cor_f_ra - cor_f_rb

        # Calculate quantiles of delta_corr    
        sig_delta = delta_corr.chunk(dict(iteration=-1)).quantile([0.005,0.025,0.05,0.10,0.90,0.95,0.975,0.995], dim='iteration')
    
    return sig_delta

##################################################################################
def bootstrap_acc_significance(sens_anom, ctrl_anom, ref_anom, iterations=1000, alpha=0.05):
    """Significativita' della differenza di ACC (media d'ensemble) SENS vs CTRL,
    per serie temporali globali (dim member, time) — variante di
    bootstrap_quantile_correlation senza dimensioni spaziali.

    Costruisce la distribuzione nulla di Delta-ACC ricampionando i membri del
    pool combinato (SENS+CTRL) e confronta la differenza osservata con i quantili.

    Parametri:
        sens_anom, ctrl_anom (xarray.DataArray): anomalie con dim (member, time).
        ref_anom (xarray.DataArray): anomalie di riferimento con dim (time).
        iterations (int): iterazioni di bootstrap.
        alpha (float): livello (0.05 = 95% a due code).

    Ritorna:
        float: 1.0 se la differenza osservata cade fuori dai quantili nulli, altrimenti 0.0.
    """
    combined = xr.concat([sens_anom, ctrl_anom], dim='member')
    f_a = xs.resampling.resample_iterations(combined, iterations, 'member', replace=True).mean('member')
    f_b = xs.resampling.resample_iterations(combined, iterations, 'member', replace=True).mean('member')
    delta_null = (xs.pearson_r(f_a, ref_anom, 'time', skipna=True)
                  - xs.pearson_r(f_b, ref_anom, 'time', skipna=True))
    # compute esplicito + np.quantile: evita l'errore di .quantile su dask con
    # piu' chunk lungo 'iteration' (la variante spaziale usa .chunk(iteration=-1))
    delta_vals = np.asarray(delta_null.compute()).ravel()
    lo, hi = np.quantile(delta_vals, [alpha / 2, 1 - alpha / 2])
    obs = (float(xs.pearson_r(sens_anom.mean('member'), ref_anom, 'time', skipna=True))
           - float(xs.pearson_r(ctrl_anom.mean('member'), ref_anom, 'time', skipna=True)))
    return float((obs < lo) or (obs > hi))

##################################################################################
# Bootstrap a blocchi di Goddard et al. (2013), nella ricetta esplicita di
# Smith et al. (2019, Methods), per la differenza SENS - CTRL.
#
# Alternativa alle funzioni bootstrap_* qui sopra, che restano invariate e
# usabili. Il vecchio ricampionamento a pool (membri SENS+CTRL mescolati, anni
# fissi) su dati sintetici senza vera differenza dava il 12-20% di falsi
# positivi invece del 5%; quello a blocchi e' lo standard in letteratura per
# confrontare due sistemi di hindcast ed e' leggermente conservativo (1-2,5%
# di falsi positivi a p<0.05 con 15-21 anni: ricampionando anni e membri il
# rumore dei membri entra due volte).
#
# Le funzioni block_* hanno lo stesso formato di uscita delle vecchie
# corrispondenti, cosi' i file salvati e i notebook che li leggono non cambiano:
#   bootstrap_quantile_correlation -> block_bootstrap_quantile_correlation
#   bootstrap_acc_significance     -> block_bootstrap_acc_significance
#   bootstrap_quantile_bias        -> block_bootstrap_quantile_bias
# Per un p-value continuo (es. per l'FDR): block_bootstrap_delta_pvalue, con
# pooled_bootstrap_delta_pvalue come alternativa col vecchio ricampionamento.
##################################################################################
_QS_CORR = [0.005, 0.025, 0.05, 0.10, 0.90, 0.95, 0.975, 0.995]
_QS_BIAS = [0.025, 0.05, 0.10, 0.90, 0.95, 0.975]


def _match_grid(other, template, space):
    """Riporta `other` sulla griglia di `template` (stessi punti a meno di
    arrotondamenti, anche se in ordine diverso); errore esplicito se le
    griglie sono davvero diverse."""
    for d in space:
        if d in other.indexes and d in template.indexes:
            try:
                other = other.sel({d: template[d].values}, method='nearest', tolerance=1e-3)
            except KeyError:
                raise ValueError(f"griglie diverse lungo '{d}' tra SENS, CTRL e osservazione")
            other = other.assign_coords({d: template[d].values})
        elif other.sizes[d] != template.sizes[d]:
            raise ValueError(f"dimensione '{d}' diversa tra SENS, CTRL e osservazione")
    return other


def _block_bootstrap_delta(sens, ctrl, ref=None, statistic='acc', method='block',
                           n_iter=1000, block=5, seed=0, keep_samples=False):
    """Motore comune delle funzioni block_* e pooled_bootstrap_delta_pvalue.

    Differenza SENS - CTRL di una statistica della media d'ensemble:
      statistic='acc'  correlazione con ref lungo il tempo;
      statistic='bias' media nel tempo (l'osservazione si elide nella
                       differenza: ref, se ha 'time', serve solo ad
                       allineare gli anni, come nelle mappe di bias).

    method='block' (Goddard 2013 / Smith 2019), per ogni iterazione:
      1. si ricampionano con reinserimento i T anni a blocchi di `block` anni
         consecutivi (moving block, per l'autocorrelazione), gli stessi per
         SENS, CTRL e osservazione (confronto appaiato);
      2. per ciascun anno ricampionato si ricampionano con reinserimento gli
         E membri, separatamente per SENS e per CTRL;
      3. si calcola la differenza della statistica.
      Test bilaterale "differenza = 0": p = 2 * min(frazione <= 0, frazione >= 0).
    method='pooled' (vecchio schema di bootstrap_quantile_correlation): anni
      fissi, due ensemble da E_sens+E_ctrl membri pescati dal pool SENS+CTRL;
      p = 2 * min(frazione <= delta osservato, frazione >= delta osservato).

    sens, ctrl: DataArray (member, time, ...); ref: DataArray (time, ...).
    Ritorna (d_obs, p, samples, template, space): d_obs e p appiattiti sulle
    dimensioni spaziali `space` (lunghezza 1 se non ce ne sono), samples
    (n_iter, punti) float32 solo se keep_samples, template = sens allineato.
    Le n_iter iterazioni non restano in memoria se non servono i quantili."""
    if statistic not in ('acc', 'bias'):
        raise ValueError(f"statistic deve essere 'acc' o 'bias', non {statistic!r}")
    if method not in ('block', 'pooled'):
        raise ValueError(f"method deve essere 'block' o 'pooled', non {method!r}")
    if ref is not None and 'time' not in ref.dims:
        if statistic == 'acc':
            raise ValueError("per l'ACC ref deve avere la dimensione 'time'")
        ref = None  # es. obs.mean('time') del vecchio bias: non serve
    if statistic == 'acc' and ref is None:
        raise ValueError("per l'ACC serve ref (osservazione)")

    space = [d for d in sens.dims if d not in ('member', 'time')]
    objs = [sens, ctrl] + ([ref] if ref is not None else [])
    objs = list(xr.align(*objs, join='inner', exclude=['member'] + space))
    sens = objs[0]
    objs = [sens] + [_match_grid(o, sens, space) for o in objs[1:]]
    ctrl = objs[1]
    ref = objs[2] if len(objs) == 3 else None
    n_t = sens.sizes['time']
    if n_t < 3:
        raise ValueError(f"solo {n_t} tempi in comune tra SENS, CTRL e osservazione")

    S = np.asarray(sens.transpose('member', 'time', *space).values, dtype=np.float64).reshape(sens.sizes['member'], n_t, -1)
    C = np.asarray(ctrl.transpose('member', 'time', *space).values, dtype=np.float64).reshape(ctrl.sizes['member'], n_t, -1)
    O = (np.asarray(ref.transpose('time', *space).values, dtype=np.float64).reshape(n_t, -1)
         if statistic == 'acc' else None)

    # Membri mancanti per alcune date (NaN solo in una parte dei membri, es. le
    # inizializzazioni in config.EXCLUDED, unite agli altri membri con xarray):
    # la media d'ensemble si fa sui membri presenti. Senza buchi di questo tipo
    # resta la media normale: stessi risultati di prima e piu' veloce.
    def _partial_nan(X):
        miss = np.isnan(X)
        return bool((miss.any(0) & ~miss.all(0)).any())

    if _partial_nan(S) or _partial_nan(C) or (method == 'pooled' and _partial_nan(np.concatenate([S, C], axis=0))):
        def ens_mean(X, axis):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)   # "Mean of empty slice" dove mancano tutti
                return np.nanmean(X, axis=axis)
    else:
        def ens_mean(X, axis):
            return X.mean(axis)

    def stat(em, obs):
        if statistic == 'bias':
            return em.mean(0)
        a = em - em.mean(0)
        o = obs - obs.mean(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            return (a * o).sum(0) / np.sqrt((a ** 2).sum(0) * (o ** 2).sum(0))

    d_obs = stat(ens_mean(S, 0), O) - stat(ens_mean(C, 0), O)
    thr = 0.0 if method == 'block' else d_obs

    rng = np.random.default_rng(seed)
    if method == 'block':
        block = min(block, n_t)
        n_blocks = int(np.ceil(n_t / block))
    else:
        P = np.concatenate([S, C], axis=0)
    cnt_le = np.zeros(d_obs.shape)
    cnt_ge = np.zeros(d_obs.shape)
    n_ok = np.zeros(d_obs.shape)
    samples = np.full((n_iter,) + d_obs.shape, np.nan, dtype=np.float32) if keep_samples else None
    for i in range(n_iter):
        if method == 'block':
            starts = rng.integers(0, n_t - block + 1, n_blocks)
            t_idx = (starts[:, None] + np.arange(block)).ravel()[:n_t]
            em_s = ens_mean(S[rng.integers(0, S.shape[0], (n_t, S.shape[0])), t_idx[:, None]], 1)
            em_c = ens_mean(C[rng.integers(0, C.shape[0], (n_t, C.shape[0])), t_idx[:, None]], 1)
            obs = O[t_idx] if O is not None else None
        else:
            em_s = ens_mean(P[rng.integers(0, P.shape[0], P.shape[0])], 0)
            em_c = ens_mean(P[rng.integers(0, P.shape[0], P.shape[0])], 0)
            obs = O
        d = stat(em_s, obs) - stat(em_c, obs)
        ok = np.isfinite(d)
        with np.errstate(invalid='ignore'):
            n_ok += ok
            cnt_le += ok & (d <= thr)
            cnt_ge += ok & (d >= thr)
        if samples is not None:
            samples[i] = d

    with np.errstate(invalid='ignore', divide='ignore'):
        p = np.minimum(1.0, 2 * np.minimum(cnt_le, cnt_ge) / n_ok)
    p[~np.isfinite(d_obs) | (n_ok == 0)] = np.nan
    return d_obs, p, samples, sens, space


def _null_quantiles(d_obs, samples, qs):
    """Quantili nello stesso formato delle vecchie funzioni bootstrap_quantile_*
    (un punto e' NON significativo se d_obs cade tra il quantile q e 1-q).

    Il bootstrap a blocchi stima la distribuzione del delta, non quella nulla:
    si usa la nulla equivalente N_q = d_obs - B_{1-q} (B = quantili bootstrap),
    per cui "d_obs tra N_q e N_{1-q}" equivale a "lo 0 sta nell'intervallo
    bootstrap [B_q, B_{1-q}]", cioe' lo stesso test del p-value."""
    qs = np.asarray(qs, dtype=np.float64)
    out = np.full((qs.size,) + d_obs.shape, np.nan)
    finite = np.isfinite(samples)
    full = finite.all(0)
    idx = np.flatnonzero(full)
    for k in range(0, idx.size, 4096):  # a pezzi, per non duplicare tutti i campioni
        j = idx[k:k + 4096]
        out[:, j] = np.quantile(samples[:, j].astype(np.float64), 1 - qs, axis=0)
    for j in np.flatnonzero(~full & finite.any(0)):
        out[:, j] = np.quantile(samples[finite[:, j], j].astype(np.float64), 1 - qs)
    return d_obs[None, :] - out


def _space_da(values, template, space, name, quantiles=None):
    """Valori appiattiti -> DataArray sulle dimensioni spaziali di template
    (con 'quantile' in testa se quantiles e' dato, come xarray .quantile)."""
    dims = list(space)
    shape = [template.sizes[d] for d in space]
    coords = {d: template[d].values for d in space if d in template.coords}
    if quantiles is not None:
        dims = ['quantile'] + dims
        shape = [len(quantiles)] + shape
        coords['quantile'] = list(quantiles)
    return xr.DataArray(np.asarray(values).reshape(shape), coords=coords, dims=dims, name=name)


def _block_quantiles(sens, ctrl, ref, statistic, qs, iterations, block, seed):
    d_obs, _, samples, template, space = _block_bootstrap_delta(
        sens, ctrl, ref, statistic=statistic, method='block',
        n_iter=iterations, block=block, seed=seed, keep_samples=True)
    return _space_da(_null_quantiles(d_obs, samples, qs), template, space, sens.name, quantiles=qs)


def _per_variable(func, sens, ctrl, ref, **kwargs):
    """Con Dataset in ingresso applica func a ogni variabile con dimensioni
    (member, time) presente in tutti gli ingressi e ritorna un Dataset, come
    facevano le vecchie funzioni; con DataArray chiama func direttamente."""
    if not isinstance(sens, xr.Dataset):
        return func(sens, ctrl, ref, **kwargs)
    out = {}
    for v, da in sens.data_vars.items():
        if not {'member', 'time'} <= set(da.dims) or v not in ctrl:
            continue
        if isinstance(ref, xr.Dataset):
            if v not in ref:
                continue
            r = ref[v]
        else:
            r = ref
        out[v] = func(da, ctrl[v], r, **kwargs)
    return xr.Dataset(out)


def block_bootstrap_quantile_correlation(sens, ctrl, ref, iterations=1000, block=5, seed=0):
    """Come bootstrap_quantile_correlation (stessi argomenti, stesso formato
    di uscita: quantili [0.005 ... 0.995] lungo 'quantile', da usare con
    map_plot(type='quantile')), ma col bootstrap a blocchi di Goddard/Smith
    (vedi _block_bootstrap_delta) e i quantili della nulla equivalente (vedi
    _null_quantiles).

    sens, ctrl: anomalie (member, time, lat, lon); ref: anomalie (time, lat, lon).
    DataArray o Dataset (in quel caso variabile per variabile).
    Memoria: tiene i campioni in float32 (circa 260 MB per 1000 iterazioni
    su griglia 1x1)."""
    return _per_variable(_block_quantiles, sens, ctrl, ref, statistic='acc', qs=_QS_CORR,
                         iterations=iterations, block=block, seed=seed)


def block_bootstrap_quantile_bias(sens, ctrl, ref=None, iterations=1000, block=5, seed=0):
    """Come bootstrap_quantile_bias di bias_lib.py (stesso formato di uscita:
    quantili [0.025 ... 0.975] lungo 'quantile'), col bootstrap a blocchi di
    Goddard/Smith applicato alla differenza di bias SENS - CTRL.

    ATTENZIONE all'ordine: SENS prima, CTRL dopo (la vecchia chiamata in
    bias_lib passava CTRL per primo; per il vecchio metodo era indifferente).
    ref: osservazione con 'time', usata solo per allineare gli anni come nelle
    mappe di bias (nella differenza si elide); None o senza 'time' -> ignorata."""
    return _per_variable(_block_quantiles, sens, ctrl, ref, statistic='bias', qs=_QS_BIAS,
                         iterations=iterations, block=block, seed=seed)


def block_bootstrap_bias_quantiles_pvalue(sens, ctrl, ref=None, iterations=1000, block=5, seed=0):
    """block_bootstrap_quantile_bias e block_bootstrap_delta_pvalue(statistic='bias')
    insieme, dalla STESSA estrazione (stessi risultati delle due funzioni chiamate
    separatamente, con un solo bootstrap invece di due).
    sens, ctrl: DataArray (member, time, lat, lon); ref: osservazione con 'time'
    (solo per allineare gli anni) o None.
    Ritorna (quantili come block_bootstrap_quantile_bias, p bilaterale per punto,
    differenza osservata SENS - CTRL), DataArray."""
    d_obs, p, samples, template, space = _block_bootstrap_delta(
        sens, ctrl, ref, statistic='bias', method='block',
        n_iter=iterations, block=block, seed=seed, keep_samples=True)
    q = _space_da(_null_quantiles(d_obs, samples, _QS_BIAS), template, space, sens.name, quantiles=_QS_BIAS)
    return q, _space_da(p, template, space, 'p'), _space_da(d_obs, template, space, sens.name)


def symmetric_levels(*arrays, q=98, max_half=6):
    """Livelli di colore simmetrici attorno a 0, comuni a tutti gli array dati:
    estremo = percentile q di |valori| (NaN esclusi), passo 'tondo' (1, 2, 2.5,
    5 per una potenza di 10) con al massimo max_half intervalli per lato.
    Es. estremo 3.7 -> -4, -3, ..., 4; estremo 0.43 -> -0.5, -0.4, ..., 0.5."""
    v = np.concatenate([np.abs(np.asarray(a, dtype=float)).ravel() for a in arrays])
    v = v[np.isfinite(v)]
    if v.size == 0 or np.percentile(v, q) == 0:
        return [-1.0, -0.5, 0.0, 0.5, 1.0]
    vmax = float(np.percentile(v, q))
    mag = 10.0 ** (np.floor(np.log10(vmax)) - 1)
    for step in (m * mag * k for k in (1, 10, 100) for m in (1, 2, 2.5, 5)):
        n = int(np.ceil(vmax / step - 1e-9))
        if n <= max_half:
            break
    return [float(round(i * step, 10)) for i in range(-n, n + 1)]


def block_bootstrap_acc_significance(sens_anom, ctrl_anom, ref_anom, iterations=1000, alpha=0.05, block=5, seed=0):
    """Come bootstrap_acc_significance (serie globali, dim member e time;
    ritorna 1.0 se significativa, altrimenti 0.0), col bootstrap a blocchi di
    Goddard/Smith: significativa se p < alpha (bilatero)."""
    _, p, _, _, _ = _block_bootstrap_delta(sens_anom, ctrl_anom, ref_anom, statistic='acc', method='block',
                                           n_iter=iterations, block=block, seed=seed)
    if p.size != 1:
        raise ValueError("block_bootstrap_acc_significance vuole serie senza dimensioni spaziali")
    return float(p[0] < alpha)


def block_bootstrap_delta_pvalue(sens, ctrl, ref, statistic='acc', n_iter=1000, block=5, seed=0):
    """p-value bilatero per punto della differenza SENS - CTRL col bootstrap a
    blocchi di Goddard/Smith (vedi _block_bootstrap_delta).

    sens, ctrl: DataArray (member, time, lat, lon); ref: DataArray (time, lat, lon).
    Ritorna (p, delta_osservato) come DataArray (lat, lon). Non tiene in
    memoria le iterazioni: la memoria non cresce con n_iter."""
    d_obs, p, _, template, space = _block_bootstrap_delta(sens, ctrl, ref, statistic=statistic, method='block',
                                                          n_iter=n_iter, block=block, seed=seed)
    return _space_da(p, template, space, 'p'), _space_da(d_obs, template, space, sens.name)


def pooled_bootstrap_delta_pvalue(sens, ctrl, ref, statistic='acc', n_iter=1000, seed=0):
    """Alternativa a block_bootstrap_delta_pvalue col vecchio ricampionamento
    di bootstrap_quantile_correlation (pool SENS+CTRL, anni fissi), ma con
    p-value continuo e senza tenere in memoria le iterazioni. Su dati
    sintetici senza vera differenza da' il 12-20% di falsi positivi a p<0.05.
    Stessi ingressi e uscite di block_bootstrap_delta_pvalue."""
    d_obs, p, _, template, space = _block_bootstrap_delta(sens, ctrl, ref, statistic=statistic, method='pooled',
                                                          n_iter=n_iter, seed=seed)
    return _space_da(p, template, space, 'p'), _space_da(d_obs, template, space, sens.name)

##################################################################################
def bootstrap_single_correlation(ds, ref, iterations=1000):
    # Optimize chunking for ds and ref
    ds = ds.chunk({'time': -1, 'member': -1})
    ref = ref.chunk({'time': -1})
    
    with dask.config.set(**{'array.slicing.split_large_chunks': True}):
        # Resample iterations with replacement and compute mean    
        f_ra = xs.resampling.resample_iterations_idx(ds, iterations, 'time', replace=True, dim_max=len(ds.time))
        print(f_ra.iteration)
        f_ra = xs.resampling.resample_iterations_idx(ds, iterations, 'member', replace=True, dim_max=len(ds.member))
        f_ra = f_ra.mean('member').squeeze()
        
        # Calculate Pearson correlation with the reference dataset
        cor_f_ra = xs.pearson_r(f_ra, ref.chunk({'time':-1}), 'time', skipna=True)
        
        # Calculate quantiles of delta_corr    
        sig_delta = cor_f_ra.chunk(dict(iteration=-1)).quantile([0.005,0.025,0.05,0.10,0.90,0.95,0.975,0.995], dim='iteration')
    
    return sig_delta.compute()

import math

##################################################################################
def block_bootstrap(dataset, k):
    """
    Perform block bootstrap resampling on the dataset.

    Parameters:
    dataset (xarray.Dataset): The input dataset with dimensions (member, startdate).
    k (int): The number of bootstrap resamples.

    Returns:
    xarray.DataArray: The resampled dataset with an additional 'bootstrap' dimension.
    """
    dataset = dataset.chunk(-1)
    ancillary_a = []
    time_size = dataset.time.size
    member_size = dataset.member.size
    num_years_in_block = round(math.cbrt(time_size))
    block_size = round(time_size / num_years_in_block) + 1
    
    for _ in range(k):
        # Select random start dates with replacement
        r_time = np.random.choice(time_size, size=block_size, replace=True)
        
        # Generate blocks of 5 consecutive years, ensuring we handle edge cases
        ref_time = np.concatenate([
            np.arange(start, min(start + num_years_in_block, time_size))
            if start <= time_size - num_years_in_block
            else np.arange(time_size - num_years_in_block, time_size)
            for start in r_time
        ])[:time_size]

        # Resample the time dimension
        a = dataset.isel(time = ref_time)
        a.coords['time'] = dataset['time']
        
        # Resample members with replacement
        member_indices = np.random.choice(member_size, size=member_size, replace=True)
        a = a.isel(member = member_indices)

        # Compute the mean across the member dimension
        ancillary_a.append(a.mean(dim='member'))

    # Concatenate along a new 'bootstrap' dimension
    ancillary_a = xr.concat(ancillary_a, dim='bootstrap')
    
    return ancillary_a
    
##################################################################################
def _cyclic_lon(ds):
    """Solo per il disegno: se le longitudini (crescenti, a passo regolare)
    coprono tutto il giro, aggiunge in coda la prima colonna con lon + 360.
    Senza, contourf lascia un buco tra l'ultima e la prima colonna: con lon
    0.5 ... 359.5 si vedeva una riga grigia (lo sfondo) a 0 gradi. Negli altri
    casi ritorna ds invariato."""
    if not isinstance(ds, xr.DataArray) or 'lon' not in ds.dims or ds.sizes['lon'] < 3:
        return ds
    lon = np.asarray(ds['lon'].values, dtype=float)
    step = np.diff(lon)
    if not (np.all(step > 0) and np.allclose(step, step[0])) or abs(lon[-1] - lon[0] + step[0] - 360) > 1e-6:
        return ds
    first = ds.isel(lon=[0]).assign_coords(lon=[lon[0] + 360])
    return xr.concat([ds, first], dim='lon')


def map_plot(ds, ds_p, levels, title=None, antartica=True, type='parametric', sign=0.95, cmap='Reds', facecolor='gray'):
    """
    Create a geographical plot of a dataset with significance markers.

    Parameters:
    ds (xarray.DataArray): Dataset to be plotted.
    ds_p (xarray.DataArray or numpy.ndarray): Significance levels or quantiles.
    levels (list): Contour levels for the plot.
    title (str, optional): Title for the plot. Defaults to None.
    antartica (bool, optional): Whether to include Antarctica in the plot. Defaults to True.
    type (str, optional): Type of significance ('parametric', 'quantile' or 'pvalue'). Defaults to 'parametric'.
        Vedi significance_mask: 'pvalue' per i p-value bilaterali (linregress, ttest, pearson_r_p_value).
    sign (float, optional): Significance level (e.g., 0.95, 0.90). Defaults to 0.95.
    cmap (str, optional): Colormap for the plot. Defaults to 'Reds'.

    Returns:
    None
    """

    # Create figure and axis
    fig = plt.figure(figsize=[16,9],dpi=900)
    ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
    ax.set_facecolor(facecolor)

    # Plot dataset (con la colonna ciclica: niente buco a 0 gradi; la
    # puntinatura sotto usa ds com'e')
    p = _cyclic_lon(ds).plot.contourf(
        ax=ax,
        levels=levels,
        transform=ccrs.PlateCarree(),
        add_labels=False,
        add_colorbar=False,
        extend='both',
        cmap=cmap,
    )
    
    #plot significance markers
    try:
        significance_mask(ds, ds_p, type, sign, ax)
    except Exception as e:
        print(f"Error applying significance mask: {e}")
    
    #add coastlines
    ax.coastlines()

    # Optionally mask Antarctica    
    if not antartica:
        ax.set_ylim([-60,80])
    
    # add separate colorbar
    
    if antartica:
        cb = plt.colorbar(p, ticks=levels, shrink=0.6, extend='both')
    else:
        cb = plt.colorbar(p, ticks=levels, shrink=0.5, extend='both')
    cb.ax.tick_params(labelsize=20)

    #Drow gridlines and adjust labels
    gl = p.axes.gridlines(crs=ccrs.PlateCarree(), draw_labels=True)
    gl.top_labels = False
    gl.right_labels = False
    gl.ylocator = mticker.FixedLocator([-80, -60, -40, -20, 0, 20, 40, 60, 80])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 20, 'color': 'black'}
    gl.ylabel_style = {'size': 20, 'color': 'black'}
    
    # Set plot title    
    ax.set_title(title,fontsize=20)

##################################################################################
def significance_mask(ds, ds_sign, type, sign, ax):
    """
    Plot significance markers on a map based on significance levels.
    La 'x' marca i punti NON significativi (test bilaterale al livello 1 - sign).

    Parameters:
    ds (xarray.DataArray): Dataset to be checked for significance.
    ds_sign (xarray.DataArray or numpy.ndarray): Significance levels or quantiles.
    type (str): Type of significance ('parametric', 'quantile' or 'pvalue').
        'parametric': ds_sign e' una CDF della statistica (es. scipy.stats.f.cdf),
        il punto e' NON significativo se (1 - sign)/2 <= ds_sign <= 1 - (1 - sign)/2.
        NON va usato con un p-value bilaterale: p alti sembrerebbero significativi.
        'quantile': ds_sign sono i quantili della nulla (8 valori, da 0.005 a 0.995),
        il punto e' NON significativo se ds cade dentro l'intervallo.
        'pvalue': ds_sign e' un p-value bilaterale (es. xs.pearson_r_eff_p_value),
        il punto e' NON significativo se p >= 1 - sign.
    sign (float): Significance level (e.g., 0.95, 0.90).
    ax (matplotlib.axes._subplots.AxesSubplot): Matplotlib axis with Cartopy projection.

    Returns:
    None
    """
    try:
        # Define significance thresholds
        if type == 'parametric':
            thresholds = {0.99: (0.005, 0.995), 0.95: (0.025, 0.975), 0.90: (0.05, 0.95), 0.80: (0.10, 0.90)}
            if sign not in thresholds:
                raise ValueError(f"Unsupported significance level: {sign}")
            min_v, max_v = thresholds[sign]
            signific = np.where((ds_sign >= min_v) & (ds_sign <= max_v))

        elif type == 'quantile':
            indices = {0.99: (0, -1), 0.95: (1, -2), 0.90: (2, -3), 0.80: (3, -4)}
            if sign not in indices:
                raise ValueError(f"Unsupported significance level: {sign}")
            min_v, max_v = indices[sign]
            signific = np.where((ds >= ds_sign[min_v, :, :]) & (ds <= ds_sign[max_v, :, :]))

        elif type == 'pvalue':
            signific = np.where(np.asarray(ds_sign) >= round(1 - sign, 10))
#        elif type == 'interval':
#            if sign not in indices:
#                raise ValueError(f"Unsupported significance level: {sign}")
            
        else:
            raise ValueError(f"Unsupported significance type: {type}")

        # Ensure we have longitude and latitude
        if 'lon' not in ds.coords or 'lat' not in ds.coords:
            raise ValueError("Dataset must contain 'lon' and 'lat' coordinates.")

        # Create a boolean mask for significant points
        signific_mask = np.zeros(ds.shape, dtype=bool)
        signific_mask[signific] = True
        # niente x dove il campo e' vuoto (mare, zone mascherate): il p-value
        # puo' esistere anche li' (es. trend della cover di Fig. 2, nascosto sul
        # mare con land_seas_mask solo nel campo e non nel p-value)
        signific_mask &= np.isfinite(np.asarray(ds, dtype=float))

        # Create a meshgrid of longitude and latitude values
        lons, lats = np.meshgrid(ds.lon, ds.lat)

        # Subsample the data to reduce points for plotting
        lat_subsample_step = 2  # Example: keep every nth latitude
        lon_subsample_step = 2  # Example: keep every nrd longitude

        # Subsample indices for latitude and longitude
        lat_indices = np.arange(len(ds.lat))[::lat_subsample_step]
        lon_indices = np.arange(len(ds.lon))[::lon_subsample_step]

        # Get the subsampled meshgrid of lons and lats
        lons_subsampled, lats_subsampled = np.meshgrid(ds.lon[lon_indices], ds.lat[lat_indices])

        # Flatten the subsampled meshgrid for easier indexing
        lons_flat = lons_subsampled.flatten()
        lats_flat = lats_subsampled.flatten()

        # Identify the significant points within the subsampled grid
        significant_points = []
        for i in range(len(lons_flat)):
            lon_idx = np.where(ds.lon == lons_flat[i])[0][0]
            logging.info(f"lon_ids = {lon_idx}")
            lat_idx = np.where(ds.lat == lats_flat[i])[0][0]
            logging.info(f"lat_ids = {lat_idx}")
            if signific_mask[lat_idx, lon_idx]:
                significant_points.append((lons_flat[i], lats_flat[i]))
        
        # If there are significant points, unpack and plot them
        if significant_points:
            lons_significant, lats_significant = zip(*significant_points)
            ax.scatter(lons_significant, lats_significant, marker='x', 
                       s=7, c='k', alpha=0.3, transform=ccrs.PlateCarree(), linewidths=1)

    except Exception as e:
        print(f"Error in significance_mask: {e}")

###################################################################################

def lr_plot(ds_x, ds_y, y_pred, p, r, title=None):
    """
    Plots a scatter plot of observed data with a prediction line, 
    and optionally annotates the points with years if time data is available.
    """

    # Create figure
    fig = plt.figure(figsize=[12, 12], dpi=600)
    ax = fig.add_subplot(111)
    
    # Scatter plot
    ax.scatter(ds_x, ds_y, label="Observed Data", c='blue', alpha=0.7)
    
    # Prediction line
    ax.plot(ds_x, y_pred, color='red',
            label=f"Prediction Line (p={p:.2f}, r={r:.2f})",
            linewidth=2)
    
    # Annotate with years if 'time' is available
    if hasattr(ds_x, 'time'):
        try:
            time_values = ds_x.time.values
            time_years = [pd.to_datetime(t).year for t in time_values]
            for i, year in enumerate(time_years):
                ax.annotate(year, (ds_x[i], ds_y[i]),
                            fontsize=12, color='black')
        except Exception as e:
            print(f"Error annotating years: {e}")
    
    # Set axis limits
    ax.set_xlim(-1, 2)
    ax.set_ylim(-1, 2)
    ax.set_aspect('equal')
    
    # Labels and title
    ax.set_title(title if title else "Linear Regression Plot", fontsize=22)
    ax.set_xlabel('Albedo', fontsize=20)
    ax.set_ylabel('T2m', fontsize=20)
    
    # Increase tick label size
    ax.tick_params(axis='both', labelsize=16)
    
    # Add grid
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Add legend (fixed missing comma)
    ax.legend(fontsize=18, loc='lower right')
    
    # Show the plot
    plt.tight_layout()


#########################################################################################
from matplotlib.gridspec import GridSpec

def triple_figure(img1, img2, img3, title):
    # Crea la figura con dimensioni più grandi
    fig = plt.figure(figsize=(10, 8))

    # Definisci il layout: 2 righe, 2 colonne, con GridSpec
    gs = GridSpec(3, 2)
    gs.update(wspace=0.05, hspace=0.0)  # Riduci lo spazio orizzontale e verticale

    # Aggiungi i pannelli in alto
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Aggiungi il pannello in basso centrato (occupando entrambe le colonne)
    ax3 = fig.add_subplot(gs[1, :])

    # Mostra le immagini
    ax1.imshow(img1)
    ax1.axis('off')

    ax2.imshow(img2)
    ax2.axis('off')

    ax3.imshow(img3)
    ax3.axis('off')

    # Sistema il layout
    #plt.tight_layout()
    plt.savefig(title, dpi=600, bbox_inches = 'tight')