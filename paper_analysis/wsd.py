"""
Analysis library for the water-in-ball vibration damper experiment.

Every function here operates on the real recordings in ``data/`` (USB-205 DAQ
CSV exports). The pipeline is:

    build_inventory()      -> one row per CSV, with header metadata
    assign_sweeps()        -> map chronological sweeps to shaker current levels
    analyse_recording()    -> sensor update rate, drive amplitude + uncertainty, QC
    response_table()       -> tidy table of drive-frequency response amplitudes
    water_effect_table()   -> wet/dry and half/full response ratios

Measurement-chain facts established from the data (see the notebook, Section 2):

* The DAQ samples at 1000 S/s, but the displacement sensor output is a
  zero-order-hold staircase that only updates every ~16.5 ms (f_u ~ 60.6 Hz).
  The effective Nyquist frequency is therefore f_u/2 ~ 30.3 Hz, not 500 Hz.
* Consequently the waveform shape above ~f_u/4 is dominated by the staircase,
  and 40 Hz drives are aliased to f_u - 40 ~ 20.6 Hz. Harmonic / "waveform
  distortion" metrics computed on the 1 kHz stream are sensor artefacts.
* The amplitude of a sinusoid at a *known* drive frequency is still
  identifiable from the true (decimated) sensor samples, which is what
  ``fit_drive_amplitude`` does.
* The sensor gain is not calibrated and depends on its operating point (mean
  output voltage). Fill states are therefore compared under an assumed gain
  law, gain proportional to (mean voltage)**p, for p = 0, 1 and 2.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------
# Physical constants (water at ~20 C)
# ----------------------------------------------------------------------------
RHO_WATER = 998.2        # kg/m^3
NU_WATER = 1.004e-6      # m^2/s, kinematic viscosity
SIGMA_WATER = 0.0728     # N/m, surface tension (air-water)
G = 9.81                 # m/s^2

# First lateral (m = 1) sloshing eigenvalue lambda = omega^2 R / g of a
# half-filled sphere: 1.5602 (McIver 1989, J. Fluid Mech. 201, 243-257).
# It applies to horizontal excitation and ignores surface tension.
SLOSH_LAMBDA_HALF_SPHERE = 1.56

LEVEL_LABELS = ['1A', '2A', '4A']
LEVEL_CURRENT = {'1A': 1.0, '2A': 2.0, '4A': 4.0}

ADC_LSB = 20.0 / 4096    # USB-205: 12-bit over +/-10 V -> 4.88 mV


# ----------------------------------------------------------------------------
# Loading and inventory
# ----------------------------------------------------------------------------
def read_recording(path):
    """Read one USB-205 CSV export: 6 header lines, then Sample, Date/Time, AI0 (V)."""
    header = {}
    with open(path, encoding='utf-8-sig') as fh:
        for _ in range(6):
            key, value = fh.readline().strip().strip('"').split(': ', 1)
            header[key] = value
    df = pd.read_csv(path, skiprows=6)
    v = df.iloc[:, 2].to_numpy(dtype=float)
    fs = float(header['Scan Rate'])
    start = datetime.strptime(header['Start Time'], '%Y-%m-%d %I:%M:%S.%f %p')
    if int(header['Sample Count']) != len(v):
        raise ValueError(f'{path}: header says {header["Sample Count"]} samples, file has {len(v)}')
    return {'v': v, 'fs': fs, 'start': start, 'device': header['Device'],
            'serial': header['Serial Number'], 'path': path}


def build_inventory(data_root):
    """
    Scan ``data_root/<size> mm/<size> mm <fill>/<f> Hz/<date folder>/*.csv``.

    The recording start time is taken from the CSV header (millisecond
    resolution), not from the folder name, so folder suffixes such as
    ``"noisy"`` do not break ordering.
    """
    pattern = os.path.join(data_root, '*', '*', '*', '*', '*.csv')
    rows = []
    for path in sorted(glob.glob(pattern)):
        size_dir, fill_dir, freq_dir, date_dir = path.split(os.sep)[-5:-1]
        rec = read_recording(path)
        rows.append({
            'size_mm': float(size_dir.split()[0]),
            'fill': fill_dir.split()[-1],
            'f_nom': float(freq_dir.split()[0]),
            'folder': date_dir,
            'note': re.sub(r'^\d{4}-\d{2}-\d{2} \d{1,2}-\d{2} [AP]M\s*', '', date_dir),
            'start': rec['start'],
            'fs': rec['fs'],
            'n_samples': len(rec['v']),
            'duration_s': len(rec['v']) / rec['fs'],
            'device': rec['device'],
            'serial': rec['serial'],
            'md5': hashlib.md5(open(path, 'rb').read()).hexdigest(),
            'path': path,
        })
    inv = pd.DataFrame(rows)
    # A byte-identical file in two folders cannot be both conditions: keep the
    # copy whose folder frequency matches the signal (checked later), flag all.
    inv['duplicate'] = inv.duplicated('md5', keep=False)
    inv['fill'] = pd.Categorical(inv['fill'], ['dry', 'half', 'full'], ordered=True)
    return inv.sort_values(['size_mm', 'fill', 'start']).reset_index(drop=True)


def assign_sweeps(inv, exclude=None, retest_gap_hours=2.0):
    """
    Assign each recording to a frequency sweep and a shaker current level.

    Protocol inferred from the timestamps: for each (ball size, fill) the
    operator stepped through the frequency list three times; each pass was
    run at one shaker current (1 A, then 2 A, then 4 A). A new sweep starts
    when a frequency already recorded in the current sweep comes up again
    (the order within a sweep is not always ascending, e.g. 100 mm dry ran
    40 Hz before 30 Hz in its second pass).

    ``exclude`` is a boolean mask of recordings to leave out of the
    assignment (e.g. duplicated files); they get level NaN. Recordings made
    more than ``retest_gap_hours`` after the previous one in the same group
    are flagged as retests from a different session.
    """
    inv = inv.copy()
    inv['sweep'] = np.nan
    inv['retest'] = False
    mask = np.zeros(len(inv), bool) if exclude is None else np.asarray(exclude)
    for _, g in inv[~mask].groupby(['size_mm', 'fill'], observed=True):
        g = g.sort_values('start')
        sweep, seen, prev_t = 1, set(), None
        for idx, r in g.iterrows():
            if r.f_nom in seen:
                sweep, seen = sweep + 1, set()
            seen.add(r.f_nom)
            inv.loc[idx, 'sweep'] = sweep
            if prev_t is not None and (r.start - prev_t).total_seconds() > retest_gap_hours * 3600:
                inv.loc[idx, 'retest'] = True
            prev_t = r.start
    inv['level'] = inv['sweep'].map(
        lambda s: LEVEL_LABELS[int(s) - 1] if s == s and 1 <= s <= 3 else (np.nan if s != s else f'extra{int(s)}'))
    inv['current_A'] = inv['level'].map(LEVEL_CURRENT)
    return inv


# ----------------------------------------------------------------------------
# Sensor characterisation
# ----------------------------------------------------------------------------
def _zoom_spectrum(x, fs, n_fft=1 << 20):
    w = np.hanning(len(x))
    X = np.fft.rfft((x - x.mean()) * w, n_fft) * 2 / w.sum()
    return np.fft.rfftfreq(n_fft, 1 / fs), np.abs(X)


def estimate_update_rate(v, fs, f_drive, search=(55.0, 66.0)):
    """
    Estimate the sensor update rate f_u from the zero-order-hold images.

    A staircase-held sinusoid at f_d has image lines at f_u - f_d and
    f_u + f_d. We pick the f_u in ``search`` that maximises the summed
    spectral magnitude at both image positions.
    """
    freqs, X = _zoom_spectrum(v, fs)
    df = freqs[1] - freqs[0]
    cand = np.arange(search[0], search[1], df)
    lo = np.interp(cand - f_drive, freqs, X)
    hi = np.interp(cand + f_drive, freqs, X)
    return float(cand[np.argmax(lo + hi)])


def step_intervals(v, threshold=2.5 * ADC_LSB):
    """Sample indices where the held sensor value changes by more than ``threshold``."""
    return np.flatnonzero(np.abs(np.diff(v)) > threshold) + 1


def decimate_to_updates(v, fs, f_u):
    """
    Recover the true sensor samples from the 1 kHz staircase.

    The update grid t_k = phi + k/f_u is aligned to the observed step
    instants (circular mean of step times modulo the update period). Each
    held value is read at the middle of its hold interval. Returns
    (t_k, x_k) with t_k on the update grid; any constant sensor latency is a
    pure phase offset and does not affect amplitude estimates.
    """
    T = 1.0 / f_u
    steps = step_intervals(v) / fs
    if len(steps) < 10:
        raise ValueError('too few sensor updates detected')
    ang = 2 * np.pi * (steps % T) / T
    phi = (np.angle(np.mean(np.exp(1j * ang))) % (2 * np.pi)) * T / (2 * np.pi)
    t_end = (len(v) - 1) / fs
    k = np.arange(int(np.ceil((0 - phi) / T)), int(np.floor((t_end - phi - T) / T)) + 1)
    t_k = phi + k * T
    idx = np.clip(np.round((t_k + T / 2) * fs).astype(int), 0, len(v) - 1)
    return t_k, v[idx]


# ----------------------------------------------------------------------------
# Drive-frequency amplitude estimation
# ----------------------------------------------------------------------------
def _ls_sinusoid(t, x, f):
    """Least-squares fit x = c0 + c1 t + a cos(2 pi f t) + b sin(2 pi f t)."""
    tc = t - t.mean()
    A = np.column_stack([np.ones_like(t), tc, np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)])
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    resid = x - A @ coef
    return np.hypot(coef[2], coef[3]), np.arctan2(-coef[3], coef[2]), resid, np.linalg.cond(A)


def fit_drive_amplitude(t, x, f_drive, n_blocks=5):
    """
    Amplitude of the drive-frequency component with delete-one-block jackknife
    standard error (blocks are contiguous in time, so slow drifts and the
    near-Nyquist beat are accounted for in the error).
    """
    amp, phase, resid, cond = _ls_sinusoid(t, x, f_drive)
    edges = np.linspace(t[0], t[-1] + 1e-9, n_blocks + 1)
    block = np.digitize(t, edges) - 1
    jk = np.array([_ls_sinusoid(t[block != b], x[block != b], f_drive)[0] for b in range(n_blocks)])
    se = np.sqrt((n_blocks - 1) / n_blocks * np.sum((jk - jk.mean()) ** 2))
    fund_var = amp ** 2 / 2
    return {'amp': amp, 'amp_se': se, 'phase': phase, 'cond': cond,
            'fund_frac': fund_var / (fund_var + resid.var()), 'resid_rms': resid.std()}


def staircase_lockin(v, fs, f_drive, trim_s=0.5):
    """Plain lock-in amplitude on the 1 kHz staircase (includes ZOH attenuation)."""
    n = int(trim_s * fs)
    x = v[n:len(v) - n]
    t = (np.arange(len(x)) + n) / fs
    return _ls_sinusoid(t, x, f_drive)[0]


def zoh_gain(f, f_u):
    """|H_ZOH| = |sinc(f / f_u)|: attenuation of a held signal relative to its samples."""
    return np.abs(np.sinc(f / f_u))


def nyquist_regime(f, f_u):
    r = f / f_u
    if r < 0.42:
        return 'resolved'
    if r < 0.5:
        return 'near-Nyquist'
    return 'aliased'


def check_drive_frequency(t_k, x_k, f_nom, f_u, min_ratio=0.5):
    """
    Confirm the nominal drive frequency is actually present: the fitted
    amplitude at f_nom must be at least ``min_ratio`` of the largest fitted
    amplitude over 2 Hz .. f_u/2 (at the sensor sample instants, a drive above
    Nyquist and its alias are the same line, so both are treated as 'self').
    """
    a_nom = _ls_sinusoid(t_k, x_k, f_nom)[0]
    grid = np.arange(2.0, f_u / 2, 0.02)
    a_grid = np.array([_ls_sinusoid(t_k, x_k, f)[0] for f in grid])
    alias = abs(f_u - f_nom) if f_nom > f_u / 2 else f_nom
    other = np.abs(grid - alias) > 0.3
    f_other = grid[other][np.argmax(a_grid[other])]
    a_other = a_grid[other].max()
    return {'a_nom_over_other': a_nom / a_other, 'f_strongest_other': f_other,
            'drive_ok': a_nom >= min_ratio * a_other}


def analyse_recording(path, f_nom, trim_s=0.5):
    """Full per-recording analysis. Returns a flat dict of results."""
    rec = read_recording(path)
    v, fs = rec['v'], rec['fs']
    f_u = estimate_update_rate(v, fs, f_nom)
    t_k, x_k = decimate_to_updates(v, fs, f_u)
    keep = (t_k > trim_s) & (t_k < t_k[-1] - trim_s)
    t_k, x_k = t_k[keep], x_k[keep]
    fit = fit_drive_amplitude(t_k, x_k, f_nom)
    chk = check_drive_frequency(t_k, x_k, f_nom, f_u)
    iv = np.diff(step_intervals(v))
    # Second harmonic at the true sample instants (only meaningful below f_u/2)
    h2 = _ls_sinusoid(t_k, x_k, 2 * f_nom)[0] / fit['amp'] if 2 * f_nom < 0.42 * f_u else np.nan
    return {
        'f_u': f_u,
        'n_updates': len(t_k),
        'hold_16_17_frac': np.mean((iv == 16) | (iv == 17)),
        'regime': nyquist_regime(f_nom, f_u),
        'amp_V': fit['amp'],
        'amp_se_V': fit['amp_se'],
        'phase_rad': fit['phase'],
        'fund_frac': fit['fund_frac'],
        'h2_over_h1': h2,
        'resid_rms_V': fit['resid_rms'],
        'design_cond': fit['cond'],
        'amp_staircase_V': staircase_lockin(v, fs, f_nom, trim_s),
        'dc_V': float(np.mean(v)),
        'v_min': float(v.min()),
        'v_max': float(v.max()),
        **chk,
    }


# ----------------------------------------------------------------------------
# Ball / water geometry and dimensionless groups
# ----------------------------------------------------------------------------
def inner_radius_m(size_mm, wall_mm):
    return (size_mm / 2 - wall_mm) / 1000.0


def water_mass_kg(size_mm, fill, wall_mm):
    R = inner_radius_m(size_mm, wall_mm)
    frac = {'dry': 0.0, 'half': 0.5, 'full': 1.0}[fill]
    return frac * RHO_WATER * 4 / 3 * np.pi * R ** 3


def slosh_frequency_hz(size_mm, wall_mm, lam=SLOSH_LAMBDA_HALF_SPHERE):
    """First lateral sloshing frequency of a half-filled sphere, f1 = sqrt(lam g / R) / 2 pi."""
    R = inner_radius_m(size_mm, wall_mm)
    return np.sqrt(lam * G / R) / (2 * np.pi)


def bond_number(size_mm, wall_mm):
    """Bo = rho g R^2 / sigma; Bo < ~10 means capillarity modifies sloshing."""
    R = inner_radius_m(size_mm, wall_mm)
    return RHO_WATER * G * R ** 2 / SIGMA_WATER


def stokes_layer_mm(f_hz):
    """Oscillatory viscous boundary-layer thickness delta = sqrt(2 nu / omega)."""
    return np.sqrt(2 * NU_WATER / (2 * np.pi * f_hz)) * 1000


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
GAIN_EXPONENTS = (0, 1, 2)


def response_table(inv, results):
    """Join inventory + per-recording results; one row per recording."""
    df = inv.join(pd.DataFrame(results, index=inv.index))
    df['rel_se'] = df['amp_se_V'] / df['amp_V']
    return df


def water_effect_table(resp, numerator, denominator, gain_exponent=0):
    """
    Matched ratios at equal (size, frequency, current level).

    The compared quantity is A / Vbar**p, with A the drive-frequency amplitude,
    Vbar the mean sensor voltage and p = ``gain_exponent``. p = 0 is the raw
    amplitude ratio; p = 1 is exact if the sensor output scales by a common
    factor between set-ups; p = 2 is exact for a sensor whose output is
    inversely proportional to distance. Only QC-passed recordings are matched.
    """
    key = ['size_mm', 'f_nom', 'level']
    cols = key + ['amp_V', 'amp_se_V', 'regime', 'dc_V', 'start']
    num = resp[(resp.fill == numerator) & resp.use][cols]
    den = resp[(resp.fill == denominator) & resp.use][cols]
    m = num.merge(den, on=key, suffixes=('_n', '_d'))
    m['log_amp_ratio'] = np.log(m.amp_V_n / m.amp_V_d)
    m['log_dc_ratio'] = np.log(m.dc_V_n / m.dc_V_d)
    m['log_ratio'] = m.log_amp_ratio - gain_exponent * m.log_dc_ratio
    m['log_ratio_se'] = np.sqrt((m.amp_se_V_n / m.amp_V_n) ** 2 + (m.amp_se_V_d / m.amp_V_d) ** 2)
    m['ratio'] = np.exp(m.log_ratio)
    m['gain_exp'] = gain_exponent
    m['regime'] = m['regime_n']
    m['delta_dc_V'] = m['dc_V_n'] - m['dc_V_d']
    m['hours_apart'] = (m['start_n'] - m['start_d']).dt.total_seconds() / 3600
    m['comparison'] = f'{numerator}/{denominator}'
    return m.drop(columns=['regime_n', 'regime_d'])


def _mean_t_interval(x, conf=0.95):
    """Mean, standard error and t-interval half-width of a small sample."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return x.mean(), np.nan, np.nan
    se = x.std(ddof=1) / np.sqrt(n)
    return x.mean(), se, stats.t.ppf(0.5 + conf / 2, n - 1) * se


def combine_levels(ratios):
    """
    Combine the current levels at each (size, frequency).

    The scatter between levels is an order of magnitude larger than the
    within-recording error (Birge ratio >> 1), so the levels are treated as
    equally weighted replicates: unweighted mean of the log ratios with a
    Student-t interval on n - 1 degrees of freedom. The Birge ratio is kept
    as a diagnostic.
    """
    rows = []
    for (p, comp, size, f), g in ratios.groupby(['gain_exp', 'comparison', 'size_mm', 'f_nom']):
        mu, se, half = _mean_t_interval(g.log_ratio)
        n = len(g)
        w = 1 / g.log_ratio_se ** 2
        mu_w = np.sum(w * g.log_ratio) / w.sum()
        birge = np.sqrt(np.sum(w * (g.log_ratio - mu_w) ** 2) / (n - 1)) if n > 1 else np.nan
        rows.append({'gain_exp': p, 'comparison': comp, 'size_mm': size, 'f_nom': f, 'n_levels': n,
                     'regime': g.regime.iloc[0], 'log_ratio': mu, 'log_ratio_se': se,
                     'ratio': np.exp(mu), 'ratio_lo': np.exp(mu - half), 'ratio_hi': np.exp(mu + half),
                     'level_sd': g.log_ratio.std(ddof=1) if n > 1 else np.nan, 'birge': birge})
    return pd.DataFrame(rows)


def pooled_effect(ratios):
    """
    Effect pooled over sphere sizes.

    Each sphere was set up once per fill state, so the independent unit is the
    sphere, not the recording: the estimate is the mean of the per-size mean
    log ratios, with a Student-t interval over sizes.
    """
    per_size = ratios.groupby('size_mm').log_ratio.mean()
    mu, se, half = _mean_t_interval(per_size)
    pc = lambda v: 100 * (np.exp(v) - 1)
    return {'n_pairs': len(ratios), 'n_sizes': len(per_size), 'effect_pct': pc(mu),
            'lo_pct': pc(mu - half), 'hi_pct': pc(mu + half)}


def control_referenced_effect(ratios, control_size):
    """
    Effect relative to a control sphere whose water content is negligible.

    The control's own between-session change is subtracted from every other
    size before pooling, which removes a session effect common to all sizes.
    """
    per_size = ratios.groupby('size_mm').log_ratio.mean()
    rel = (per_size - per_size[control_size]).drop(control_size)
    mu, se, half = _mean_t_interval(rel)
    pc = lambda v: 100 * (np.exp(v) - 1)
    return {'n_pairs': int((ratios.size_mm != control_size).sum()), 'n_sizes': len(rel),
            'effect_pct': pc(mu), 'lo_pct': pc(mu - half), 'hi_pct': pc(mu + half)}


def nulling_exponent(ratios):
    """Gain exponent p for which the mean log ratio of ``ratios`` (computed with p = 0) vanishes."""
    return ratios.log_amp_ratio.mean() / ratios.log_dc_ratio.mean()
