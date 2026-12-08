#!/usr/bin/env python3
"""
Generate the research paper from the analysis outputs.

    python make_paper.py                 # tables/ + figures/ -> paper/paper.tex -> paper/paper.pdf
    python make_paper.py --run-analysis  # re-execute Paper_Analysis.ipynb on the raw data first
    python make_paper.py --no-pdf        # write paper.tex only

Every number in the manuscript is computed here from the CSV tables that
``Paper_Analysis.ipynb`` writes from the raw recordings; nothing is typed in.
Facts that are not in the data (apparatus, authors) come from
``paper_config.toml`` and show up as red placeholders until they are filled in.

The prose in ``paper/template.tex`` makes qualitative statements ("half and full
differ by a few per cent", "the wet/dry effect size is not established").
``check_claims`` tests each of them against the current numbers and the script
fails if one no longer holds, so the text cannot silently drift from the data.
"""
from __future__ import annotations

import argparse
import datetime
import os
import shutil
import subprocess
import sys
import tomllib

import jinja2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAB_DIR = os.path.join(HERE, 'tables')
FIG_DIR = os.path.join(HERE, 'figures')
PAPER_DIR = os.path.join(HERE, 'paper')
NOTEBOOK = os.path.join(HERE, 'Paper_Analysis.ipynb')
CONFIG = os.path.join(HERE, 'paper_config.toml')

FIGURES = ['fig1_timeline', 'fig2_sensor', 'fig3_frequency_response',
           'fig4_linearity', 'fig5_dc_confound', 'fig6_water_effect']
TABLES = ['per_recording_results', 'matched_ratios', 'level_combined_ratios',
          'headline_effects', 'dc_confound', 'dimensionless_groups']
COMPARISONS = ['half/full', 'half/dry', 'full/dry']
ESTIMATORS = ['p=0', 'p=1', 'p=2', 'control-referenced']
WET_DRY = ['half/dry', 'full/dry']


# ----------------------------------------------------------------------------
# LaTeX formatting helpers
# ----------------------------------------------------------------------------
def tex_escape(text):
    for a, b in [('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('$', r'\$'),
                 ('#', r'\#'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}')]:
        text = text.replace(a, b)
    return text


def fmt(x, nd=2):
    """Fixed-point number for running text; proper minus sign."""
    s = f'{x:.{nd}f}'
    return f'${s}$' if s.startswith('-') else s


def n(x, nd=2):
    """Plain fixed-point number (for use inside math mode or for values known to be positive)."""
    return f'{x:.{nd}f}'


def signed(x, nd=1):
    return f'${x:+.{nd}f}$'


def pct(x, nd=1):
    return f'${x:+.{nd}f}\\,\\%$'


def ci(lo, hi, nd=1):
    return f'[${lo:+.{nd}f}$, ${hi:+.{nd}f}$]'


def sci(x):
    """p-value style: 7e-09 -> 7 x 10^-9; ordinary numbers stay fixed-point."""
    if x >= 0.001:
        return f'{x:.3f}'
    mant, exp = f'{x:.0e}'.split('e')
    return f'${mant}\\times10^{{{int(exp)}}}$'


def size_label(s):
    return f'{s:g}'


def count_word(k):
    words = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
    return words[k] if 0 <= k <= 10 else str(k)


def join_and(items):
    items = list(items)
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
def run_analysis():
    print('Executing Paper_Analysis.ipynb on the raw recordings ...')
    subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute',
                    '--inplace', '--ExecutePreprocessor.timeout=1800', NOTEBOOK], check=True, cwd=HERE)


def load_tables():
    missing = [t for t in TABLES if not os.path.exists(os.path.join(TAB_DIR, f'{t}.csv'))]
    missing += [f for f in FIGURES if not os.path.exists(os.path.join(FIG_DIR, f'{f}.pdf'))]
    if missing:
        sys.exit(f'Missing analysis outputs: {missing}\nRun: python make_paper.py --run-analysis')
    T = {t: pd.read_csv(os.path.join(TAB_DIR, f'{t}.csv')) for t in TABLES}
    rec = T['per_recording_results']
    rec['start'] = pd.to_datetime(rec['start'])
    rec['note'] = rec['note'].fillna('')
    return T


class Placeholders:
    """Config values that are still empty become red \\todo{} markers and are counted."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.missing = []

    def get(self, section, key, hint):
        value = self.cfg.get(section, {}).get(key, '') if section else self.cfg.get(key, '')
        if isinstance(value, list):
            value = join_and(value) if value else ''
        value = str(value).strip()
        if value:
            return tex_escape(value)
        self.missing.append(f'{section + "." if section else ""}{key}')
        return f'\\todo{{{hint}}}'


# ----------------------------------------------------------------------------
# Numbers quoted in the text
# ----------------------------------------------------------------------------
def compute_facts(T):
    rec, rat, comb = T['per_recording_results'], T['matched_ratios'], T['level_combined_ratios']
    head, conf, geo = T['headline_effects'], T['dc_confound'], T['dimensionless_groups']
    use = rec[rec.use]
    res = use[use.regime == 'resolved']
    F = {}

    # Data set
    print(f'Loaded {len(rec)} per-recording results from tables/per_recording_results.csv')
    print(f'  recorded {rec.start.min()} to {rec.start.max()}, scan rate(s) {sorted(rec.fs.unique())} S/s')
    F['n_rec'], F['n_used'] = len(rec), len(use)
    F['fs'] = rec.fs.iloc[0]
    F['dur_med'], F['dur_min'], F['dur_max'] = rec.duration_s.median(), rec.duration_s.min(), rec.duration_s.max()
    d0, d1 = rec.start.min(), rec.start.max()
    F['dates'] = f'{d0.day}--{d1.day} {d1.strftime("%B %Y")}' if d0.month == d1.month else \
        f'{d0.strftime("%d %B")} -- {d1.strftime("%d %B %Y")}'
    F['sizes'] = join_and([size_label(s) for s in sorted(rec.size_mm.unique())])
    F['n_sizes'] = count_word(rec.size_mm.nunique())
    F['n_setups'] = rec.groupby(['size_mm', 'fill']).ngroups
    F['f_min'], F['f_max'] = rec.f_nom.min(), rec.f_nom.max()

    # Sensor
    F['fu'], F['fu_q25'], F['fu_q75'] = use.f_u.median(), use.f_u.quantile(.25), use.f_u.quantile(.75)
    F['fu_min'], F['fu_max'] = use.f_u.min(), use.f_u.max()
    order = use.sort_values('start')
    gap_min = order.start.diff().dt.total_seconds() / 60
    cold = order[(gap_min > 30) | gap_min.isna()]
    F['n_cold'], F['fu_cold'] = len(cold), cold.f_u.median()
    F['nyq'] = F['fu'] / 2
    F['hold_ms'] = 1000 / F['fu']
    F['alias40'] = F['fu'] - 40
    F['beat30'] = abs(F['fu'] - 60)
    F['n_resolved'], F['n_near'], F['n_alias'] = [(use.regime == r).sum() for r in ('resolved', 'near-Nyquist', 'aliased')]
    F['res_fmin'], F['res_fmax'] = res.f_nom.min(), res.f_nom.max()
    zoh = use.amp_staircase_V / use.amp_V - np.abs(np.sinc(use.f_nom / use.f_u))
    F['zoh_med'], F['zoh_max'] = zoh.abs().median(), zoh.abs().max()
    F['zoh_max_f'] = use.f_nom[zoh.abs().idxmax()]
    F['zoh40'] = np.abs(np.sinc(40 / F['fu']))
    F['fund_med'], F['fund_q10'] = res.fund_frac.median(), res.fund_frac.quantile(.10)
    h2 = use.h2_over_h1.dropna()
    F['h2_med'], F['h2_fmax'] = h2.median(), use.f_nom[h2.index].max()
    F['h2_fill'] = use.loc[h2.index].groupby('fill').h2_over_h1.median().to_dict()
    F['relse_med'] = 100 * (use.amp_se_V / use.amp_V).median()

    # Drive level: pass order and saturation
    trip = use.pivot_table(index=['size_mm', 'fill', 'f_nom'], columns='level', values='amp_V').dropna()
    F['n_trip'] = len(trip)
    F['mono_pct'] = 100 * ((trip['1A'] < trip['2A']) & (trip['2A'] < trip['4A'])).mean()
    f_idx = trip.index.get_level_values('f_nom')
    resolved = f_idx <= F['res_fmax']
    r2, r4 = trip['2A'] / trip['1A'], trip['4A'] / trip['1A']
    F['n_lin'] = int(resolved.sum())
    F['r2'], F['r2_q25'], F['r2_q75'] = r2[resolved].median(), r2[resolved].quantile(.25), r2[resolved].quantile(.75)
    F['r4'], F['r4_q25'], F['r4_q75'] = r4[resolved].median(), r4[resolved].quantile(.25), r4[resolved].quantile(.75)
    fill = trip.index.get_level_values('fill')
    F['r4_dry'], F['r4_wet'] = r4[resolved & (fill == 'dry')].median(), r4[resolved & (fill != 'dry')].median()
    F['r2_30'], F['r4_30'] = r2[f_idx == 30].median(), r4[f_idx == 30].median()
    F['r2_40'], F['r4_40'] = r2[f_idx == 40].median(), r4[f_idx == 40].median()
    steps = pd.DataFrame({'ratio': pd.concat([trip['2A'] / trip['1A'], trip['4A'] / trip['2A']]),
                          'reached': pd.concat([trip['2A'], trip['4A']]) * 1000})
    F['step_small'] = steps.ratio[steps.reached < 100].median()
    F['step_large'] = steps.ratio[steps.reached > 180].median()
    above = trip[resolved & (r4 > 4)].reset_index()
    F['n_r4_above'] = len(above)
    F['r4_above_f'] = join_and([f'{f:g}' for f in sorted(above.f_nom.unique())]) if len(above) else ''
    F['r4_above_sizes'] = join_and([size_label(x) for x in sorted(above.size_mm.unique())]) if len(above) else ''
    F['r4_above_max'] = r4[resolved].max()

    # Sessions and operating point
    F['dc'] = {f: use[use.fill == f].dc_V.mean() for f in ('dry', 'half', 'full')}
    raw = rat[rat.gain_exp == 0]
    gap = raw.groupby(['comparison', 'size_mm']).hours_apart.apply(lambda h: h.abs().median()).unstack(0)
    F['hf_gap_min'] = 60 * gap['half/full'].median()
    next_day = gap.index[gap['half/dry'] > 12]
    same_day = gap.index[gap['half/dry'] <= 12]
    F['next_day_sizes'] = join_and([size_label(s) for s in next_day]) if len(next_day) else ''
    F['same_day_sizes'] = join_and([size_label(s) for s in same_day]) if len(same_day) else ''
    F['same_day_gap_h'] = (gap.loc[same_day, 'half/dry'].min(), gap.loc[same_day, 'half/dry'].max()) if len(same_day) else (0, 0)
    F['dry_always_first'] = bool((raw[raw.comparison.isin(WET_DRY)].hours_apart > 0).all())
    dev = use.dc_V - use.groupby(['size_mm', 'fill', 'level']).dc_V.transform('median')
    jumps = use[dev.abs() > 0.2]
    F['n_jumps'], F['jump_max'] = len(jumps), dev.abs().max()
    F['jump_sizes'] = join_and([size_label(s) for s in sorted(jumps.size_mm.unique())]) if len(jumps) else ''

    # Confound, control sphere, headline effects
    F['conf'] = {r.comparison: r for r in conf.itertuples()}
    F['ctrl_size'] = geo.size_mm.min()
    F['ctrl_mass_g'] = geo.set_index('size_mm').m_water_full_g[F['ctrl_size']]
    F['ctrl_change'] = [F['conf'][c].control_change_pct for c in WET_DRY]
    F['ctrl_p'] = np.mean([F['conf'][c].control_nulling_exponent for c in WET_DRY])
    F['head'] = {c: {e: {r.levels: r for r in head[(head.comparison == c) & (head.estimator == e)].itertuples()}
                     for e in ESTIMATORS} for c in COMPARISONS}
    eff = lambda c, e, lv='all': F['head'][c][e][lv].effect_pct
    F['hf'] = sorted(eff('half/full', e) for e in ESTIMATORS[:3])
    F['wd_p0'] = sorted(eff(c, 'p=0') for c in WET_DRY)
    F['wd_p1'] = sorted(eff(c, 'p=1') for c in WET_DRY)
    F['wd_p2'] = sorted(eff(c, 'p=2') for c in WET_DRY)
    F['wd_ctrl'] = sorted(eff(c, 'control-referenced') for c in WET_DRY)
    allwd = [eff(c, e, lv) for c in WET_DRY for e in ESTIMATORS[:3] for lv in ('all', '1A+2A')]
    shift = [eff(c, e, '1A+2A') - eff(c, e) for c in WET_DRY for e in ESTIMATORS[:3]]
    F['wd_shift'] = (min(shift), max(shift))
    F['wd_min'], F['wd_max'] = min(allwd), max(allwd)

    # Reproducibility between current levels
    c0 = comb[(comb.regime == 'resolved') & (comb.gain_exp == 0)]
    F['level_sd'] = (100 * c0.groupby('comparison').level_sd.median()).to_dict()
    F['birge'] = c0.groupby('comparison').birge.median().to_dict()

    # Per-size mean effects in the resolved band
    rr = rat[rat.regime == 'resolved']
    F['per_size'] = rr.groupby(['gain_exp', 'comparison', 'size_mm']).log_ratio.mean().apply(lambda v: 100 * (np.exp(v) - 1))
    hf_sd = rr[(rr.gain_exp == 0) & (rr.comparison == 'half/full')].groupby('size_mm').log_ratio.std()
    F['hf_sd_min'], F['hf_sd_max'] = 100 * hf_sd.min(), 100 * hf_sd.max()
    F['hf_sd_max_size'] = hf_sd.idxmax()

    # Individual size-frequency cells
    cr = comb[(comb.regime == 'resolved') & comb.comparison.isin(WET_DRY)]
    wide = cr.pivot_table(index=['comparison', 'size_mm', 'f_nom'], columns='gain_exp', values=['ratio_lo', 'ratio_hi'])
    robust = (wide['ratio_lo'] > 1).all(axis=1) | (wide['ratio_hi'] < 1).all(axis=1)
    F['n_cells'], F['n_cells_robust'] = len(wide), int(robust.sum())
    hi = cr[(cr.gain_exp == 0) & (cr.ratio > 1)]
    F['wet_above_dry'] = [(s, f, '; '.join(f'{r.comparison} {r.ratio:.2f}' for r in g.itertuples()))
                          for (s, f), g in hi.groupby(['size_mm', 'f_nom'])]

    # Geometry and scales
    F['wall'] = geo.wall_mm_assumed.iloc[0]
    F['f1_min'], F['f1_max'] = geo.f1_slosh_Hz.min(), geo.f1_slosh_Hz.max()
    F['om_min'], F['om_max'] = geo.Omega_min.min(), geo.Omega_max.max()
    F['bo_min'] = geo.Bond.min()
    F['rd_min'] = geo.R_over_delta_20Hz.min()
    F['delta20'] = geo.stokes_layer_mm_at_20Hz.iloc[0]
    F['mw_max'] = geo.m_water_full_g.max()
    F['zeta'] = geo.zeta_illustrative.iloc[0]
    F['diss_res'] = geo.dissipation_factor_at_resonance.iloc[0]
    F['diss_max'] = geo.dissipation_factor_at_Omega_min.max()
    F['tune_lo'], F['tune_hi'] = 0.7 * F['f1_min'], 1.3 * F['f1_max']
    return F


def check_claims(F):
    """Qualitative statements made in template.tex, tested against the current numbers."""
    h, c = F['head'], F['conf']
    ci_has_zero = lambda r: r.lo_pct < 0 < r.hi_pct
    checks = [
        ('all recordings share one scan rate', F['fs'] == 1000),
        ('sensor update rate: IQR < 0.1 Hz', F['fu_q75'] - F['fu_q25'] < 0.1),
        ('update rate is lower after long pauses (warm-up)', F['fu_cold'] < F['fu']),
        ('zero-order-hold model fits (median |error| < 0.005)', F['zoh_med'] < 0.005),
        ('response is sinusoidal at the true samples (median > 95 %)', F['fund_med'] > 0.95),
        ('second harmonic is not larger with water than dry',
         max(F['h2_fill']['half'], F['h2_fill']['full']) <= F['h2_fill']['dry']),
        ('amplitude increases from pass to pass in > 95 % of conditions', F['mono_pct'] > 95),
        ('30 and 40 Hz passes are close to 1 : 2 : 4', 1.7 < F['r2_30'] < 2.3 and 1.7 < F['r2_40'] < 2.3
         and 3.3 < F['r4_30'] < 4.8 and 3.3 < F['r4_40'] < 4.8),
        ('resolved-band response is sub-linear (A(4A)/A(1A) < 3.5)', F['r4'] < 3.5),
        ('saturation: doubling ratio ~2 at small amplitude, lower at large', F['step_small'] > 1.85 > F['step_large']),
        ('compression is similar dry and wet (within 15 %)', abs(F['r4_dry'] / F['r4_wet'] - 1) < 0.15),
        ('half/full pooled estimates all within +/- 6 %', max(abs(v) for v in F['hf']) < 6),
        ('half/full: at least two of three gain laws give an interval including 0',
         sum(ci_has_zero(h['half/full'][e]['all']) for e in ESTIMATORS[:3]) >= 2),
        ('wet/dry estimates span negative to non-negative across gain laws', F['wd_min'] < -10 and F['wd_max'] > -1),
        ('dropping the 4 A pass shifts every wet/dry estimate upwards', F['wd_shift'][0] > 0),
        ('wet/dry control-referenced intervals include 0',
         all(ci_has_zero(h[k]['control-referenced']['all']) for k in WET_DRY)),
        ('wet/dry at p = 2: intervals include 0', all(ci_has_zero(h[k]['p=2']['all']) for k in WET_DRY)),
        ('control sphere changed by more than 5 % between sessions', all(v < -5 for v in F['ctrl_change'])),
        ('wet/dry ratios correlate positively with the operating-point difference',
         all(c[k].rho_pairs > 0.4 and c[k].rho_sizes > 0.5 for k in WET_DRY)),
        ('dry sessions sat at a higher operating point than wet', F['dc']['dry'] > max(F['dc']['half'], F['dc']['full'])),
        ('the dry run always preceded the wet run', F['dry_always_first']),
        ('operating point jumps inside sweeps (> 0.2 V) occur', F['n_jumps'] > 0),
        ('at most a few size-frequency cells are robust to the gain law', F['n_cells_robust'] <= 0.1 * F['n_cells']),
        ('all drive frequencies lie above the first slosh frequency', F['om_min'] > 1.3),
        ('level-to-level scatter exceeds within-record error (Birge > 3)', min(F['birge'].values()) > 3),
    ]
    print('\nClaims made in the text vs current numbers:')
    for text, ok in checks:
        print(f'  [{"ok" if ok else "FAIL"}] {text}')
    return [text for text, ok in checks if not ok]


# ----------------------------------------------------------------------------
# LaTeX tables
# ----------------------------------------------------------------------------
def table_matrix(T):
    rec, geo = T['per_recording_results'], T['dimensionless_groups'].set_index('size_mm')
    rows = []
    for s, g in rec.groupby('size_mm'):
        freqs = ', '.join(f'{f:g}' for f in sorted(g.f_nom.unique()))
        n = [int(((g.fill == f) & g.use).sum()) for f in ('dry', 'half', 'full')]
        rows.append(f'{size_label(s)} & {geo.R_inner_mm[s]:.1f} & {geo.m_water_full_g[s]:.1f} & {freqs} & '
                    f'{n[0]} / {n[1]} / {n[2]} \\\\')
    return '\n'.join(rows)


def table_groups(T):
    rows = []
    for r in T['dimensionless_groups'].itertuples():
        rows.append(f'{size_label(r.size_mm)} & {r.f1_slosh_Hz:.2f} & {r.Omega_min:.1f}--{r.Omega_max:.1f} & '
                    f'{r.Bond:.0f} & {r.R_over_delta_20Hz:.0f} & {r.dissipation_factor_at_Omega_min:.3f} \\\\')
    return '\n'.join(rows)


def table_confound(F):
    rows = []
    for c in COMPARISONS:
        r = F['conf'][c]
        rows.append(f'{c} & {r.n_pairs:.0f} & {signed(r.mean_dDC_V, 3)} & {r.rho_pairs:.2f} & '
                    f'{r.rho_sizes:.2f} & {sci(r.p_sizes)} & {signed(r.control_change_pct)} \\\\')
    return '\n'.join(rows)


def table_headline(F):
    names = {'p=0': '$p = 0$ (raw amplitude)', 'p=1': '$p = 1$', 'p=2': '$p = 2$',
             'control-referenced': 'relative to control sphere, $p = 0$'}
    rows = []
    for c in COMPARISONS:
        for i, e in enumerate(ESTIMATORS):
            a, b = F['head'][c][e]['all'], F['head'][c][e]['1A+2A']
            rows.append(f'{c if i == 0 else ""} & {names[e]} & {signed(a.effect_pct)} & {ci(a.lo_pct, a.hi_pct)} & '
                        f'{signed(b.effect_pct)} & {ci(b.lo_pct, b.hi_pct)} \\\\')
        if c != COMPARISONS[-1]:
            rows.append(r'\addlinespace')
    return '\n'.join(rows)


def table_per_size(T, F):
    geo, per = T['dimensionless_groups'].set_index('size_mm'), F['per_size']
    rows = []
    for s in geo.index:
        cells = ' & '.join(f'{signed(per[p, c, s])}' for c in COMPARISONS for p in (0, 1, 2))
        rows.append(f'{size_label(s)} & {geo.m_water_full_g[s]:.1f} & {cells} \\\\')
    return '\n'.join(rows)


def table_flagged(T):
    rec = T['per_recording_results']
    rows = []
    for r in rec[~rec.use | rec.retest | rec.note.ne('')].itertuples():
        if not r.drive_ok:
            why = (f'no line at the nominal frequency (strongest line at {r.f_strongest_other:.1f} Hz)'
                   + ('; file is a byte-identical copy of another recording' if r.duplicate else ''))
        elif r.retest:
            why = 'recorded in a later session than the rest of its sweep'
        else:
            why = f'operator note: ``{tex_escape(r.note)}\'\''
        level = r.level if isinstance(r.level, str) else '--'
        rows.append(f'{size_label(r.size_mm)} & {r.fill} & {r.f_nom:g} & {level} & '
                    f'{tex_escape(r.folder.split(" noisy")[0])} & {why} & {"retained" if r.use else "excluded"} \\\\')
    return '\n'.join(rows)


# ----------------------------------------------------------------------------
# Render and compile
# ----------------------------------------------------------------------------
def render(T, F, cfg):
    ph = Placeholders(cfg)
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(PAPER_DIR), autoescape=False,
        block_start_string='<%', block_end_string='%>',
        variable_start_string='<<', variable_end_string='>>',
        comment_start_string='<#', comment_end_string='#>',
        trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)
    env.filters.update(n=n, fmt=fmt, pct=pct, signed=signed, sci=sci, size=size_label)
    env.globals.update(ci=ci, abs=abs)
    tex = env.get_template('template.tex').render(
        F=F, P=ph.get,
        title=tex_escape(cfg['title']),
        level_order_confirmed=cfg.get('protocol', {}).get('level_order_confirmed', False),
        generated=datetime.date.today().isoformat(),
        tab_matrix=table_matrix(T), tab_groups=table_groups(T), tab_confound=table_confound(F),
        tab_headline=table_headline(F), tab_per_size=table_per_size(T, F), tab_flagged=table_flagged(T))
    return tex, ph.missing


def build_pdf():
    if not shutil.which('latexmk'):
        print('latexmk not found: wrote paper.tex only (compile it with any LaTeX distribution).')
        return None
    cmd = ['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'paper.tex']
    run = subprocess.run(cmd, cwd=PAPER_DIR, capture_output=True, text=True)
    if run.returncode != 0:
        print(run.stdout[-3000:])
        sys.exit('LaTeX compilation failed (see paper/paper.log).')
    subprocess.run(['latexmk', '-c', 'paper.tex'], cwd=PAPER_DIR, capture_output=True)
    return os.path.join(PAPER_DIR, 'paper.pdf')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-analysis', action='store_true', help='re-execute the analysis notebook first')
    ap.add_argument('--no-pdf', action='store_true', help='write paper.tex but do not compile it')
    ap.add_argument('--force', action='store_true', help='build even if a claim check fails')
    args = ap.parse_args()

    if args.run_analysis:
        run_analysis()
    T = load_tables()
    F = compute_facts(T)
    failed = check_claims(F)
    if failed and not args.force:
        sys.exit('\nThe text in paper/template.tex states things the data no longer support:\n  - '
                 + '\n  - '.join(failed) + '\nRevise the template, or pass --force to build anyway.')

    with open(CONFIG, 'rb') as fh:
        cfg = tomllib.load(fh)
    tex, missing = render(T, F, cfg)
    with open(os.path.join(PAPER_DIR, 'paper.tex'), 'w') as fh:
        fh.write(tex)
    os.makedirs(os.path.join(PAPER_DIR, 'figures'), exist_ok=True)
    for name in FIGURES:   # paper/ is self-contained and can be uploaded as is
        shutil.copy(os.path.join(FIG_DIR, f'{name}.pdf'), os.path.join(PAPER_DIR, 'figures'))
    print(f'\nWrote {os.path.join(PAPER_DIR, "paper.tex")}')

    if not args.no_pdf:
        pdf = build_pdf()
        if pdf:
            print(f'Wrote {pdf}')
    if missing:
        print(f'\n{len(set(missing))} placeholder(s) still to fill in paper_config.toml: {", ".join(sorted(set(missing)))}')


if __name__ == '__main__':
    main()
