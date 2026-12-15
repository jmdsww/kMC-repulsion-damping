"""Time-scale calibration checks: write tables and figures.
Usage: python calib_out.py output/summary_diffusion.csv
Output is written to calib_out/.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

ELL = 0.05
CSV = sys.argv[1] if len(sys.argv) > 1 else 'output/summary_diffusion.csv'
OUT = 'calib_out'
os.makedirs(OUT, exist_ok=True)

rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.linewidth': 1.0,
    'axes.labelsize': 12,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': False,
    'ytick.right': False,
    'legend.frameon': False,
    'legend.fontsize': 8.0,
    'savefig.dpi': 600,
})

d = pd.read_csv(CSV).dropna(subset=['D']).copy()
d['Pimp'] = 6.0 * d['gamma'] * d['D'] / ELL ** 2
d['kappa'] = d['D'] * d['gamma'] / d['T']
d['ratio'] = (d['epsilon'] / d['T']).round(3)
d = d.sort_values(['rho', 'ratio', 'epsilon', 'T'])

# Table 1: one row per (rho, eps/T, eps, T) group
t1 = d.groupby(['rho', 'ratio', 'epsilon', 'T']).agg(
    Pimp_mean=('Pimp', 'mean'), Pimp_sd=('Pimp', 'std'),
    kappa_mean=('kappa', 'mean'), kappa_sd=('kappa', 'std'),
    n=('D', 'count')).reset_index()
t1.to_csv(f'{OUT}/calib_pair_table.csv', index=False)

# Table 2: spread between (eps, T) pairs at the same eps/T
t2 = t1.groupby(['rho', 'ratio']).agg(
    Pimp_min=('Pimp_mean', 'min'), Pimp_max=('Pimp_mean', 'max'),
    n_pair=('Pimp_mean', 'count')).reset_index()
t2['spread'] = (t2['Pimp_max'] / t2['Pimp_min']).round(3)
t2['collapse_ok'] = (t2['spread'] <= 1.15).astype(int)
t2.to_csv(f'{OUT}/calib_spread.csv', index=False)

# Table 3: repeatability of the gamma scan
t3 = d.groupby(['rho', 'epsilon', 'T'])['Pimp'].agg(['mean', 'std']).reset_index()
t3['rel'] = t3['std'] / t3['mean']
t3.to_csv(f'{OUT}/calib_gamma_repeat.csv', index=False)

# Plot Pimp against eps/T
colors = ['#1f77b4', '#d62728', '#2ca02c']
fig, ax = plt.subplots(figsize=(4.0, 3.0))
for c, (rho, s) in zip(colors, t1.groupby('rho')):
    s = s.sort_values('ratio')
    ax.errorbar(s['ratio'], s['Pimp_mean'],
                yerr=s['Pimp_sd'].fillna(0),
                marker='o', ms=4, lw=1.2, capsize=2,
                color=c, label=r'$\rho = %.1f$' % rho)
ax.axhline(1.0, ls='--', lw=1.0, color='#808080', zorder=1)
ax.set_xscale('log')
ax.set_xlabel(r'$\varepsilon/T$')
ax.set_ylabel(r'$P_{\mathrm{imp}} = 6\gamma D/l^{2}$')
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8, loc='lower left')
fig.tight_layout()
fig.savefig(f'{OUT}/fig_Pimp_vs_ratio.png', dpi=600)
fig.savefig(f'{OUT}/fig_Pimp_vs_ratio.svg')
plt.close(fig)

# Console summary
print('gamma 扫描相对离散: 最大 %.3f | 中位 %.3f'
      % (t3['rel'].max(), t3['rel'].median()))
print('eps/T 配对 spread : 最大 %.3f | 不塌缩组数 %d'
      % (t2['spread'].max(), int((t2['collapse_ok'] == 0).sum())))
print('Pimp 范围         : %.3f ~ %.3f'
      % (t1['Pimp_mean'].min(), t1['Pimp_mean'].max()))
print('\n已输出到 %s/:' % OUT)
for f in sorted(os.listdir(OUT)):
    print('  ', f)
