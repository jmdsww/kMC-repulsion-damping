"""
Two main checks:
  A  gamma acts as a pure clock: MSD(t; g, e, T, r) = l^2 Phi(t/gamma; r, T/e)
  B  (rho, T/e) is the right coordinate system and extrapolates better than (rho, e, T).

Writes four standalone figures as PNG (600 dpi) and SVG, with legends placed in empty space.
"""
import os, glob, json
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import LogLocator
from sklearn.model_selection import GroupKFold

ROOT  = '/root/autodl-tmp/output'
NG    = 48
EPOCH = 1500
NSEED = 3
DEV   = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEV)

# Plot style
OUTDIR   = '.'
PREFIX   = 'fig'
FIGSIZE  = (3.9, 2.9)     # Legend inside the axes; normal canvas aspect ratio
DPI      = 600
SAVE_SVG = True
SHOW_REF = True           # Toggle the gray dashed noise-floor line in figure b
LOGX = False              # Use a logarithmic x-axis
LOGY = False              # Use a logarithmic y-axis

CYC = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd']
VIR = ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725']
GREF = '#808080'

rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.linewidth': 1.0,
    'axes.labelsize': 12,
    'axes.titlesize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': False,
    'ytick.right': False,
    'xtick.bottom': True,
    'ytick.left': True,
    'xtick.major.size': 5.0,
    'ytick.major.size': 5.0,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'xtick.minor.visible': False,
    'ytick.minor.visible': False,
    'legend.frameon': False,
    'legend.fontsize': 8.0,
    'legend.handlelength': 1.5,
    'legend.labelspacing': 0.28,
    'legend.handletextpad': 0.5,
    'legend.columnspacing': 1.0,
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'savefig.dpi': DPI,
    'savefig.bbox': 'standard',
    'savefig.pad_inches': 0.0,
})
os.makedirs(OUTDIR, exist_ok=True)

LAB_X = r'$t/\gamma$'      if LOGX else r'$\log_{10}(t/\gamma)$'
LAB_Y = r'$\mathrm{MSD}$'  if LOGY else r'$\log_{10}\,\mathrm{MSD}$'


def save_one(tag, fn):
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.160, right=0.975, bottom=0.165, top=0.880)
    tt = fn(ax)
    if tt:
        ax.set_title(tt, pad=6)
    p = os.path.join(OUTDIR, f'{PREFIX}_{tag}.png')
    fig.savefig(p, dpi=DPI)
    if SAVE_SVG:
        fig.savefig(os.path.join(OUTDIR, f'{PREFIX}_{tag}.svg'))
    plt.close(fig)
    print('已存', p, f'({DPI} dpi)')


def apply_log(ax):
    if LOGX:
        ax.set_xscale('log')
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.tick_params(axis='x', which='minor', direction='in',
                       top=False, bottom=True, length=2.5, width=0.8)
    if LOGY:
        ax.set_yscale('log')
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.tick_params(axis='y', which='minor', direction='in',
                       right=False, left=True, length=2.5, width=0.8)


def xy(g, y):
    return (10.0 ** g if LOGX else g), (10.0 ** y if LOGY else y)


def headroom(ax, frac=0.10):
    """Add headroom at the top of the y-axis for an in-axes legend."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * frac)


def _artist_points(ax, pix=2.0, cap=40000):
    """Sample all visible artists densely and return points in display coordinates."""
    figs = ax.figure
    figs.canvas.draw()
    P = []
    for ln in ax.get_lines():
        d = np.asarray(ln.get_xydata(), float)
        if d.ndim != 2 or len(d) == 0:
            continue
        D = ax.transData.transform(d)
        if len(D) == 1:
            P.append(D)
            continue
        seg = []
        for i in range(len(D) - 1):
            a, b = D[i], D[i + 1]
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                continue
            k = int(np.clip(np.hypot(*(b - a)) / pix, 2, 600))
            tt = np.linspace(0.0, 1.0, k, endpoint=False)[:, None]
            seg.append(a + tt * (b - a))
        if seg:
            P.append(np.vstack(seg))
    for c in ax.collections:
        try:
            off = np.asarray(c.get_offsets(), float)
        except Exception:
            continue
        if off.size:
            P.append(ax.transData.transform(off))
    for p in ax.patches:
        try:
            x0, y0 = p.get_x(), p.get_y()
            w, h = p.get_width(), p.get_height()
        except Exception:
            continue
        q = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h],
                      [x0, y0 + h], [x0, y0]], float)
        D = ax.transData.transform(q)
        seg = []
        for i in range(4):
            a, b = D[i], D[i + 1]
            k = max(2, int(np.hypot(*(b - a)) / pix))
            tt = np.linspace(0.0, 1.0, k, endpoint=False)[:, None]
            seg.append(a + tt * (b - a))
        P.append(np.vstack(seg))
    if not P:
        return None
    P = np.vstack(P)
    P = P[np.all(np.isfinite(P), axis=1)]
    if len(P) > cap:
        P = P[::max(1, len(P) // cap)]
    return P


def place_legend(ax, ncols=(1, 2),
                 prefer=('upper left', 'upper right',
                         'lower right', 'lower left')):
    """Pick a corner at rendered size: fewest covered points first, then the smaller area."""
    pts = _artist_points(ax)
    fig = ax.figure
    best = None
    for loc in prefer:
        for nc in ncols:
            leg = ax.legend(loc=loc, ncol=nc, borderaxespad=0.5)
            fig.canvas.draw()
            bb = leg.get_window_extent(fig.canvas.get_renderer())
            if pts is None:
                cost = 0
            else:
                cost = int(np.count_nonzero(
                    (pts[:, 0] >= bb.x0 - 1) & (pts[:, 0] <= bb.x1 + 1) &
                    (pts[:, 1] >= bb.y0 - 1) & (pts[:, 1] <= bb.y1 + 1)))
            key = (cost, bb.width * bb.height)
            if best is None or key < best[0]:
                best = (key, loc, nc)
    key, loc, nc = best
    ax.legend(loc=loc, ncol=nc, borderaxespad=0.5)
    print(f'   图例落在 {loc} / {nc} 列，压住 {key[0]} 个采样点')
    return key[0]

CYC = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd']
VIR = ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725']
GREF = '#808080'

rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.linewidth': 1.0,
    'axes.labelsize': 12,
    'axes.titlesize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': False,
    'ytick.right': False,
    'xtick.bottom': True,
    'ytick.left': True,
    'xtick.major.size': 5.0,
    'ytick.major.size': 5.0,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'xtick.minor.visible': False,
    'ytick.minor.visible': False,
    'legend.frameon': False,
    'legend.fontsize': 8.5,
    'legend.handlelength': 1.8,
    'legend.labelspacing': 0.30,
    'legend.handletextpad': 0.6,
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'savefig.dpi': DPI,
    'savefig.bbox': 'standard',      # Avoid tight-bbox cropping
    'savefig.pad_inches': 0.0,
})
os.makedirs(OUTDIR, exist_ok=True)

LAB_X = r'$t/\gamma$'      if LOGX else r'$\log_{10}(t/\gamma)$'
LAB_Y = r'$\mathrm{MSD}$'  if LOGY else r'$\log_{10}\,\mathrm{MSD}$'

FIG = {}   # Raw data for each figure, exported after plotting

def save_one(tag, fn):
    """Create one figure with fixed size and margins."""
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.160, right=0.975, bottom=0.165, top=0.880)
    tt = fn(ax)
    if tt:
        ax.set_title(tt, pad=6)
    p = os.path.join(OUTDIR, f'{PREFIX}_{tag}.png')
    fig.savefig(p, dpi=DPI)
    if SAVE_SVG:
        fig.savefig(os.path.join(OUTDIR, f'{PREFIX}_{tag}.svg'))
    plt.close(fig)
    print('已存', p, f'({DPI} dpi)')




def apply_log(ax):
    if LOGX:
        ax.set_xscale('log')
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.tick_params(axis='x', which='minor', direction='in',
                       top=False, bottom=True, length=2.5, width=0.8)
    if LOGY:
        ax.set_yscale('log')
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.tick_params(axis='y', which='minor', direction='in',
                       right=False, left=True, length=2.5, width=0.8)


def xy(g, y):
    return (10.0 ** g if LOGX else g), (10.0 ** y if LOGY else y)


# Load the simulated curves
rows, raw = [], []
for d in sorted(glob.glob(os.path.join(ROOT, 'sim_*_rep*'))):
    sp, mp = os.path.join(d, 'summary.json'), os.path.join(d, 'msd.csv')
    if not (os.path.exists(sp) and os.path.exists(mp)):
        continue
    try:
        s = json.load(open(sp, encoding='utf-8'))
    except Exception:
        continue
    if 'error' in s:
        continue
    try:
        m = pd.read_csv(mp)
        t = m['t_lag'].to_numpy(float)
        y = m['msd'].to_numpy(float)
    except Exception:
        continue
    ok = np.isfinite(t) & np.isfinite(y) & (t > 0) & (y > 0)
    if ok.sum() < 20:
        continue
    Dv = None
    for k in ('D', 'D_eff', 'diffusion', 'D_fit', 'D_self', 'D_long'):
        if k in s and isinstance(s[k], (int, float)) and s[k] > 0:
            Dv = float(s[k])
            break
    rows.append(dict(gamma=float(s['gamma']), eps=float(s['epsilon']),
                     T=float(s['T']), rho=float(s['rho']), D=Dv))
    raw.append((np.log10(t[ok] / float(s['gamma'])), np.log10(y[ok])))

df = pd.DataFrame(rows)
print('读到', len(df), '条曲线')
if len(df) < 50:
    raise SystemExit('数据太少，先检查 ROOT 路径')

los = np.array([a.min() for a, b in raw])
his = np.array([a.max() for a, b in raw])
lo, hi = float(np.median(los)), float(np.median(his))
sel = (los <= lo) & (his >= hi)
df = df[sel].reset_index(drop=True)
raw = [raw[i] for i in np.where(sel)[0]]
grid = np.linspace(lo, hi, NG)
M = np.array([np.interp(grid, a, b) for a, b in raw], np.float32)
df['x'] = (df['T'] / df['eps']).round(6)
print(f'入窗 {len(df)} 条 | 公共窗 [{lo:.2f},{hi:.2f}] 宽 {hi-lo:.2f}')
print('gamma 取值:', sorted(df['gamma'].unique()))


def rms_std(keys):
    ss = []
    for _, idx in df.groupby(keys).groups.items():
        ii = list(idx)
        if len(ii) >= 2:
            ss.append(M[ii].std(0, ddof=1))
    if not ss:
        return np.nan
    return float(np.sqrt(np.mean(np.square(np.array(ss)))))


# A: gamma collapse
S_REP = rms_std(['rho', 'eps', 'T', 'gamma'])
S_G   = rms_std(['rho', 'eps', 'T'])
print('\n============ A  gamma 塌缩 ============')
print(f'sigma_rep = {S_REP:.4f} | sigma_g = {S_G:.4f} | 比值 = {S_G/S_REP:.2f}')

sub = df.dropna(subset=['D']).copy()
if len(sub) >= 30:
    sub['Dg'] = sub['D'] * sub['gamma']
    rr = []
    for _, idx in sub.groupby(['rho', 'x']).groups.items():
        ii = list(idx)
        if len(ii) >= 3:
            v = sub.loc[ii, 'Dg'].to_numpy()
            if v.mean() > 0:
                rr.append(v.std(ddof=1) / v.mean())
    if rr:
        print(f'D*gamma 相对散度中位 = {np.median(rr):.3f}')
else:
    print('[跳过] summary.json 无 D 字段')


# B: extrapolation
def feats(name):
    rho = df['rho'].to_numpy(float)
    eps = df['eps'].to_numpy(float)
    T   = df['T'].to_numpy(float)
    return {'ratio':   np.c_[rho, T / eps],
            'Tonly':   np.c_[rho, T],
            'epsonly': np.c_[rho, eps],
            'full':    np.c_[rho, eps, T]}[name]


class Net(nn.Module):
    def __init__(self, dx, dy, h=96):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(dx, h), nn.GELU(),
                               nn.Linear(h, h), nn.GELU(),
                               nn.Linear(h, h), nn.GELU(),
                               nn.Linear(h, dy))

    def forward(self, x):
        return self.f(x)


def fit(Xtr, Ytr, Xte, seed):
    torch.manual_seed(seed)
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-9
    my, sy = Ytr.mean(), Ytr.std() + 1e-9
    xt = torch.tensor((Xtr - mx) / sx, dtype=torch.float32, device=DEV)
    yt = torch.tensor((Ytr - my) / sy, dtype=torch.float32, device=DEV)
    xe = torch.tensor((Xte - mx) / sx, dtype=torch.float32, device=DEV)
    net = Net(Xtr.shape[1], Ytr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCH)
    for _ in range(EPOCH):
        loss = ((net(xt) - yt) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        return net(xe).cpu().numpy() * sy + my


def predict(name, tr, te, nseed=NSEED):
    F = feats(name)
    P = np.zeros((int(np.count_nonzero(te)), M.shape[1]))
    for sd in range(nseed):
        P += fit(F[tr], M[tr], F[te], sd) / nseed
    return P


NAMES = ['ratio', 'Tonly', 'epsonly', 'full']
LAB = {'ratio':   r'$\rho,\ T/\epsilon$',
       'Tonly':   r'$\rho,\ T$',
       'epsonly': r'$\rho,\ \epsilon$',
       'full':    r'$\rho,\ \epsilon,\ T$'}
sp = (df['rho'].astype(str) + '|' + df['eps'].astype(str) + '|' +
      df['T'].astype(str)).to_numpy()


def as_bool(idx, n):
    idx = np.asarray(idx)
    if idx.dtype == bool:
        return idx
    m = np.zeros(n, bool)
    m[idx] = True
    return m


print('\n[B1] 同分布 5 折')
pred_ind = {n: np.zeros_like(M) for n in NAMES}
for tr, te in GroupKFold(n_splits=5).split(np.zeros(len(df)), groups=sp):
    tr, te = as_bool(tr, len(df)), as_bool(te, len(df))
    for n in NAMES:
        pred_ind[n][te] = predict(n, tr, te)

res_ind = {}
for n in NAMES:
    r = float(np.sqrt(((pred_ind[n] - M) ** 2).mean()))
    res_ind[n] = r
    print(f'  {n:8s} {feats(n).shape[1]:>2d}维  RMSE={r:.4f}  /sig={r/S_REP:.2f}')

print('\n[B2] 留一 epsilon')
eps_list = sorted(df['eps'].unique())
acc = {n: [] for n in NAMES}
for ev in eps_list:
    te = (df['eps'] == ev).to_numpy()
    tr = ~te
    if te.sum() < 5 or tr.sum() < 30:
        continue
    for n in NAMES:
        P = predict(n, tr, te, nseed=2)
        acc[n].append(float(np.sqrt(((P - M[te]) ** 2).mean())) / S_REP)
res_ext = {n: (float(np.mean(acc[n])) if acc[n] else np.nan) for n in NAMES}
print('  ', {k: round(v, 2) for k, v in res_ext.items()})

print('\n[B3] 留一 T/eps 端值')
xs = sorted(df['x'].unique())
acc_e = {n: [] for n in NAMES}
for xv in [xs[0], xs[-1]]:
    te = np.isclose(df['x'].to_numpy(), xv)
    tr = ~te
    print(f'  T/eps={xv:<5} 测试 {int(te.sum())} 条 / 训练 {int(tr.sum())} 条')
    if te.sum() < 5 or tr.sum() < 30:
        print('    样本不足，跳过')
        continue
    line = f'  T/eps={xv:<5} |'
    for n in NAMES:
        P = predict(n, tr, te, nseed=2)
        r = float(np.sqrt(((P - M[te]) ** 2).mean())) / S_REP
        acc_e[n].append(r)
        line += f' {n}={r:.2f}'
    print(line)
res_end = {n: (float(np.mean(acc_e[n])) if acc_e[n] else np.nan) for n in NAMES}
print('  两端平均:', {k: round(v, 2) for k, v in res_end.items()})


def paired(a, b, te, preds):
    ks = sorted(set(sp[te]))
    d = []
    for k in ks:
        s = te & (sp == k)
        d.append(np.sqrt(((preds[a][s] - M[s]) ** 2).mean())
                 - np.sqrt(((preds[b][s] - M[s]) ** 2).mean()))
    d = np.array(d)
    if len(d) < 3:
        return
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f'  {a}-{b}: {d.mean():+.4f}  SE{se:.4f}  t={d.mean()/se:+.1f}')


print('\n[B4] 配对检验')
te_all = np.ones(len(df), bool)
paired('full', 'ratio', te_all, pred_ind)
paired('Tonly', 'ratio', te_all, pred_ind)
paired('epsonly', 'ratio', te_all, pred_ind)


# Figure a: gamma collapse (five legend entries)
def draw_a(ax):
    best, key_best = None, (-1, -1)
    for (r0, e0, t0), s_ in df.groupby(['rho', 'eps', 'T']):
        ng = s_['gamma'].nunique()
        k = (ng, len(s_) - ng)
        if k > key_best:
            key_best, best = k, (r0, e0, t0)
    r0, e0, t0 = best
    sub = df[(df['rho'] == r0) & (df['eps'] == e0) & (df['T'] == t0)]
    gs = sorted(sub['gamma'].unique())
    print(f'[fig_a] 固定 rho={r0}, eps={e0:g}, T={t0:g}, '
          f'gamma 共 {len(gs)} 个: {gs}')
    rec = []
    for k, gm in enumerate(gs):
        ii = sub.index[sub['gamma'] == gm].to_numpy()
        yy = M[ii].mean(0)                    # Average repeats at the same gamma
        xv, yv = xy(grid, yy)
        rec += [dict(rho=r0, eps=e0, T=t0, gamma=gm, n_rep=len(ii),
                     log10_t_over_gamma=float(u), log10_msd=float(v))
                for u, v in zip(grid, yy)]
        ax.plot(xv, yv, '-', lw=1.6, color=VIR[k % 5],
                label=fr'$\gamma$ = {gm:g}', zorder=2)
    FIG['a'] = pd.DataFrame(rec)
    apply_log(ax)
    ax.set_xlabel(LAB_X)
    ax.set_ylabel(LAB_Y)
    ax.margins(x=0.03, y=0.06)
    headroom(ax, 0.12)
    place_legend(ax, ncols=(1, 2))
    return (rf'MSD vs $t/\gamma$  ($\rho$ = {r0}, '
            rf'$\epsilon$ = {e0:g}, $T$ = {t0:g})')


# Figure b: matched-dimension controls
def draw_b(ax):
    pos = np.arange(3)
    w = 0.2
    for j, n in enumerate(NAMES):
        ax.bar(pos + (j - 1.5) * w,
               [res_ind[n] / S_REP, res_ext[n], res_end[n]],
               width=w, color=CYC[j], edgecolor='black',
               linewidth=0.5, label=LAB[n], zorder=2)
    if SHOW_REF:
        ax.axhline(1.0, color=GREF, ls='--', lw=1.2, zorder=1,
                   label=r'noise floor ($\sigma_{\mathrm{rep}}$)')
    ax.set_xticks(pos)
    ax.set_xticklabels(['in-dist', r'1-$\epsilon$ out', r'$T/\epsilon$ end out'])
    ax.set_ylabel(r'$\mathrm{RMSE}\,/\,\sigma_{\mathrm{rep}}$')
    vals = [res_ind[n] / S_REP for n in NAMES]
    vals += [res_ext[n] for n in NAMES if np.isfinite(res_ext[n])]
    vals += [res_end[n] for n in NAMES if np.isfinite(res_end[n])]
    ax.set_ylim(0, max(vals) * 1.38)
    ax.set_xlim(-0.55, 2.55)
    place_legend(ax, ncols=(2, 1),
                 prefer=('upper center', 'upper left',
                         'upper right', 'center left'))
    FIG['b'] = pd.DataFrame({
        'model': NAMES,
        'n_feat': [feats(n).shape[1] for n in NAMES],
        'in_dist':      [res_ind[n] / S_REP for n in NAMES],
        'one_eps_out':  [res_ext[n] for n in NAMES],
        'Teps_end_out': [res_end[n] for n in NAMES]})
    return 'Prediction error vs extrapolation split'


# Figure c: held-out epsilon
def draw_c(ax):
    ev = eps_list[-1]
    te = (df['eps'] == ev).to_numpy()
    if te.sum() < 5:
        ax.text(0.5, 0.5, 'too few', transform=ax.transAxes,
                ha='center', va='center')
        return ''
    order = np.where(te)[0]
    sub = df.iloc[order].reset_index(drop=True)
    gsz = sub.groupby(['gamma', 'T', 'rho']).size().sort_values(ascending=False)
    gm, tt, r0 = gsz.index[0]
    rows = np.where((sub['gamma'].to_numpy() == gm) &
                    (sub['T'].to_numpy() == tt) &
                    (sub['rho'].to_numpy() == r0))[0]
    ys = M[order[rows]].mean(0)
    xv, yv = xy(grid, ys)
    ax.plot(xv, yv, '-', color='black', lw=1.2,
            label='Simulation', zorder=3)
    rec = [dict(source='sim', eps_held_out=ev, rho=r0, eps=ev, T=tt, gamma=gm,
                log10_t_over_gamma=float(u), log10_msd=float(v))
           for u, v in zip(grid, ys)]
    for n, c, ls in [('ratio', CYC[1], '--'), ('full', CYC[0], ':')]:
        P = predict(n, ~te, te, nseed=2)
        xv, yv = xy(grid, P[rows[0]])
        ax.plot(xv, yv, ls, color=c, lw=1.5, label=LAB[n], zorder=2)
        rec += [dict(source=n, eps_held_out=ev, rho=r0, eps=ev, T=tt, gamma=gm,
                     log10_t_over_gamma=float(u), log10_msd=float(v))
                for u, v in zip(grid, P[rows[0]])]
    FIG['c'] = pd.DataFrame(rec)
    apply_log(ax)
    ax.set_xlabel(LAB_X)
    ax.set_ylabel(LAB_Y)
    ax.margins(x=0.03, y=0.06)
    headroom(ax, 0.10)
    place_legend(ax, ncols=(1, 2))
    return (rf'MSD vs $t/\gamma$  ($\epsilon$ = {ev:g}, '
            rf'$\gamma$ = {gm:g}, $\rho$ = {r0:g})')


# Figure d: parity plot
def draw_d(ax):
    lim = [float(M.min()), float(M.max())]
    pad = (lim[1] - lim[0]) * 0.055
    ax.plot(lim, lim, color=GREF, ls='--', lw=1.1,
            label=r'$y = x$', zorder=1)
    ax.scatter(pred_ind['ratio'].ravel(), M.ravel(),
               s=2.5, alpha=0.28, edgecolors='none',
               color=CYC[0], label=r'$\rho,\ T/\epsilon$', zorder=2)
    ax.set_xlim(lim[0] - pad, lim[1] + pad)
    ax.set_ylim(lim[0] - pad, lim[1] + pad)
    ax.set_xlabel(r'Predicted $\log_{10}\,\mathrm{MSD}$')
    ax.set_ylabel(r'True $\log_{10}\,\mathrm{MSD}$')
    place_legend(ax, ncols=(1, 2))
    FIG['d'] = pd.DataFrame({
        'rho': np.repeat(df['rho'].to_numpy(), M.shape[1]),
        'eps': np.repeat(df['eps'].to_numpy(), M.shape[1]),
        'T':   np.repeat(df['T'].to_numpy(), M.shape[1]),
        'gamma': np.repeat(df['gamma'].to_numpy(), M.shape[1]),
        'log10_t_over_gamma': np.tile(grid, len(df)),
        'pred_log10_msd': pred_ind['ratio'].ravel(),
        'true_log10_msd': M.ravel()})
    return r'Parity  (model: $\rho$, $T/\epsilon$)'


save_one('a_gamma_collapse', draw_a)
save_one('b_control',        draw_b)
save_one('c_holdout_eps',    draw_c)
save_one('d_parity',         draw_d)

# Data behind the four figures
FIG['a'].to_csv('fig_a_gamma_collapse.csv', index=False)
FIG['b'].to_csv('fig_b_control.csv', index=False)
FIG['c'].to_csv('fig_c_holdout_eps.csv', index=False)
FIG['d'].to_csv('fig_d_parity.csv', index=False)
pd.DataFrame({'log10_t_over_gamma': grid, 'sigma_rep': S_REP,
              'sigma_gamma': S_G}).to_csv('fig_metrics.csv', index=False)
for k in ['a', 'b', 'c', 'd']:
    print(f'已存 fig_{k}.csv, {len(FIG[k])} 行')
print(f'A1 sigma_g/sigma_rep = {S_G/S_REP:.3f}')

# Master curves
cols = {'log10_u': grid}
for rho in sorted(df['rho'].unique()):
    s_ = df['rho'] == rho
    for xv in sorted(set(df['x'].to_numpy()[s_.to_numpy()])):
        t_ = s_.to_numpy() & np.isclose(df['x'].to_numpy(), xv)
        if t_.sum() < 3:
            continue
        cols[f'rho{rho}_x{xv:.4f}'] = pred_ind['ratio'][t_].mean(0)
pd.DataFrame(cols).to_csv('master_curves.csv', index=False)
print('已存 master_curves.csv')

# Decision criteria
print('\n============ 判据 ============')
print(f'A1  sigma_g/sigma_rep = {S_G/S_REP:.2f} -> ' +
      ('time is a pure clock' if S_G / S_REP < 1.3 else 'collapse broken'))
d1 = res_ext['full'] - res_ext['ratio']
print(f'B2  full-ratio = {d1:+.2f} sigma_rep -> ' +
      ('ratio wins' if d1 > 0.5 else 'no gap, dimension effect'))
print(f'B1  Tonly-ratio   = {res_ind["Tonly"]-res_ind["ratio"]:+.4f}')
print(f'B1  epsonly-ratio = {res_ind["epsonly"]-res_ind["ratio"]:+.4f}')
