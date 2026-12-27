# ------------------------------------------------------------------
"""
Tables and figures for a serialization experiment. Called by experiment.py after every run;
can also be run on its own:
    python src/experiment_report.py src/log/serializations_<timestamp>

Writes to the experiment folder:
    summary.csv        mean and sd over seeds per serialization
    curves.csv         mean and sd over seeds per serialization and epoch
    plots/*.png        learning curves, score comparison, error per forecast step
"""
# ------------------------------------------------------------------

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE = '#257de0', '#f47230'
INK, MUTED, GRID, OTHER = '#1f1f1f', '#6b6b6b', '#e6e6e6', '#cfcfcf'

plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.titlesize': 10, 'axes.titlelocation': 'left', 'legend.frameon': False,
})


def _mean_sd(df, by, cols):
    g = df.groupby(by, sort=False)[cols]
    out = g.mean().join(g.std(ddof=1), lsuffix='_mean', rsuffix='_sd')
    return out[[f'{c}_{s}' for c in cols for s in ('mean', 'sd')]].reset_index()


def _small_multiples(methods, ylabel, xlabel, title):
    ncols = min(4, len(methods))
    nrows = int(np.ceil(len(methods) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.5 * nrows + 0.7),
                             sharex=True, sharey=True, squeeze=False, layout='constrained')
    for ax in axes.flat[len(methods):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11)
    fig.supxlabel(xlabel, color=MUTED, fontsize=9)
    fig.supylabel(ylabel, color=MUTED, fontsize=9)
    return fig, axes.flat[:len(methods)]


def _band(ax, d, col, color, label):
    x, m, sd = d['x'].to_numpy(), d[f'{col}_mean'].to_numpy(), d[f'{col}_sd'].fillna(0).to_numpy()
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, m, color=color, linewidth=2, label=label, marker='o', markersize=3)


def _save(fig, path):
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)


def write_report(exp_dir):
    exp_dir = Path(exp_dir)
    results = pd.read_csv(exp_dir / 'results.csv')
    if 'val_mse' not in results:
        return None  # every run failed so far
    ok = results[results['val_mse'].notna()]
    if ok.empty:
        return None
    plots = exp_dir / 'plots'
    plots.mkdir(exist_ok=True)

    # ---- tables
    metrics = [c for c in ('val_mse', 'val_rmse', 'val_mae', 'test_mse', 'test_rmse', 'test_mae', 'best_epoch', 'minutes')
               if c in ok]
    summary = _mean_sd(ok, 'serialization', metrics)
    summary.insert(1, 'n_seeds', ok.groupby('serialization', sort=False)['seed'].nunique().to_numpy())
    summary = summary.sort_values('val_mse_mean')
    summary.to_csv(exp_dir / 'summary.csv', index=False)

    epochs = pd.concat([
        pd.read_csv(exp_dir / f'{r.serialization}_seed{r.seed}' / 'epochs.csv').assign(
            serialization=r.serialization, seed=r.seed)
        for r in ok.itertuples()
    ])
    curve_cols = [c for c in epochs if c not in ('epoch', 'serialization', 'seed')]
    curves = _mean_sd(epochs, ['serialization', 'epoch'], curve_cols)
    curves.to_csv(exp_dir / 'curves.csv', index=False)

    # Fixed order in all figures: the order in which the experiment runs them
    methods = list(dict.fromkeys(ok['serialization']))
    n_seeds = ok['seed'].nunique()
    spread = f'mean ± sd over {n_seeds} seeds' if n_seeds > 1 else '1 seed'

    # ---- learning curves
    fig, axes = _small_multiples(methods, 'RMSE (s)', 'Epoch', f'Learning curves ({spread})')
    for ax, method in zip(axes, methods):
        d = curves[curves['serialization'] == method].rename(columns={'epoch': 'x'})
        _band(ax, d, 'train_rmse', ORANGE, 'train')
        _band(ax, d[d['val_rmse_mean'].notna()], 'val_rmse', BLUE, 'validation')
        ax.set_title(method)
        ax.xaxis.get_major_locator().set_params(integer=True)
    axes[0].legend()
    _save(fig, plots / 'learning_curves.png')

    # ---- final scores: every seed plus mean and sd
    splits = [s for s in ('val', 'test') if f'{s}_rmse' in ok]
    order = summary['serialization'].tolist()[::-1]
    fig, axes = plt.subplots(1, len(splits), figsize=(4.6 * len(splits), 0.42 * len(order) + 1.6),
                             sharey=True, squeeze=False, layout='constrained')
    for ax, split in zip(axes.flat, splits):
        for y, method in enumerate(order):
            v = ok.loc[ok['serialization'] == method, f'{split}_rmse'].dropna()
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            ax.plot(v, np.full(len(v), y), 'o', color=OTHER, markersize=5, label='one seed' if y == 0 else None)
            ax.errorbar(v.mean(), y, xerr=sd, fmt='o', color=BLUE, markersize=8, linewidth=2,
                        markeredgecolor='white', label='mean ± sd' if y == 0 else None)
            ax.annotate(f'{v.mean():.1f}', (v.mean(), y), xytext=(0, 7), textcoords='offset points',
                        ha='center', fontsize=8)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(-0.6, len(order) - 0.3)
        ax.margins(x=0.12)
        ax.set_title({'val': 'Validation', 'test': 'Test'}[split])
        ax.set_xlabel('RMSE (s), axis does not start at 0')
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
    _save(fig, plots / 'scores.png')

    # ---- error per forecast step
    h_cols = [c for c in ok if c.startswith('test_rmse_h')]
    if h_cols:
        steps = np.arange(1, len(h_cols) + 1)
        means = {m: ok.loc[ok['serialization'] == m, h_cols].to_numpy() for m in methods}
        fig, axes = _small_multiples(methods, 'Test RMSE (s)', 'Forecast step (time bins ahead)',
                                     f'Error per forecast step ({spread}; other serializations in grey)')
        for ax, method in zip(axes, methods):
            for other in methods:
                if other != method:
                    ax.plot(steps, means[other].mean(0), color=OTHER, linewidth=1)
            v = means[method]
            sd = v.std(0, ddof=1) if len(v) > 1 else np.zeros(len(steps))
            _band(ax, pd.DataFrame({'x': steps, 'e_mean': v.mean(0), 'e_sd': sd}), 'e', BLUE, method)
            ax.set_title(method)
        _save(fig, plots / 'horizon_error.png')

    # ---- baselines next to the scores, for reference
    rows = []
    for split in ('val', 'test'):
        path = exp_dir / f'{split}_baselines_cache.json'
        if path.exists():
            for name, m in json.loads(path.read_text())['baselines'].items():
                rows.append({'split': split, 'baseline': name, **m})
    if rows:
        pd.DataFrame(rows).to_csv(exp_dir / 'baselines.csv', index=False)
    return summary


if __name__ == '__main__':
    print(write_report(sys.argv[1]).to_string(index=False))
